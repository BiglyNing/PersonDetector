"""The vision engine: from a frame to check-in decisions.

    frame -> detect -> track -> quality gate -> align + embed (selected frames)
          -> vote -> confirm (R1/R2/R3) -> "checkin" event

The engine never writes to the database. It returns events, and whoever runs it
(the web server or the headless CLI) records attendance for "checkin" events.
That keeps this module testable without SQLite, and makes it obvious that the
only path to an attendance row is a confirmation here.

``Engine.process(frame)`` runs the live path. ``Engine.step(ts, faces, frame_faces)``
is the same logic with detection already done; the evaluation scripts call it
with cached detections and embeddings so they replay exactly the live rules.

Night-2 switches used here (all off in ``profile: baseline``):
  weak_track_dets     detections down to sideways.track_det_thresh reach the TRACKER;
                      the quality gate (min_det_score) still keeps them from the embedder
  usable_frame_score  frames ranked by the usable-frame score (quality.py)
  mirror_live         each live crop embedded together with its mirror image
  decide_at_end       a track keeps its gated crops; if it ends unconfirmed, the
                      track_end event carries an EndJob for one final decision
                      (made off the live thread, see secondlook.py)
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .capture import Frame
from .config import Config
from .decide import (Observation, TrackEvidence, Vote, confirm, display_vote,
                     provisional_person, rematch, vote)
from .gallery import GalleryStore
from .models import Detector, Embedder, Face, align_face, embed_with_mirror, live_input_size
from .quality import Quality, assess
from .track import iou, make_tracker

# Track states shown in the UI:
#   scanning     no accepted vote yet (white box)
#   provisional  someone was voted for, not yet confirmed (amber box, name + "?")
#   confirmed    a confirmation rule fired; attendance written (green box)
#   conflict     confirmed as someone another visible track already holds (amber)
SCANNING, PROVISIONAL, CONFIRMED, CONFLICT = "scanning", "provisional", "confirmed", "conflict"

# A track counts as re-acquired only if it was missing from at least this many
# processed frames (as well as for reacquire_gap_s seconds).
REACQUIRE_MIN_MISSED = 2


@dataclass
class TrackState:
    track_id: int
    first_ts: float
    last_ts: float
    face: Face
    evidence: TrackEvidence
    status: str = SCANNING
    person_id: int | None = None          # set once confirmed
    provisional_id: int | None = None
    confirmed_score: float | None = None
    last_embed_ts: float = -math.inf
    n_embeds: int = 0
    quality: Quality | None = None
    best_crop: np.ndarray | None = None   # best aligned crop seen, for sightings / Review
    best_crop_quality: float = -1.0
    shown_vote: Vote | None = None
    disputed: bool = False                # a re-check after confirmation disagreed
    last_step: int = 0                    # engine step number when last seen
    end_candidates: list = field(default_factory=list)  # decide_at_end: gated crops since last reset


@dataclass
class EndCandidate:
    """One gated frame of a track, kept for the decision at the end of the track."""

    ts: float
    quality: float
    sharpness: float
    crop: np.ndarray | None = None       # aligned 112x112 crop (live); None when replaying a cache
    emb: np.ndarray | None = None        # embedding if already computed (live embed or cache)


@dataclass
class EndJob:
    """Everything needed to decide once more, after a track ended unconfirmed (version B)."""

    track_id: int
    first_ts: float
    last_ts: float
    candidates: list[EndCandidate]
    best_crop: np.ndarray | None = None


@dataclass
class TrackView:
    """A plain snapshot of one track for drawing and for the UI's debug overlay."""

    track_id: int
    bbox: list[float]
    status: str
    name: str | None
    person_id: int | None
    best: float | None
    runner_up: float | None
    lead: float | None
    quality_ok: bool
    quality_score: float
    quality_reasons: list[str]
    votes: int
    resets: int


@dataclass
class EngineEvent:
    type: str                 # checkin | conflict | disputed | track_end
    ts: float
    track_id: int
    person_id: int | None = None
    name: str | None = None
    score: float | None = None
    first_seen_ts: float | None = None
    crop: np.ndarray | None = None
    status: str | None = None  # track_end: the track's final status
    n_embeds: int = 0
    candidate_id: int | None = None  # disputed: who the re-check voted for instead
    embedding: np.ndarray | None = None  # track_end: pooled vector, for Review
    end_job: EndJob | None = None    # track_end with decide_at_end: the final-decision job


@dataclass
class FrameResult:
    ts: float
    index: int
    n_faces: int
    tracks: list[TrackView]
    events: list[EngineEvent]
    timings_ms: dict[str, float] = field(default_factory=dict)
    # For the rescan's triggers (secondlook.py): every detection this frame (weak ones
    # included), how many were NOT on a confirmed track, and the confirmed boxes.
    det_boxes: list[tuple[list[float], float]] = field(default_factory=list)
    unconfirmed_dets: int = 0
    confirmed_boxes: list[tuple[list[float], int]] = field(default_factory=list)
    active_unconfirmed: int = 0       # tracks in view that are not confirmed yet


class LiveFrameFaces:
    """Per-frame lazy access to crops, quality and embeddings of detected faces."""

    def __init__(self, image: np.ndarray, faces: list[Face], embedder: Embedder, cfg: Config):
        self.image, self.faces, self.embedder, self.cfg = image, faces, embedder, cfg
        self._crops: dict[int, np.ndarray] = {}
        self._quality: dict[int, Quality] = {}
        self.embed_ms = 0.0
        self.n_embedded = 0
        self.usable = cfg.on("usable_frame_score")
        self.mirror = cfg.on("mirror_live")

    def crop(self, i: int) -> np.ndarray:
        if i not in self._crops:
            # Cut from the full-resolution frame, not the detector's downscaled copy.
            self._crops[i] = align_face(self.image, self.faces[i].kps)
        return self._crops[i]

    def quality(self, i: int) -> Quality:
        if i not in self._quality:
            self._quality[i] = assess(self.faces[i], self.crop(i), self.cfg.quality,
                                      usable=self.usable,
                                      align_err_ref=self.cfg.sideways.align_err_ref)
        return self._quality[i]

    def embedding(self, i: int) -> np.ndarray | None:
        t0 = time.perf_counter()
        if self.mirror:
            # Same as enrollment: average the crop's embedding with its mirror image's.
            emb = embed_with_mirror(self.embedder, self.crop(i))
        else:
            emb = self.embedder.embed_aligned(self.crop(i))
        self.embed_ms += (time.perf_counter() - t0) * 1000
        self.n_embedded += 1
        return emb


class Engine:
    def __init__(self, cfg: Config, detector: Detector | None, embedder: Embedder | None,
                 store: GalleryStore, fps: float = 30.0):
        self.cfg = cfg
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.tracker = make_tracker(cfg.tracker, fps)
        self.tracks: dict[int, TrackState] = {}
        self._step_no = 0                 # counts processed frames
        self._gallery_version = store.get().version
        self.latest: FrameResult | None = None
        self.last_det_input: tuple[int, int] | None = None   # (w, h) tensor the detector received

    # ------------------------------------------------------------------ live path

    def detect_thresholds(self) -> tuple[float | None, float]:
        """(threshold to ask the detector for, threshold a face needs to reach the tracker).

        Baseline: both are detector.det_thresh. With weak_track_dets the tracker
        also gets boxes down to track_det_thresh. With the rescan on, the detector
        is asked for those weak boxes anyway (they are activity triggers), but only
        weak_track_dets lets them into tracking.
        """
        base = self.cfg.detector.det_thresh
        weak = self.cfg.sideways.track_det_thresh
        track = min(base, weak) if self.cfg.on("weak_track_dets") else base
        ask = min(track, weak) if self.cfg.on("rescan") else track
        return (None if ask == base else ask), track

    def process(self, frame: Frame) -> FrameResult:
        t0 = time.perf_counter()
        ask, track_thresh = self.detect_thresholds()
        size = live_input_size(self.detector, frame.image.shape, self.cfg.on("frame_shaped_input"))
        all_faces = self.detector.detect(frame.image, input_size=size, det_thresh=ask)
        det_ms = (time.perf_counter() - t0) * 1000
        faces = [f for f in all_faces if f.score >= track_thresh]
        ff = LiveFrameFaces(frame.image, faces, self.embedder, self.cfg)
        result = self.step(frame.ts, faces, ff, index=frame.index, all_faces=all_faces)
        result.timings_ms = {"detect": det_ms, "embed": ff.embed_ms,
                             "embedded": ff.n_embedded,
                             "total": (time.perf_counter() - t0) * 1000}
        self.last_det_input = getattr(self.detector, "last_input_size", None)
        self.latest = result
        return result


    # ------------------------------------------------------------- decision step

    def step(self, ts: float, faces: list[Face], frame_faces, index: int = 0,
             all_faces: list[Face] | None = None) -> FrameResult:
        """One frame of decisions. ``all_faces`` (optional) also lists detections too weak
        for tracking; they are only reported for the rescan's triggers."""
        dcfg, tcfg = self.cfg.decision, self.cfg.tracker
        end_on = self.cfg.on("decide_at_end")
        events: list[EngineEvent] = []
        gallery = self.store.get()

        # 1. A new gallery (someone enrolled or was deleted): re-match tracks in view.
        if gallery.version != self._gallery_version:
            self._gallery_version = gallery.version
            self._on_gallery_change(ts, events)

        # 2. Track. Remember which detection each tracked face came from.
        self._step_no += 1
        tracked = self.tracker.update(faces, ts)
        index_of = {id(f): i for i, f in enumerate(faces)}
        seen: list[int] = []
        for tid, face in tracked:
            t = self.tracks.get(tid)
            if t is None:
                t = TrackState(tid, ts, ts, face, TrackEvidence(dcfg))
                self.tracks[tid] = t
            elif (ts - t.last_ts > tcfg.reacquire_gap_s
                  and self._step_no - t.last_step >= REACQUIRE_MIN_MISSED + 1):
                # Rule 6: re-acquired after being lost. Requiring missed frames as
                # well as time keeps a slow laptop (< 2 fps) from resetting every frame.
                self._reset(t, "reacquired")
            t.face, t.last_ts, t.last_step = face, ts, self._step_no
            seen.append(tid)

        # 3. Boxes that overlap may have swapped people: distrust both tracks' evidence.
        for a, b in itertools.combinations(seen, 2):
            if iou(self.tracks[a].face.bbox, self.tracks[b].face.bbox) > tcfg.overlap_iou:
                self._reset(self.tracks[a], "overlap")
                self._reset(self.tracks[b], "overlap")

        # 4. Quality gate, embed selected frames, vote, confirm.
        for tid in seen:
            t = self.tracks[tid]
            i = index_of[id(t.face)]
            q = frame_faces.quality(i)
            t.quality = q
            if q.ok and q.score > t.best_crop_quality:
                t.best_crop, t.best_crop_quality = frame_faces.crop(i), q.score
            candidate = None
            if end_on and q.ok and t.status != CONFIRMED:
                # Keep every gated crop (capped) for the decision at the end of the track.
                candidate = EndCandidate(ts, q.score, q.sharpness, crop=frame_faces.crop(i))
                free = getattr(frame_faces, "free_embedding", None)
                if free is not None:     # replaying a cache: the embedding already exists
                    candidate.emb = free(i)
                self._keep_candidate(t, candidate)
            if not self._should_embed(t, q, ts):
                continue
            emb = frame_faces.embedding(i)
            if emb is None:
                continue
            if candidate is not None:
                candidate.emb = emb
            t.last_embed_ts = ts
            t.n_embeds += 1
            if t.evidence.disagrees(emb):
                self._reset(t, "embedding_jump")  # rule 6: sharp disagreement with the running mean
            obs = Observation(ts, emb, q.score, q.sharpness,
                              vote(emb, gallery, dcfg.t_abs, dcfg.lead))
            t.evidence.add(obs)
            if t.status == CONFIRMED:
                # Re-check: a clear vote for someone else flags the row for Review.
                if obs.vote.person_id not in (None, t.person_id) and not t.disputed:
                    t.disputed = True
                    ev = self._event("disputed", t, ts, t.person_id, gallery)
                    ev.candidate_id = obs.vote.person_id
                    ev.score = obs.vote.best
                    events.append(ev)
            else:
                pid = confirm(t.evidence, gallery, dcfg.rule)
                if pid is not None:
                    self._confirm(t, pid, ts, events)
            self._refresh_display(t, gallery)

        # 5. Tracks unseen for a while have left: report them and forget them.
        for tid in [k for k, t in self.tracks.items() if ts - t.last_ts > tcfg.track_lost_s]:
            t = self.tracks.pop(tid)
            if t.n_embeds > 0:
                ev = self._event("track_end", t, ts, t.person_id, gallery)
                ev.status = t.status
                ev.n_embeds = t.n_embeds
                ev.embedding, _ = t.evidence.pooled_vector()
                shown = t.shown_vote
                ev.score = shown.best if shown else None
                if end_on and t.status in (SCANNING, PROVISIONAL) and t.end_candidates:
                    ev.end_job = EndJob(t.track_id, t.first_ts, t.last_ts,
                                        list(t.end_candidates), t.best_crop)
                events.append(ev)

        views = [self._view(self.tracks[tid], gallery) for tid in seen]
        result = FrameResult(ts, index, len(faces), views, events)
        # Information for the rescan's triggers.
        on_confirmed = {id(self.tracks[tid].face) for tid in seen
                        if self.tracks[tid].status == CONFIRMED}
        every = faces if all_faces is None else all_faces
        result.det_boxes = [([float(x) for x in f.bbox], float(f.score)) for f in every]
        # A weak detection that is not one of the tracked faces is never "on a confirmed track".
        result.unconfirmed_dets = sum(1 for f in every if id(f) not in on_confirmed)
        result.confirmed_boxes = [([float(x) for x in self.tracks[tid].face.bbox],
                                   int(self.tracks[tid].person_id))
                                  for tid in seen if self.tracks[tid].status == CONFIRMED]
        result.active_unconfirmed = sum(1 for tid in seen if self.tracks[tid].status != CONFIRMED)
        self.latest = result
        return result

    # ------------------------------------------------------------------ helpers

    def _should_embed(self, t: TrackState, q: Quality, ts: float) -> bool:
        """Embed only good frames, and only as often as they can add information."""
        if not q.ok:
            return False
        gap = ts - t.last_embed_ts
        if t.status == CONFIRMED:
            return gap >= self.cfg.decision.recheck_interval_s
        if gap < self.cfg.decision.min_embed_interval_s:
            return False
        pool = t.evidence.pool()
        if len(pool) < self.cfg.decision.pool_size:
            return True
        return q.score > min(o.quality for o in pool)  # re-embed only for a better frame

    def _keep_candidate(self, t: TrackState, c: EndCandidate) -> None:
        """Keep at most end_crops_kept candidates per track, dropping the least usable."""
        t.end_candidates.append(c)
        cap = self.cfg.sideways.end_crops_kept
        if len(t.end_candidates) > cap:
            worst = min(range(len(t.end_candidates)), key=lambda k: t.end_candidates[k].quality)
            t.end_candidates.pop(worst)

    def _reset(self, t: TrackState, reason: str) -> None:
        # Rule 6 covers the end-of-track evidence too: crops from before an overlap or
        # a re-acquisition may belong to someone else.
        t.end_candidates = []
        t.evidence.reset(reason)
        t.status = SCANNING
        t.person_id = None
        t.provisional_id = None
        t.confirmed_score = None
        t.shown_vote = None
        t.disputed = False
        t.last_embed_ts = -math.inf

    def _confirm(self, t: TrackState, pid: int, ts: float, events: list[EngineEvent]) -> None:
        gallery = self.store.get()
        # One track per person: if another visible track already holds this
        # person, don't give the name to a second box.
        for other in self.tracks.values():
            if (other is not t and other.status == CONFIRMED and other.person_id == pid
                    and ts - other.last_ts <= self.cfg.tracker.reacquire_gap_s):
                if t.status != CONFLICT:
                    events.append(self._event("conflict", t, ts, pid, gallery))
                t.status = CONFLICT
                t.provisional_id = pid
                return
        shown = display_vote(t.evidence, gallery, self.cfg.decision.rule)
        t.status = CONFIRMED
        t.person_id = pid
        t.confirmed_score = shown.best if shown and shown.best is not None else None
        ev = self._event("checkin", t, ts, pid, gallery)
        ev.score = t.confirmed_score
        events.append(ev)

    def _on_gallery_change(self, ts: float, events: list[EngineEvent]) -> None:
        gallery = self.store.get()
        for t in self.tracks.values():
            if t.status == CONFIRMED and t.person_id in gallery.names:
                continue
            # The person may have been deleted, or the track wasn't confirmed:
            # re-score its recent embeddings against the new gallery.
            if t.status == CONFIRMED:
                t.status, t.person_id = SCANNING, None
            pid = rematch(t.evidence, gallery, self.cfg.decision.rule)
            if pid is not None:
                self._confirm(t, pid, ts, events)
            elif t.status == CONFLICT:
                t.status = SCANNING
            self._refresh_display(t, gallery)

    def _refresh_display(self, t: TrackState, gallery) -> None:
        t.shown_vote = display_vote(t.evidence, gallery, self.cfg.decision.rule)
        if t.status in (CONFIRMED, CONFLICT):
            return
        t.provisional_id = provisional_person(t.evidence)
        t.status = PROVISIONAL if t.provisional_id is not None else SCANNING

    def _event(self, kind: str, t: TrackState, ts: float, pid: int | None, gallery) -> EngineEvent:
        return EngineEvent(type=kind, ts=ts, track_id=t.track_id, person_id=pid,
                           name=gallery.names.get(pid) if pid is not None else None,
                           first_seen_ts=t.first_ts, crop=t.best_crop)

    def _view(self, t: TrackState, gallery) -> TrackView:
        pid = t.person_id if t.status == CONFIRMED else t.provisional_id
        v = t.shown_vote
        q = t.quality
        return TrackView(
            track_id=t.track_id,
            bbox=[float(x) for x in t.face.bbox],
            status=t.status,
            name=gallery.names.get(pid) if pid is not None else None,
            person_id=pid,
            best=v.best if v else None,
            runner_up=v.runner_up if v else None,
            lead=v.lead if v else None,
            quality_ok=bool(q.ok) if q else False,
            quality_score=float(q.score) if q else 0.0,
            quality_reasons=list(q.reasons) if q else [],
            votes=len(t.evidence.observations),
            resets=len(t.evidence.resets),
        )
