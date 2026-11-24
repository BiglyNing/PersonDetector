"""Evaluation: replay recorded clips through the live decision logic and count
attendance outcomes per pass (docs/DESIGN.md, "Measure attendance").

Two stages, so changing a rule or threshold never re-runs the models:

1. ``cache_clip``: run the detector and recognizer over every frame ONCE per
   detector configuration and save per-frame detections, quality measurements
   and embeddings to a pickle under data/.
2. ``replay``: feed the cache through ``Engine.step`` (the same code the live
   app runs) with any config: rule R1/R2/R3, thresholds, quality gate, and the
   night-2 switches.

``score`` then compares check-ins with the pass log (who, type, start, end
[, direction]) and puts every miss into exactly one bucket:

  detector   no face was detected at all during the pass
  crop       faces were detected, but none passed the quality gate
  recognizer usable faces were embedded, but none voted for the right person
  decision   the right person got votes, but no confirmation rule fired

Night 2 additions:
  * ``live_timing=True`` simulates the live loop dropping frames it can't keep
    up with, from the per-frame detector times measured while caching (version A).
  * Late (second-look) check-ins are attributed by when the person was SEEN and
    timed by when the decision was DONE (simulated worker queue, see ``_simulate_queue``).
  * Pass types: standing | approaching | crossing_glance | crossing_profile |
    sideways (older logs) | visitor, with an optional direction (left/right).
"""

from __future__ import annotations

import copy
import csv
import pickle
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .capture import VideoFileReader
from .config import Config
from .engine import Engine
from .gallery import Gallery, GalleryStore
from .models import Detector, Embedder, Face, align_face, embed_with_mirror, live_input_size as _live_size
from .quality import alignment_error, estimate_yaw, from_measurements, sharpness

MIN_CACHE_FACE_PX = 12  # embed every face at least this big, so the gate can be tuned later
CHECKIN_GRACE_S = 1.0   # a check-in up to 1 s before/after a person's pass still counts for it
PASS_TYPES = ["standing", "approaching", "crossing_glance", "crossing_profile", "sideways", "visitor"]
REPORT_TYPES = ["standing", "sideways", "approaching", "crossing_glance", "crossing_profile"]
CROSSING_TYPES = ("crossing_glance", "crossing_profile", "sideways")
DIRECTIONS = ("", "left", "right")


# --------------------------------------------------------------------------- pass logs

@dataclass
class PassRecord:
    who: str
    type: str      # one of PASS_TYPES
    start: float   # seconds from the start of the video
    end: float
    direction: str = ""   # crossing passes: "left" or "right" (the way the person walks)

    @property
    def key(self) -> str:
        """Report bucket: the type, plus the direction for crossing passes."""
        return f"{self.type}/{self.direction}" if self.direction else self.type


def read_pass_log(path: Path) -> list[PassRecord]:
    """Read who,type,start,end[,direction] CSV (written by record_session.py or by hand)."""
    passes = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            try:
                p = PassRecord(row["who"].strip(), row["type"].strip().lower(),
                               float(row["start"]), float(row["end"]),
                               (row.get("direction") or "").strip().lower())
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{i}: expected columns who,type,start,end ({exc})") from exc
            if p.type not in PASS_TYPES:
                raise ValueError(f"{path}:{i}: type must be one of {PASS_TYPES}, got {p.type!r}")
            if p.direction not in DIRECTIONS:
                raise ValueError(f"{path}:{i}: direction must be left, right or empty, got {p.direction!r}")
            if p.end <= p.start:
                raise ValueError(f"{path}:{i}: end ({p.end}) must be after start ({p.start})")
            passes.append(p)
    return passes


# --------------------------------------------------------------------------- caching

@dataclass
class CachedFace:
    bbox: np.ndarray
    kps: np.ndarray
    score: float
    size: float
    sharpness: float
    yaw: float
    emb: np.ndarray | None
    emb_mirror: np.ndarray | None = None   # crop + mirror image, averaged (mirror_live)


@dataclass
class ClipCache:
    clip: str
    detector: str
    embedder: str
    roi: list[float] | None
    fps: float
    frames: list[tuple[float, list[CachedFace]]]   # (ts, faces)
    detect_ms: list[float] = field(default_factory=list)
    embed_ms: list[float] = field(default_factory=list)
    input_size: tuple[int, int] | None = None      # detector tensor (w, h) actually used
    det_thresh: float | None = None                # detections cached down to this score
    mirror: bool = False


def cache_path_for(clip: Path, detector: Detector, embedder: Embedder, roi, out_dir: Path,
                   input_mode: str = "square", det_thresh: float | None = None,
                   mirror: bool = False) -> Path:
    roi_tag = "full" if not roi else "roi" + "_".join(f"{v:.2f}" for v in roi)
    extra = ""
    if input_mode != "square" or det_thresh is not None or mirror:
        extra = f"__{input_mode}" + (f"_t{det_thresh:.2f}" if det_thresh is not None else "") \
            + ("_m" if mirror else "")
    return out_dir / f"{clip.stem}__{detector.name}__{embedder.name}__{roi_tag}{extra}.pkl"


def live_input_size(detector: Detector, shape, input_mode: str) -> tuple[int, int] | None:
    """The detector input the live path uses for this frame: "square" or "frame" (shaped)."""
    return _live_size(detector, shape, input_mode == "frame")


def cache_clip(clip: Path, detector: Detector, embedder: Embedder, out_dir: Path,
               roi=None, force: bool = False, progress: bool = False,
               input_mode: str = "square", det_thresh: float | None = None,
               mirror: bool = False) -> ClipCache:
    """Detect + embed every frame once; reuse the saved cache on later runs.

    ``input_mode`` "square" (baseline det_size x det_size) or "frame" (frame-shaped);
    ``det_thresh`` caches weaker detections too (replay filters per config);
    ``mirror`` also stores mirror-averaged embeddings.
    """
    path = cache_path_for(clip, detector, embedder, roi, out_dir, input_mode, det_thresh, mirror)
    if path.exists() and not force and path.stat().st_mtime >= clip.stat().st_mtime:
        with open(path, "rb") as f:
            return pickle.load(f)
    reader = VideoFileReader(clip)
    cache = ClipCache(str(clip), detector.name, embedder.name, roi, reader.fps, [],
                      det_thresh=det_thresh, mirror=mirror)
    t_start = time.perf_counter()
    for frame in reader:
        size = live_input_size(detector, frame.image.shape, input_mode)
        t0 = time.perf_counter()
        faces = detector.detect(frame.image, input_size=size, det_thresh=det_thresh)
        cache.detect_ms.append((time.perf_counter() - t0) * 1000)
        if cache.input_size is None:
            cache.input_size = getattr(detector, "last_input_size", None)
        cached = []
        for f in faces:
            crop = align_face(frame.image, f.kps)
            emb = emb_m = None
            if f.size >= MIN_CACHE_FACE_PX:
                t1 = time.perf_counter()
                emb = embedder.embed_aligned(crop)
                cache.embed_ms.append((time.perf_counter() - t1) * 1000)
                if mirror:
                    emb_m = embed_with_mirror(embedder, crop)
            cached.append(CachedFace(f.bbox, f.kps, f.score, f.size, sharpness(crop),
                                     estimate_yaw(f.kps), emb, emb_m))
        cache.frames.append((frame.ts, cached))
        if progress and frame.index % 200 == 0:
            print(f"  {clip.name}: frame {frame.index}/{reader.frame_count} "
                  f"({time.perf_counter() - t_start:.0f}s)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(cache, f)
    return cache


class CachedFrameFaces:
    """Gives Engine.step the same interface as live frames, from the cache."""

    def __init__(self, faces: list[CachedFace], cfg: Config):
        self.faces, self.cfg = faces, cfg
        self.usable = cfg.on("usable_frame_score")
        self.mirror = cfg.on("mirror_live")
        self.n_embedded = 0          # recognizer calls the live path would have made

    def crop(self, i: int):
        return None  # crops aren't cached; only the Review page needs them

    def quality(self, i: int):
        f = self.faces[i]
        align = alignment_error(f.kps) if self.usable else None
        return from_measurements(f.size, f.sharpness, f.yaw, f.score, self.cfg.quality, align,
                                 self.cfg.sideways.align_err_ref)

    def free_embedding(self, i: int):
        """The cached embedding, without counting a recognizer call (decide-at-end bookkeeping)."""
        f = self.faces[i]
        if self.mirror and f.emb_mirror is not None:
            return f.emb_mirror
        return f.emb

    def embedding(self, i: int):
        self.n_embedded += 1
        return self.free_embedding(i)


# --------------------------------------------------------------------------- gallery

def load_enrollment(folder: Path, detector: Detector, embedder: Embedder) -> Gallery:
    """One or more photos per person: <folder>/<Name>.jpg, or <folder>/<Name>__2.jpg for
    extra photos of the same person (angled enrollment). Name = file stem before '__'."""
    from .enroll import decode_image

    rows, ids = [], {}
    for path in sorted(p for p in folder.iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".heif")):
        name = path.stem.split("__")[0]
        img = decode_image(path.read_bytes())
        inner = getattr(detector, "inner", detector)
        faces = inner.detect(img)
        if not faces:
            raise ValueError(f"no face found in enrollment photo {path}")
        face = max(faces, key=lambda f: f.area)
        pid = ids.setdefault(name, len(ids) + 1)
        rows.append((pid, name, embed_with_mirror(embedder, align_face(img, face.kps))))
    return Gallery.from_rows(rows, model=embedder.name, dim=embedder.dim)


def session_clips(folder: Path) -> list[tuple[Path, Path]]:
    """(clip, pass log) pairs in a session folder: <clip>.mp4 + <clip>_passes.csv (or passes.csv)."""
    pairs = []
    for clip in sorted(folder.glob("*.mp4")) + sorted(folder.glob("*.avi")):
        for log in (folder / f"{clip.stem}_passes.csv", folder / "passes.csv"):
            if log.exists():
                pairs.append((clip, log))
                break
    if not pairs:
        raise FileNotFoundError(f"no clips with pass logs in {folder}")
    return pairs


def load_session(folder: Path, detector: Detector, embedder: Embedder, cache_dir: Path,
                 roi=None, enroll_dir: Path | None = None, progress: bool = True,
                 only: str | None = None):
    """Gallery from <folder>/enroll plus cached (clip, passes) pairs for every clip
    (or only the clips whose name contains ``only``, e.g. one camera)."""
    gallery = load_enrollment(enroll_dir or folder / "enroll", detector, embedder)
    caches = []
    clips = [(c, log) for c, log in session_clips(folder) if not only or only in c.name]
    if not clips:
        raise FileNotFoundError(f"no clips matching {only!r} in {folder}")
    for clip, log in clips:
        if progress:
            print(f"  caching {clip.name} ({detector.name} + {embedder.name}, roi={roi})", flush=True)
        cache = cache_clip(clip, detector, embedder, cache_dir, roi=roi, progress=progress)
        caches.append((cache, read_pass_log(log)))
    return gallery, caches


# --------------------------------------------------------------------------- replay

@dataclass
class Observed:
    """What happened in one frame, kept for miss attribution."""

    ts: float
    n_faces: int
    n_usable: int                 # faces that passed the quality gate
    votes: list[str]              # names voted for by embeddings in this frame
    best_names: list[str]         # top-scoring person per embedding, even if not accepted
    best_scores: list[float] = field(default_factory=list)  # that top person's score
    leads: list[float | None] = field(default_factory=list)  # top minus runner-up


@dataclass
class ReplayResult:
    checkins: list[dict]          # {"ts" (seen), "done_ts", "name", "track_id", "score", "new_row", "late"}
    observed: list[Observed]
    roster: list[str]
    jobs: list[dict] = field(default_factory=list)      # second-look jobs, with simulated timing
    dropped: list[dict] = field(default_factory=list)   # dropped passes (memory limit)
    frames_processed: int = 0
    frames_total: int = 0
    sim_fps: float | None = None   # simulated live processing rate (live_timing)
    queue_peak: int = 0
    drain_s: list[float] = field(default_factory=list)


def _next_frame(frames, i: int, cost_s: float) -> int:
    """Live loop: after spending cost_s on frame i, it takes the NEWEST frame captured by then."""
    t_done = frames[i][0] + cost_s
    j = i + 1
    while j + 1 < len(frames) and frames[j + 1][0] <= t_done:
        j += 1
    return j


def _simulate_queue(jobs: list[dict]) -> tuple[int, list[float]]:
    """One worker, jobs in arrival order: fill in start/done times, return (peak queue, drain times).

    Service time is the CPU time each job took when replayed here (uncontended,
    full threads): the real worker shares the CPU with the live path, so the
    real-time run (scripts/realtime_check.py) is the check on these numbers.
    """
    free_at, peak, drains, busy_start = -float("inf"), 0, [], None
    for k, j in enumerate(jobs):
        if j["queued_at"] >= free_at and busy_start is not None:
            drains.append(free_at - busy_start)
            busy_start = None
        if busy_start is None:
            busy_start = j["queued_at"]
        j["started"] = max(j["queued_at"], free_at)
        j["done"] = j["started"] + j["process_s"]
        free_at = j["done"]
        waiting = sum(1 for o in jobs[:k + 1] if o["queued_at"] <= j["queued_at"] < o.get("started", 1e18))
        peak = max(peak, waiting)
    if busy_start is not None:
        drains.append(free_at - busy_start)
    return peak, drains


def replay(cache: ClipCache, cfg: Config, gallery: Gallery, live_timing: bool = False,
           video: Path | None = None, detector: Detector | None = None,
           embedder: Embedder | None = None) -> ReplayResult:
    """Replay a cached clip through Engine.step (and, if switched on, the second look).

    The rescan needs the real frames, so it runs only when ``video``, ``detector``
    and ``embedder`` are given; it then reads the clip alongside the cache and
    buffers every frame, exactly as the capture thread would.
    """
    from .secondlook import JobOutcome, SecondLook

    engine = Engine(cfg, None, None, GalleryStore(gallery), cache.fps)
    store = engine.store
    names = gallery.names
    rows: set[str] = set()
    checkins, observed = [], []
    det_ms = cache.detect_ms
    emb_ms = statistics.median(cache.embed_ms) if cache.embed_ms else 25.0
    if cfg.on("mirror_live"):
        emb_ms *= 2
    track_thresh = engine.detect_thresholds()[1]
    outcomes: list[JobOutcome] = []

    def on_outcome(out: JobOutcome):
        outcomes.append(out)

    rescan = cfg.on("rescan") and video is not None and detector is not None
    end_on = cfg.on("decide_at_end")
    sl = None
    if rescan or end_on:
        c2 = copy.deepcopy(cfg)
        if not rescan:
            c2.sideways.rescan = False
        sl = SecondLook(c2, detector, embedder, store, on_outcome, sync=True)
    reader = iter(VideoFileReader(video)) if (sl is not None and sl.buffer is not None) else None

    def record(result, ts):
        for e in result.events:
            if e.type == "checkin":
                new = e.name not in rows   # mirrors UNIQUE(meeting, person)
                rows.add(e.name)
                checkins.append({"ts": e.ts, "done_ts": e.ts, "name": e.name, "track_id": e.track_id,
                                 "score": e.score, "new_row": new, "late": False})
        if sl is not None:
            n_before = len(outcomes)
            sl.observe(result)
            for out in outcomes[n_before:]:
                if out.kind == "end":
                    # Cached embeddings make the replayed job nearly free; charge what the
                    # live worker would spend embedding the crops it had not embedded yet.
                    out.process_s = out.frames * emb_ms / 1000
                    out.queued_at = ts

    last_ts, i, n_proc = 0.0, 0, 0
    frames = cache.frames
    while i < len(frames):
        ts, cfaces = frames[i]
        if reader is not None:
            # Feed every captured frame up to this one into the buffer (capture never drops).
            while sl.buffer.frames_in <= i:
                fr = next(reader)
                sl.add_frame_sync(fr.image, fr.ts, fr.index)
        all_faces = [Face(c.bbox, c.kps, c.score) for c in cfaces]
        keep = [k for k, f in enumerate(all_faces) if f.score >= track_thresh]
        faces = [all_faces[k] for k in keep]
        ff = CachedFrameFaces([cfaces[k] for k in keep], cfg)
        result = engine.step(ts, faces, ff, all_faces=all_faces)
        n_proc += 1
        last_ts = ts
        votes, best, best_scores, leads = [], [], [], []
        for t in engine.tracks.values():
            obs = t.evidence.observations
            if obs and obs[-1].ts == ts and obs[-1].vote is not None:
                v = obs[-1].vote
                if v.person_id is not None:
                    votes.append(names[v.person_id])
                if v.best_id is not None:
                    best.append(names[v.best_id])
                    best_scores.append(v.best)
                    leads.append(v.lead)
        usable = sum(1 for k in range(len(ff.faces)) if ff.quality(k).ok)
        observed.append(Observed(ts, len(faces), usable, votes, best, best_scores, leads))
        record(result, ts)
        if live_timing:
            cost_s = ((det_ms[i] if i < len(det_ms) else 50.0) + ff.n_embedded * emb_ms + 2.0) / 1000
            i = _next_frame(frames, i, cost_s)
        else:
            i += 1
    if reader is not None:
        for fr in reader:   # the rest of the clip still reaches the buffer
            sl.add_frame_sync(fr.image, fr.ts, fr.index)
    end_ts = last_ts + cfg.tracker.track_lost_s + 1
    result = engine.step(end_ts, [], None)
    record(result, end_ts)
    if sl is not None:
        sl.flush()

    # Second-look outcomes: simulate one worker draining the queue, then add late check-ins.
    jobs = [{"kind": o.kind, "queued_at": o.queued_at, "process_s": o.process_s,
             "start": o.start, "end": o.end, "outcome": o} for o in outcomes]
    jobs.sort(key=lambda j: j["queued_at"])
    peak, drains = _simulate_queue(jobs)
    for j in jobs:
        for c in j["outcome"].checkins:
            name = names.get(c.person_id)
            if name is None:
                continue
            new = name not in rows
            rows.add(name)
            checkins.append({"ts": c.last_ts, "done_ts": j["done"], "name": name, "track_id": -1,
                             "score": c.score, "new_row": new, "late": True,
                             "source": "decide_at_end" if c.source == "end" else "rescan"})
    checkins.sort(key=lambda c: c["done_ts"])
    span = frames[-1][0] - frames[0][0] if len(frames) > 1 else 0
    return ReplayResult(checkins, observed, sorted(names.values()),
                        jobs=[{k: v for k, v in j.items() if k != "outcome"} | {
                            "checkins": len(j["outcome"].checkins), "conflicts": j["outcome"].conflicts,
                            "embeds": j["outcome"].embeds, "find_calls": j["outcome"].find_calls,
                            "zoom_calls": j["outcome"].zoom_calls} for j in jobs],
                        dropped=list(sl.dropped) if sl is not None else [],
                        frames_processed=n_proc, frames_total=len(frames),
                        sim_fps=(n_proc / span) if span > 0 else None,
                        queue_peak=peak, drain_s=drains)


# --------------------------------------------------------------------------- scoring

@dataclass
class PassOutcome:
    who: str
    type: str
    start: float
    end: float
    result: str                # correct | wrong_name | missed | visitor_ok | visitor_false
    checked_in_as: str | None
    time_to_checkin: float | None   # from pass start to the decision (late ones: when DONE)
    miss_reason: str | None    # detector | crop | recognizer | decision (misses only)
    false_names: list[str] = field(default_factory=list)  # wrong names given during this pass
    max_score: float | None = None  # visitors: the highest score any embedded frame reached
    direction: str = ""
    late: bool = False              # named by a second look (decide-at-end or rescan)
    delay_after_end: float | None = None   # late: seconds from pass end to the name

    @property
    def key(self) -> str:
        return f"{self.type}/{self.direction}" if self.direction else self.type


def _assign_checkins(passes: list[PassRecord], checkins: list[dict]) -> tuple[dict, list[dict]]:
    """Give each check-in to exactly one pass, by when the person was SEEN (``ts``).

    1. A pass by the person who was named, within CHECKIN_GRACE_S of it on either
       side: correct. (The detector often sees a face a frame or two before a
       hand-pressed or annotated pass starts, and confirmation can lag its end.)
    2. Otherwise the most recently started pass active at that moment: a false check-in.
    3. Otherwise no pass was active: a false check-in outside any pass.
    """
    by_pass: dict[int, list[dict]] = {i: [] for i in range(len(passes))}
    outside = []
    for c in checkins:
        t = c["ts"]
        own = [i for i, p in enumerate(passes) if p.who == c["name"]
               and p.start - CHECKIN_GRACE_S <= t <= p.end + CHECKIN_GRACE_S]
        active = [i for i, p in enumerate(passes) if p.start <= t <= p.end + CHECKIN_GRACE_S]
        if own:
            by_pass[own[0]].append(c)
        elif active:
            by_pass[max(active, key=lambda i: passes[i].start)].append(c)
        else:
            outside.append(c)
    return by_pass, outside


def score(passes: list[PassRecord], rr: ReplayResult) -> tuple[list[PassOutcome], list[dict]]:
    """Outcome per pass, plus false check-ins that happened outside every pass."""
    roster = set(rr.roster)
    by_pass, outside = _assign_checkins(passes, rr.checkins)
    outcomes = []
    for i, p in enumerate(passes):
        cs = by_pass[i]
        mine = sorted([c for c in cs if c["name"] == p.who], key=lambda c: c.get("done_ts", c["ts"]))
        false_names = [c["name"] for c in cs if c["name"] != p.who]
        frames = [o for o in rr.observed if p.start <= o.ts <= p.end]
        if p.type == "visitor" or p.who not in roster:
            scores = [s for o in frames for s in o.best_scores]
            outcomes.append(PassOutcome(p.who, "visitor", p.start, p.end,
                                        "visitor_false" if false_names else "visitor_ok",
                                        false_names[0] if false_names else None, None, None,
                                        false_names, max(scores) if scores else None, p.direction))
        elif mine:
            first = mine[0]
            done = first.get("done_ts", first["ts"])
            late = bool(first.get("late"))
            outcomes.append(PassOutcome(p.who, p.type, p.start, p.end, "correct", p.who,
                                        done - p.start, None, false_names, None, p.direction, late,
                                        (done - p.end) if late else None))
        elif false_names:
            outcomes.append(PassOutcome(p.who, p.type, p.start, p.end, "wrong_name",
                                        false_names[0], None, None, false_names, None, p.direction))
        else:
            outcomes.append(PassOutcome(p.who, p.type, p.start, p.end, "missed", None, None,
                                        _attribute_miss(p.who, frames), [], None, p.direction))
    return outcomes, outside


def _attribute_miss(who: str, frames: list[Observed]) -> str:
    if not any(o.n_faces for o in frames):
        return "detector"
    if not any(o.n_usable for o in frames):
        return "crop"
    if not any(who in o.votes for o in frames):
        return "recognizer"
    return "decision"


def _med(xs):
    return round(statistics.median(xs), 2) if xs else None


def summarize(outcomes: list[PassOutcome], rr: ReplayResult, outside: list[dict] | None = None) -> dict:
    """Raw counts per pass type (and direction), plus the totals the design asks for."""
    outside = outside or []
    s: dict = {"roster_size": len(rr.roster), "by_type": {}}
    keys = list(REPORT_TYPES[:3]) + sorted({o.key for o in outcomes if o.type != "visitor"} - set(REPORT_TYPES[:3]))
    for t in keys:
        os_ = [o for o in outcomes if o.key == t]
        times = [o.time_to_checkin for o in os_ if o.time_to_checkin is not None]
        s["by_type"][t] = {"passes": len(os_),
                           "correct": sum(o.result == "correct" for o in os_),
                           "wrong_name": sum(o.result == "wrong_name" for o in os_),
                           "missed": sum(o.result == "missed" for o in os_),
                           "late": sum(o.late for o in os_),
                           "time_median": _med(times),
                           "time_worst": round(max(times), 2) if times else None}
    vis = [o for o in outcomes if o.type == "visitor"]
    s["visitor_passes"] = len(vis)
    # Zero false check-ins can hide a thin margin: report how close visitors came.
    vis_scores = [o.max_score for o in vis if o.max_score is not None]
    s["visitor_max_score"] = round(max(vis_scores), 3) if vis_scores else None
    s["visitor_false_checkins"] = sum(o.result == "visitor_false" for o in vis)
    # Every wrong name given during an enrolled person's pass, plus any outside all passes.
    s["wrong_names"] = sum(len(o.false_names) for o in outcomes if o.type != "visitor") + len(outside)
    s["false_checkins_outside_passes"] = len(outside)
    s["false_checkins"] = s["wrong_names"] + s["visitor_false_checkins"]
    s["correct"] = sum(o.result == "correct" for o in outcomes)
    s["enrolled_passes"] = len(outcomes) - len(vis)
    # UNIQUE(meeting, person) makes duplicate rows impossible; repeat confirmations are reported.
    s["duplicate_rows"] = 0
    s["repeat_confirmations"] = sum(not c["new_row"] for c in rr.checkins)
    times = [o.time_to_checkin for o in outcomes if o.time_to_checkin is not None]
    s["time_to_checkin_median"] = _med(times)
    s["time_to_checkin_worst"] = round(max(times), 2) if times else None
    late = [o.delay_after_end for o in outcomes if o.late and o.delay_after_end is not None]
    s["late_checkins"] = len(late)
    s["late_delay_median"] = _med(late)
    s["late_delay_worst"] = round(max(late), 2) if late else None
    s["misses_by_cause"] = {c: sum(o.miss_reason == c for o in outcomes if o.result == "missed")
                            for c in ["detector", "crop", "recognizer", "decision"]}
    s["queue_peak"] = rr.queue_peak
    s["drain_s_max"] = round(max(rr.drain_s), 2) if rr.drain_s else None
    s["dropped_passes"] = list(rr.dropped)
    s["jobs"] = len(rr.jobs)
    s["sim_fps"] = round(rr.sim_fps, 1) if rr.sim_fps else None
    return s


# --------------------------------------------------------------------------- tuning

def with_rule(cfg: Config, rule: str, threshold: float | None = None) -> Config:
    """A copy of the config using one rule and (optionally) one threshold.

    R1's threshold is its own stricter r1_t_abs; for R2/R3 it is t_abs.
    """
    c = copy.deepcopy(cfg)
    c.decision.rule = rule
    if threshold is not None:
        if rule == "R1":
            c.decision.r1_t_abs = threshold
        else:
            c.decision.t_abs = threshold
    return c


def tune_rule(caches: list[tuple[ClipCache, list[PassRecord]]], cfg: Config, gallery: Gallery,
              rule: str, thresholds=None) -> tuple[float | None, dict]:
    """Lowest threshold with ZERO false check-ins (wrong names + visitors) on the tuning set.

    Lower thresholds catch more people, so the lowest safe one maximises correct
    check-ins. Returns (threshold, summary at that threshold); (None, {}) if no
    threshold in the sweep reaches zero.
    """
    thresholds = thresholds or [round(x, 2) for x in np.arange(0.20, 0.81, 0.01)]
    for th in thresholds:
        c = with_rule(cfg, rule, th)
        summary = evaluate(caches, c, gallery)
        if summary["false_checkins"] == 0:
            return th, summary
    return None, {}


def evaluate(caches: list[tuple[ClipCache, list[PassRecord]]], cfg: Config, gallery: Gallery,
             live_timing: bool = False, videos: list[Path] | None = None,
             detector: Detector | None = None, embedder: Embedder | None = None) -> dict:
    """Replay several clips with one config and merge their counts."""
    all_outcomes, all_outside, merged = [], [], None
    for k, (cache, passes) in enumerate(caches):
        video = videos[k] if videos else None
        rr = replay(cache, cfg, gallery, live_timing, video, detector, embedder)
        outs, outside = score(passes, rr)
        all_outcomes += outs
        all_outside += outside
        if merged is None:
            merged = rr
        else:
            merged = ReplayResult(merged.checkins + rr.checkins, merged.observed + rr.observed, rr.roster,
                                  merged.jobs + rr.jobs, merged.dropped + rr.dropped,
                                  merged.frames_processed + rr.frames_processed,
                                  merged.frames_total + rr.frames_total,
                                  rr.sim_fps, max(merged.queue_peak, rr.queue_peak),
                                  merged.drain_s + rr.drain_s)
    summary = summarize(all_outcomes, merged, all_outside)
    summary["outcomes"] = all_outcomes
    return summary


def format_summary(name: str, s: dict) -> str:
    """A small Markdown table of raw counts, always with roster size."""
    lines = [f"**{name}**: roster size {s['roster_size']}",
             "",
             "| Count | Value |",
             "| --- | --- |"]
    for t, c in s["by_type"].items():
        if c["passes"] == 0 and t not in REPORT_TYPES[:3]:
            continue
        late = f" ({c['late']} late)" if c.get("late") else ""
        lines.append(f"| Correct check-ins, {t} | {c['correct']} of {c['passes']} passes{late} |")
    lines += [f"| Wrong names | {s['wrong_names']} |",
              f"| ...of which check-ins outside any logged pass (is the pass log complete?) | "
              f"{s['false_checkins_outside_passes']} |",
              f"| Visitor false check-ins | {s['visitor_false_checkins']} of {s['visitor_passes']} visitor passes |",
              f"| Highest score any visitor frame reached (keep T_ABS above it) | {s['visitor_max_score']} |",
              f"| Duplicate attendance rows | {s['duplicate_rows']} (repeat confirmations: {s['repeat_confirmations']}) |",
              f"| Time to check-in, median / worst | {s['time_to_checkin_median']} s / {s['time_to_checkin_worst']} s |",
              "| Misses by cause (detector / crop / recognizer / decision) | "
              + " / ".join(str(v) for v in s["misses_by_cause"].values()) + " |"]
    if s.get("late_checkins"):
        lines.append(f"| Late (second-look) names, delay after pass end median / worst | "
                     f"{s['late_checkins']}: {s['late_delay_median']} s / {s['late_delay_worst']} s |")
    if s.get("jobs"):
        lines.append(f"| Second-look jobs / queue peak / longest drain / dropped passes | "
                     f"{s['jobs']} / {s['queue_peak']} / {s['drain_s_max']} s / {len(s['dropped_passes'])} |")
    return "\n".join(lines)
