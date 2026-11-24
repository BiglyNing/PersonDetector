"""Evaluation: replay recorded clips through the live decision logic and count
attendance outcomes per pass (docs/DESIGN.md, "Measure attendance").

Two stages, so changing a rule or threshold never re-runs the models:

1. ``cache_clip``: run the detector and recognizer over every frame ONCE per
   detector configuration and save per-frame detections, quality measurements
   and embeddings to a pickle under data/.
2. ``replay``: feed the cache through ``Engine.step`` (the same code the live
   app runs) with any config: rule R1/R2/R3, thresholds, quality gate.

``score`` then compares check-ins with the pass log (who, type, start, end) and
puts every miss into exactly one bucket:

  detector   no face was detected at all during the pass
  crop       faces were detected, but none passed the quality gate
  recognizer usable faces were embedded, but none voted for the right person
  decision   the right person got votes, but no confirmation rule fired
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
from .models import Detector, Embedder, Face, align_face, embed_with_mirror
from .quality import estimate_yaw, from_measurements, sharpness

MIN_CACHE_FACE_PX = 12  # embed every face at least this big, so the gate can be tuned later
CHECKIN_GRACE_S = 1.0   # a check-in up to 1 s before/after a person's pass still counts for it
PASS_TYPES = ["standing", "sideways", "approaching", "visitor"]


# --------------------------------------------------------------------------- pass logs

@dataclass
class PassRecord:
    who: str
    type: str      # standing | sideways | approaching | visitor
    start: float   # seconds from the start of the video
    end: float


def read_pass_log(path: Path) -> list[PassRecord]:
    """Read who,type,start,end CSV (written by record_session.py or by hand)."""
    passes = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            try:
                p = PassRecord(row["who"].strip(), row["type"].strip().lower(),
                               float(row["start"]), float(row["end"]))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{i}: expected columns who,type,start,end ({exc})") from exc
            if p.type not in PASS_TYPES:
                raise ValueError(f"{path}:{i}: type must be one of {PASS_TYPES}, got {p.type!r}")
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


def cache_path_for(clip: Path, detector: Detector, embedder: Embedder, roi, out_dir: Path) -> Path:
    roi_tag = "full" if not roi else "roi" + "_".join(f"{v:.2f}" for v in roi)
    return out_dir / f"{clip.stem}__{detector.name}__{embedder.name}__{roi_tag}.pkl"


def cache_clip(clip: Path, detector: Detector, embedder: Embedder, out_dir: Path,
               roi=None, force: bool = False, progress: bool = False) -> ClipCache:
    """Detect + embed every frame once; reuse the saved cache on later runs."""
    path = cache_path_for(clip, detector, embedder, roi, out_dir)
    if path.exists() and not force and path.stat().st_mtime >= clip.stat().st_mtime:
        with open(path, "rb") as f:
            return pickle.load(f)
    reader = VideoFileReader(clip)
    cache = ClipCache(str(clip), detector.name, embedder.name, roi, reader.fps, [])
    t_start = time.perf_counter()
    for frame in reader:
        t0 = time.perf_counter()
        faces = detector.detect(frame.image)
        cache.detect_ms.append((time.perf_counter() - t0) * 1000)
        cached = []
        for f in faces:
            crop = align_face(frame.image, f.kps)
            emb = None
            if f.size >= MIN_CACHE_FACE_PX:
                t1 = time.perf_counter()
                emb = embedder.embed_aligned(crop)
                cache.embed_ms.append((time.perf_counter() - t1) * 1000)
            cached.append(CachedFace(f.bbox, f.kps, f.score, f.size, sharpness(crop),
                                     estimate_yaw(f.kps), emb))
        cache.frames.append((frame.ts, cached))
        if progress and frame.index % 100 == 0:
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

    def crop(self, i: int):
        return None  # crops aren't cached; only the Review page needs them

    def quality(self, i: int):
        f = self.faces[i]
        return from_measurements(f.size, f.sharpness, f.yaw, f.score, self.cfg.quality)

    def embedding(self, i: int):
        return self.faces[i].emb


# --------------------------------------------------------------------------- gallery

def load_enrollment(folder: Path, detector: Detector, embedder: Embedder) -> Gallery:
    """One photo per person: <folder>/<Name>.jpg (or .png/.heic). Name = file stem."""
    from .enroll import decode_image

    rows = []
    for i, path in enumerate(sorted(p for p in folder.iterdir()
                                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".heif"))):
        img = decode_image(path.read_bytes())
        inner = getattr(detector, "inner", detector)
        faces = inner.detect(img)
        if not faces:
            raise ValueError(f"no face found in enrollment photo {path}")
        face = max(faces, key=lambda f: f.area)
        rows.append((i + 1, path.stem, embed_with_mirror(embedder, align_face(img, face.kps))))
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


@dataclass
class ReplayResult:
    checkins: list[dict]          # {"ts", "name", "track_id", "score", "new_row"}
    observed: list[Observed]
    roster: list[str]


def replay(cache: ClipCache, cfg: Config, gallery: Gallery) -> ReplayResult:
    engine = Engine(cfg, None, None, GalleryStore(gallery), cache.fps)
    names = gallery.names
    rows: set[str] = set()
    checkins, observed = [], []
    last_ts = 0.0
    for ts, cfaces in cache.frames:
        faces = [Face(c.bbox, c.kps, c.score) for c in cfaces]
        ff = CachedFrameFaces(cfaces, cfg)
        result = engine.step(ts, faces, ff)
        last_ts = ts
        votes, best, best_scores = [], [], []
        for t in engine.tracks.values():
            obs = t.evidence.observations
            if obs and obs[-1].ts == ts and obs[-1].vote is not None:
                v = obs[-1].vote
                if v.person_id is not None:
                    votes.append(names[v.person_id])
                if v.best_id is not None:
                    best.append(names[v.best_id])
                    best_scores.append(v.best)
        usable = sum(1 for i in range(len(cfaces)) if ff.quality(i).ok)
        observed.append(Observed(ts, len(cfaces), usable, votes, best, best_scores))
        for e in result.events:
            if e.type == "checkin":
                new = e.name not in rows   # mirrors UNIQUE(meeting, person)
                rows.add(e.name)
                checkins.append({"ts": e.ts, "name": e.name, "track_id": e.track_id,
                                 "score": e.score, "new_row": new})
    engine.step(last_ts + cfg.tracker.track_lost_s + 1, [], None)
    return ReplayResult(checkins, observed, sorted(names.values()))


# --------------------------------------------------------------------------- scoring

@dataclass
class PassOutcome:
    who: str
    type: str
    start: float
    end: float
    result: str                # correct | wrong_name | missed | visitor_ok | visitor_false
    checked_in_as: str | None
    time_to_checkin: float | None
    miss_reason: str | None    # detector | crop | recognizer | decision (misses only)
    false_names: list[str] = field(default_factory=list)  # wrong names given during this pass
    max_score: float | None = None  # visitors: the highest score any embedded frame reached


def _assign_checkins(passes: list[PassRecord], checkins: list[dict]) -> tuple[dict, list[dict]]:
    """Give each check-in to exactly one pass.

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
        mine = [c for c in cs if c["name"] == p.who]
        false_names = [c["name"] for c in cs if c["name"] != p.who]
        frames = [o for o in rr.observed if p.start <= o.ts <= p.end]
        if p.type == "visitor" or p.who not in roster:
            scores = [s for o in frames for s in o.best_scores]
            outcomes.append(PassOutcome(p.who, "visitor", p.start, p.end,
                                        "visitor_false" if false_names else "visitor_ok",
                                        false_names[0] if false_names else None, None, None,
                                        false_names, max(scores) if scores else None))
        elif mine:
            outcomes.append(PassOutcome(p.who, p.type, p.start, p.end, "correct", p.who,
                                        mine[0]["ts"] - p.start, None, false_names))
        elif false_names:
            outcomes.append(PassOutcome(p.who, p.type, p.start, p.end, "wrong_name",
                                        false_names[0], None, None, false_names))
        else:
            outcomes.append(PassOutcome(p.who, p.type, p.start, p.end, "missed", None, None,
                                        _attribute_miss(p.who, frames)))
    return outcomes, outside


def _attribute_miss(who: str, frames: list[Observed]) -> str:
    if not any(o.n_faces for o in frames):
        return "detector"
    if not any(o.n_usable for o in frames):
        return "crop"
    if not any(who in o.votes for o in frames):
        return "recognizer"
    return "decision"


def summarize(outcomes: list[PassOutcome], rr: ReplayResult, outside: list[dict] | None = None) -> dict:
    """Raw counts per pass type, plus the totals the design asks for."""
    outside = outside or []
    s: dict = {"roster_size": len(rr.roster), "by_type": {}}
    for t in ["standing", "sideways", "approaching"]:
        os_ = [o for o in outcomes if o.type == t]
        s["by_type"][t] = {"passes": len(os_),
                           "correct": sum(o.result == "correct" for o in os_),
                           "wrong_name": sum(o.result == "wrong_name" for o in os_),
                           "missed": sum(o.result == "missed" for o in os_)}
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
    s["time_to_checkin_median"] = round(statistics.median(times), 2) if times else None
    s["time_to_checkin_worst"] = round(max(times), 2) if times else None
    s["misses_by_cause"] = {c: sum(o.miss_reason == c for o in outcomes if o.result == "missed")
                            for c in ["detector", "crop", "recognizer", "decision"]}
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


def evaluate(caches: list[tuple[ClipCache, list[PassRecord]]], cfg: Config, gallery: Gallery) -> dict:
    """Replay several clips with one config and merge their counts."""
    all_outcomes, all_outside, merged = [], [], None
    for cache, passes in caches:
        rr = replay(cache, cfg, gallery)
        outs, outside = score(passes, rr)
        all_outcomes += outs
        all_outside += outside
        merged = rr if merged is None else ReplayResult(merged.checkins + rr.checkins,
                                                        merged.observed + rr.observed, rr.roster)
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
        lines.append(f"| Correct check-ins, {t} | {c['correct']} of {c['passes']} passes |")
    lines += [f"| Wrong names | {s['wrong_names']} |",
              f"| ...of which check-ins outside any logged pass (is the pass log complete?) | "
              f"{s['false_checkins_outside_passes']} |",
              f"| Visitor false check-ins | {s['visitor_false_checkins']} of {s['visitor_passes']} visitor passes |",
              f"| Highest score any visitor frame reached (keep T_ABS above it) | {s['visitor_max_score']} |",
              f"| Duplicate attendance rows | {s['duplicate_rows']} (repeat confirmations: {s['repeat_confirmations']}) |",
              f"| Time to check-in, median / worst | {s['time_to_checkin_median']} s / {s['time_to_checkin_worst']} s |",
              "| Misses by cause (detector / crop / recognizer / decision) | "
              + " / ".join(str(v) for v in s["misses_by_cause"].values()) + " |"]
    return "\n".join(lines)
