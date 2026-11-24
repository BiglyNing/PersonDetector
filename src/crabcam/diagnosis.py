"""Why do sideways passes fail? Replay each pass through three versions of the pipeline.

    A  Live: today's pipeline (profile: baseline), dropping the frames it can't keep
       up with on this machine (simulated from the detector times measured while caching).
    B  Decide at the end: every frame at the live detector size, every gated crop
       kept, one more decision when the track ends (same vote + confirmation rule).
    C  Rescan: the pass's full-resolution frames searched again at the highest useful
       detail (Step 0: native size), every frame, with zoom crops, then decide.

Plus one check per pass: the clearest correctly aligned crop from the pass (any face
the live detector or the rescan found, whether or not it passed the quality gate),
embedded like an enrollment photo and scored against the gallery. It also says
whether that crop would pass the quality gate, because a recognizable face the
gate rejects is a different problem from an unrecognizable one.

How to read a pass (the prompt's rules, plus the gate case):
    B succeeds where A fails  -> waiting for more evidence may be enough
    only C succeeds           -> detail or detection is the problem: background rescan
    clearest crop still fails -> a recognition limit: angled enrollment, not a longer buffer
    clearest crop recognizable but rejected by the gate -> the quality gate is the blocker

Frame choice per pass: the single most usable frame vs five frames spread in time
vs the five most usable frames, compared by the right person's score.

Two passes at the same time (people walking together) share frames. The rescan's
tracks are then assigned to passes by elimination: a track confidently matching
one of the people present goes to that person's pass, and the remaining tracks go
to the remaining pass. Versions A and B are scored by name and time only.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .capture import VideoFileReader
from .config import SWITCHES, Config
from .decide import decide_from_scores
from .evaluation import PassRecord, cache_clip, replay, score
from .gallery import Gallery, GalleryStore
from .models import Detector, Embedder, Face, align_face, embed_with_mirror, l2_normalize
from .quality import alignment_error, assess
from .secondlook import BufferedFrame, RescanJob, rescan_job

ALIGNED_MAX_ERR = 8.0   # px in the 112 crop: above this the crop is not "correctly aligned"


@dataclass
class VersionResult:
    outcome: str                  # correct | wrong_name | missed | visitor_ok | visitor_false
    named: str | None
    best: float | None            # highest top-1 score seen in the pass
    top: str | None               # who that top-1 was
    margin: float | None          # its lead over the runner-up
    miss_reason: str | None = None
    time_s: float | None = None   # pass start to name (late: when the decision was done)


@dataclass
class PassDiagnosis:
    who: str
    type: str
    direction: str
    start: float
    end: float
    A: VersionResult
    B: VersionResult
    C: VersionResult
    crop_source: str | None = None        # "live" | "rescan" | None (no aligned crop)
    crop_top: str | None = None
    crop_score: float | None = None       # top-1 score of the clearest crop
    crop_genuine: float | None = None     # the right person's score (enrolled passes)
    crop_margin: float | None = None
    crop_ok: bool | None = None           # it alone would vote for the right person
    crop_gated: bool | None = None        # it would pass the live quality gate
    crop_quality: dict = field(default_factory=dict)
    frame_choice: dict = field(default_factory=dict)   # best single / spread-5 / best-5
    verdict: str = ""


@dataclass
class _Crop:
    ts: float
    quality: float          # usable-frame score
    sharpness: float
    crop: np.ndarray
    source: str             # live | rescan
    align_err: float
    gated: bool
    reasons: list
    track: object = None


def _r(x, d=3):
    return None if x is None else round(float(x), d)


def _version(o, frames) -> VersionResult:
    """Summarize one version's outcome for one pass from its per-frame observations."""
    best, top, margin = None, None, None
    for f in frames:
        for n, s, lead in zip(f.best_names, f.best_scores, f.leads or [None] * len(f.best_names)):
            if best is None or s > best:
                best, top, margin = s, n, lead
    return VersionResult(o.result, o.checked_in_as, _r(best), top, _r(margin), o.miss_reason,
                         _r(o.time_to_checkin))


def _pooled(embs: list[np.ndarray]) -> np.ndarray:
    return l2_normalize(np.sum(embs, axis=0))


def _frame_choice(cands: list, embedder: Embedder, gallery: Gallery, pid: int | None) -> dict:
    """Best single usable frame vs 5 spread in time vs 5 most usable: which scores the right person higher?"""
    cands = sorted([c for c in cands if c.gated], key=lambda c: c.ts)
    if not cands:
        return {}
    k = min(5, len(cands))
    best1 = [max(cands, key=lambda c: c.quality)]
    spread = [cands[int(round(i))] for i in np.linspace(0, len(cands) - 1, k)]
    best5 = sorted(cands, key=lambda c: -c.quality)[:k]
    out = {"frames": len(cands)}
    for name, group in (("best_single", best1), ("spread_5", spread), ("best_5", best5)):
        vec = _pooled([embed_with_mirror(embedder, c.crop) for c in group])
        scores = gallery.person_scores(vec)
        v = decide_from_scores(scores, 0.0, 0.0)
        out[name] = {"genuine": _r(scores.get(pid)) if pid is not None else None,
                     "top": gallery.names.get(v.best_id), "top_score": _r(v.best)}
    names = ("best_single", "spread_5", "best_5")
    if pid is not None:
        out["winner"] = max(names, key=lambda n: out[n]["genuine"] if out[n]["genuine"] is not None else -1)
    else:   # visitors: the lower the top score, the safer
        out["winner"] = min(names, key=lambda n: out[n]["top_score"] or 0)
    return out


def _verdict(d: PassDiagnosis) -> str:
    if d.type == "visitor":
        named = [k for k in "ABC" if getattr(d, k).outcome == "visitor_false"]
        return ("VISITOR NAMED by " + ",".join(named)) if named else "visitor stayed unknown"
    if any(getattr(d, k).outcome == "wrong_name" for k in "ABC"):
        return "WRONG NAME in " + ",".join(k for k in "ABC" if getattr(d, k).outcome == "wrong_name")
    ok = {k: getattr(d, k).outcome == "correct" for k in "ABC"}
    if ok["A"]:
        return "live already works"
    if ok["B"]:
        return "B recovers: waiting for more evidence is enough"
    if ok["C"]:
        return "only C recovers: detail/detection is the problem (rescan)"
    if d.crop_source is None:
        return "no correctly aligned face anywhere: detection/alignment limit"
    if d.crop_ok and not d.crop_gated:
        return "quality gate blocks a recognizable face (" + ",".join(d.crop_quality.get("reasons", [])) + ")"
    if d.crop_ok:
        return "all miss, but the clearest crop is recognizable: decision/evidence problem"
    return "recognition limit: the clearest crop fails (angled enrollment, not a longer buffer)"


def _windows(passes: list[PassRecord], pad: float, tail: float) -> list[tuple[float, float, list[int]]]:
    """Merge overlapping pass windows so each stretch of video is rescanned once."""
    spans = sorted(((p.start - pad, p.end + tail + pad, i) for i, p in enumerate(passes)))
    merged: list[list] = []
    for s, e, i in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
            merged[-1][2].append(i)
        else:
            merged.append([s, e, [i]])
    return [(s, e, idx) for s, e, idx in merged]


def _overlapping(passes: list[PassRecord], i: int) -> list[int]:
    """Passes that share time with pass i (including i)."""
    p = passes[i]
    return [j for j, q in enumerate(passes) if q.start < p.end and p.start < q.end]


def _assign_tracks(passes, tracks: list[dict], names: dict, t_abs: float) -> dict[int, list[dict]]:
    """Give each rescan track to one pass (see the module docstring: elimination)."""
    out: dict[int, list[dict]] = {i: [] for i in range(len(passes))}
    for t in tracks:
        group = [i for i, p in enumerate(passes) if p.start - 0.3 <= t["last"] and t["first"] <= p.end + 0.3]
        if not group:
            continue
        if len(group) == 1:
            out[group[0]].append(t)
            continue
        top = names.get(t["best_id"]) if t["best"] is not None and t["best"] >= t_abs else None
        claimed = [i for i in group if passes[i].who == top]
        if claimed:
            out[claimed[0]].append(t)
            continue
        t["_group"] = group
        out.setdefault(-1, []).append(t)
    for t in out.pop(-1, []):
        free = [i for i in t["_group"] if not out[i]]
        if len(free) == 1:
            out[free[0]].append(t)
    return out


def _c_result(p: PassRecord, tracks: list[dict], names: dict, pid: int | None, done_of) -> VersionResult:
    """Version C's outcome for one pass, from the rescan tracks assigned to it."""
    confirmed = [t for t in tracks if t["person_id"] is not None]
    best_t = max((t for t in tracks if t["best"] is not None), key=lambda t: t["best"], default=None)
    best = (_r(best_t["best"]), names.get(best_t["best_id"]), _r(best_t["lead"])) if best_t else (None, None, None)
    visitor = p.type == "visitor" or pid is None
    mine = [t for t in confirmed if t["person_id"] == pid]
    wrong = [t for t in confirmed if t["person_id"] != pid]
    if visitor:
        named = names.get(confirmed[0]["person_id"]) if confirmed else None
        return VersionResult("visitor_false" if confirmed else "visitor_ok", named, *best)
    if mine:
        return VersionResult("correct", p.who, *best, None, _r(done_of(mine[0]) - p.start))
    if wrong:
        return VersionResult("wrong_name", names.get(wrong[0]["person_id"]), *best)
    if not tracks:
        reason = "detector"
    elif not any(t["candidates"] for t in tracks):
        reason = "crop"
    elif not any(pid in t.get("voted", []) for t in tracks):
        reason = "recognizer"
    else:
        reason = "decision"
    return VersionResult("missed", None, *best, reason)


def diagnose_clip(clip: Path, passes: list[PassRecord], gallery: Gallery, detector: Detector,
                  embedder: Embedder, cfg: Config, cache_dir: Path, progress: bool = True) -> list[PassDiagnosis]:
    base = copy.deepcopy(cfg)
    base.profile = "baseline"
    for s in SWITCHES:
        setattr(base.sideways, s, None)
    weak = cfg.sideways.track_det_thresh
    if progress:
        print(f"  caching {clip.name} at the live detector size (square, weak boxes, mirror)", flush=True)
    cache = cache_clip(clip, detector, embedder, cache_dir, roi=cfg.detector.roi, input_mode="square",
                       det_thresh=weak, mirror=True, progress=progress)

    # A: live, with frame drops.  B: every frame + decide at the end.
    out_a, _ = score(passes, rr_a := replay(cache, base, gallery, live_timing=True))
    cfg_b = copy.deepcopy(base)
    cfg_b.sideways.decide_at_end = True
    out_b, _ = score(passes, rr_b := replay(cache, cfg_b, gallery, live_timing=False))

    # C: rescan each (merged) pass window at full resolution, every frame, zoom crops.
    cfg_c = copy.deepcopy(base)
    cfg_c.sideways.rescan = True
    cfg_c.sideways.zoom_crops = True
    cfg_c.sideways.usable_frame_score = True   # rank rescan crops like the live crops below
    cfg_c.rescan.find_stride = 1
    cfg_c.rescan.det_long_side = 0
    rc = cfg_c.rescan
    store = GalleryStore(gallery)
    windows = _windows(passes, rc.pad_s, rc.tail_s)
    frames_by_window: dict[int, list[BufferedFrame]] = {k: [] for k in range(len(windows))}
    live_faces = {ts: f for ts, f in cache.frames}
    live_cands: dict[int, list[_Crop]] = {i: [] for i in range(len(passes))}
    qcfg = base.quality
    for fr in VideoFileReader(clip):
        ks = [k for k, (s, e, _) in enumerate(windows) if s <= fr.ts <= e]
        if not ks:
            continue
        ok, buf = cv2.imencode(".jpg", fr.image, [cv2.IMWRITE_JPEG_QUALITY, rc.jpeg_quality])
        bf = BufferedFrame(fr.ts, fr.index, buf.tobytes(), fr.image.shape[:2])
        for k in ks:
            frames_by_window[k].append(bf)
        # Every face the live-size detector found, gated or not (for the clearest-crop check).
        for f in live_faces.get(fr.ts, []):
            if f.score < qcfg.min_det_score:
                continue
            crop = align_face(fr.image, f.kps)
            q = assess(Face(f.bbox, f.kps, f.score), crop, qcfg, usable=True,
                       align_err_ref=cfg.sideways.align_err_ref)
            for i, p in enumerate(passes):
                if p.start <= fr.ts <= p.end:
                    live_cands[i].append(_Crop(fr.ts, q.score, q.sharpness, crop, "live",
                                               alignment_error(f.kps), q.ok, list(q.reasons)))
    tracks, seen_by_track = [], {}
    for k, (s, e, idx) in enumerate(windows):
        job = RescanJob(s, e, frames_by_window[k], [], set(), {}, ["diagnosis"], queued_at=e)
        if progress:
            print(f"  C: rescanning {s:6.2f}-{e:6.2f} s ({len(job.frames)} frames)", flush=True)
        out = rescan_job(job, detector, embedder, store, cfg_c, search="full", keep_candidates=True)
        for d in out.detail:
            d["window"], d["done"] = k, e + out.process_s
            tracks.append(d)
        for tid, seen in out.track_candidates:
            seen_by_track[(k, tid)] = seen
        frames_by_window[k] = []          # free the window's frames
    t_abs = cfg.decision.t_abs
    assigned = _assign_tracks(passes, tracks, gallery.names, t_abs)

    pid_of = {n: p for p, n in gallery.names.items()}
    results = []
    for i, p in enumerate(passes):
        pid = pid_of.get(p.who)
        fa = [o for o in rr_a.observed if p.start <= o.ts <= p.end]
        fb = [o for o in rr_b.observed if p.start <= o.ts <= p.end]
        d = PassDiagnosis(p.who, p.type, p.direction, p.start, p.end, _version(out_a[i], fa),
                          _version(out_b[i], fb),
                          _c_result(p, assigned[i], gallery.names, pid, lambda t: t["done"]))
        # Clearest correctly aligned crop, wherever it came from. With overlapping passes the
        # live faces can't be told apart, so only the rescan tracks assigned to this pass count.
        pool: list[_Crop] = [] if len(_overlapping(passes, i)) > 1 else list(live_cands[i])
        for t in assigned[i]:
            for c in seen_by_track.get((t["window"], t["track"]), []):
                if p.start - 0.3 <= c.ts <= p.end + 0.3:
                    pool.append(_Crop(c.ts, c.quality, c.sharpness, c.crop, "rescan", c.align_err,
                                      c.gated, list(c.reasons), t["track"]))
        aligned = [c for c in pool if c.align_err <= ALIGNED_MAX_ERR]
        if aligned:
            best = max(aligned, key=lambda c: c.quality)
            scores = gallery.person_scores(embed_with_mirror(embedder, best.crop))
            v = decide_from_scores(scores, cfg.decision.t_abs, cfg.decision.lead)
            d.crop_source, d.crop_top = best.source, gallery.names.get(v.best_id)
            d.crop_score, d.crop_margin = _r(v.best), _r(v.lead)
            d.crop_genuine = _r(scores.get(pid)) if pid is not None else None
            d.crop_ok = (v.person_id == pid) if pid is not None else (v.person_id is None)
            d.crop_gated = best.gated
            d.crop_quality = {"usable": _r(best.quality), "sharpness": _r(best.sharpness, 1),
                              "align_err": _r(best.align_err, 2), "reasons": best.reasons}
        # Frame choice, on this pass's rescan track with the most gated crops (else live crops).
        by_track: dict = {}
        for c in pool:
            if c.source == "rescan":
                by_track.setdefault(c.track, []).append(c)
        group = max(by_track.values(), key=lambda g: sum(c.gated for c in g)) if by_track else live_cands[i]
        d.frame_choice = _frame_choice(group, embedder, gallery, pid)
        d.verdict = _verdict(d)
        results.append(d)
    return results


def format_table(rows: list[PassDiagnosis]) -> str:
    """Markdown: one line per pass, A/B/C outcomes, scores and the reading."""
    mark = {"correct": "named", "missed": "miss", "wrong_name": "WRONG", "visitor_ok": "unknown",
            "visitor_false": "NAMED"}
    lines = ["| Pass | Who | Type | Dir | A live | B end | C rescan | Best score (top, margin) A / B / C "
             "| Clearest aligned crop: source, top, score, margin, passes gate? | Frame choice winner | Reading |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]

    def v(x: VersionResult):
        return mark.get(x.outcome, x.outcome) + (f" ({x.miss_reason})" if x.miss_reason else "")

    def sc(x: VersionResult):
        if x.best is None:
            return "-"
        return f"{x.best:.2f} ({x.top}, {x.margin if x.margin is not None else '-'})"

    for k, d in enumerate(rows):
        if d.crop_source is None:
            crop = "-"
        else:
            gate = "yes" if d.crop_gated else "no: " + "/".join(d.crop_quality.get("reasons", []))
            crop = (f"{d.crop_source}, {d.crop_top}, {d.crop_score:.2f}, "
                    f"{d.crop_margin if d.crop_margin is not None else '-'}, {gate}")
        lines.append(f"| {k + 1} | {d.who} | {d.type} | {d.direction or '-'} | {v(d.A)} | {v(d.B)} | {v(d.C)} | "
                     f"{sc(d.A)} / {sc(d.B)} / {sc(d.C)} | {crop} | {d.frame_choice.get('winner', '-')} | {d.verdict} |")
    return "\n".join(lines)


def summary_counts(rows: list[PassDiagnosis]) -> dict:
    """Counts per pass key for each version (x of n), plus visitor names."""
    out: dict = {}
    for d in rows:
        key = "visitor" if d.type == "visitor" else (f"{d.type}/{d.direction}" if d.direction else d.type)
        e = out.setdefault(key, {"n": 0, "A": 0, "B": 0, "C": 0, "crop_ok": 0, "crop_gate_blocked": 0,
                                 "wrong": 0})
        e["n"] += 1
        for k in "ABC":
            r = getattr(d, k).outcome
            e[k] += r in ("correct", "visitor_ok")
            e["wrong"] += r in ("wrong_name", "visitor_false")
        e["crop_ok"] += bool(d.crop_ok)
        e["crop_gate_blocked"] += bool(d.crop_ok and d.crop_gated is False)
    return out


def frame_choice_tally(rows: list[PassDiagnosis]) -> dict:
    """How often each frame-choice strategy gave the right person the highest score."""
    tally: dict = {}
    for d in rows:
        w = d.frame_choice.get("winner")
        if w and d.type != "visitor":
            tally[w] = tally.get(w, 0) + 1
    return tally


def to_json(rows: list[PassDiagnosis]) -> str:
    return json.dumps([asdict(r) for r in rows], indent=2, default=str)
