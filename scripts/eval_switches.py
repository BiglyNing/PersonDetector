"""Measure tonight's switches pass by pass: baseline, each switch alone, then all together.

    uv run python scripts/eval_switches.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll
    uv run python scripts/eval_switches.py --session data/chokepoint/P1E_S1 --only _C2.
    uv run python scripts/eval_switches.py --session data/sessions/S1           # real footage (tomorrow)

Every configuration replays the SAME frames with live timing simulated on this
machine (the live loop drops frames it can't keep up with; detector times come
from caching). Second-look jobs are timed with a one-worker queue fed with the
CPU time each job took here (uncontended); scripts/realtime_check.py measures the
real threads. Reports raw counts per pass type and direction, wrong names,
visitor names, time to a name, queue peak/drain and dropped passes, then a
per-pass difference list against baseline and whether each switch meets the
inclusion rule (Section 4 of the night-2 prompt):

  * zero wrong names and zero visitor names;
  * no previously correct pass broken;
  * standing median no slower than baseline + 0.5 s;
  * late names: median under 10 s and worst under 30 s after the person left;
  * the queue drains (idle again within 30 s of becoming busy) and no pass is dropped.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

from crabcam.config import PROJECT_ROOT, SWITCHES, UPGRADED_SWITCHES, load_config
from crabcam.evaluation import (cache_clip, evaluate, load_enrollment, read_pass_log,
                                session_clips)
from crabcam.models import load_models

CACHE_DIR = PROJECT_ROOT / "data" / "eval_cache"
# "The queue drains between arrivals": here, the worker must be idle again within this many
# seconds of becoming busy (the same bound as the worst-case time to a late name).
MAX_DRAIN_S = 30.0
OUT_DIR = PROJECT_ROOT / "data" / "eval_results"

# Configurations: name -> switches turned on. zoom_crops only acts inside the rescan.
CONFIGS = {
    "baseline": [],
    "frame_shaped_input": ["frame_shaped_input"],
    "usable_frame_score": ["usable_frame_score"],
    "mirror_live": ["mirror_live"],
    "weak_track_dets": ["weak_track_dets"],
    "decide_at_end": ["decide_at_end"],
    "rescan": ["rescan"],
    "rescan+zoom_crops": ["rescan", "zoom_crops"],
    "all": [s for s in SWITCHES if s != "angled_enrollment"],
    # The profile as shipped (config.UPGRADED_SWITCHES), measured as one configuration.
    "upgraded": sorted(s for s in UPGRADED_SWITCHES if s != "angled_enrollment"),
}


def config_with(base, on: list[str]):
    c = copy.deepcopy(base)
    c.profile = "baseline"
    for s in SWITCHES:
        setattr(c.sideways, s, True if s in on else None)
    return c


def cell(bt: dict, key: str) -> str:
    c = bt.get(key)
    if not c or not c["passes"]:
        return "-"
    late = f" ({c['late']} late)" if c.get("late") else ""
    return f"{c['correct']} of {c['passes']}{late}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, action="append", default=[])
    ap.add_argument("--session", type=Path, action="append", default=[])
    ap.add_argument("--only", help="session clips whose name contains this")
    ap.add_argument("--enroll", type=Path)
    ap.add_argument("--configs", help="comma list (default: all)")
    ap.add_argument("--name", default=None, help="name for the saved results")
    ap.add_argument("--no-live-timing", action="store_true", help="process every frame (no drops)")
    args = ap.parse_args()

    base = load_config()
    detector, embedder = load_models(base)
    sets = []   # (gallery, [(clip, passes)])
    for sess in args.session:
        clips = [(c, read_pass_log(log)) for c, log in session_clips(sess) if not args.only or args.only in c.name]
        sets.append((load_enrollment(args.enroll or sess / "enroll", detector, embedder), clips))
    for clip in args.clip:
        log = clip.with_name(clip.stem + "_passes.csv")
        sets.append((load_enrollment(args.enroll or clip.parent / "enroll", detector, embedder),
                     [(clip, read_pass_log(log))]))
    if not sets:
        ap.error("give --clip or --session")
    weak = base.sideways.track_det_thresh
    caches = {}
    for _, clips in sets:
        for clip, _ in clips:
            for mode in ("square", "frame"):
                print(f"caching {clip.name} ({mode} input)", flush=True)
                caches[(clip, mode)] = cache_clip(clip, detector, embedder, CACHE_DIR, roi=base.detector.roi,
                                                  input_mode=mode, det_thresh=weak, mirror=True)
    names = args.configs.split(",") if args.configs else list(CONFIGS)
    results = {}
    for name in names:
        cfg = config_with(base, CONFIGS[name])
        mode = "frame" if cfg.on("frame_shaped_input") else "square"
        t0 = time.perf_counter()
        merged_outcomes, summaries = [], []
        for gallery, clips in sets:
            cs = [(caches[(c, mode)], p) for c, p in clips]
            s = evaluate(cs, cfg, gallery, live_timing=not args.no_live_timing,
                         videos=[c for c, _ in clips], detector=detector, embedder=embedder)
            summaries.append(s)
            merged_outcomes += s["outcomes"]
        results[name] = {"summaries": summaries, "outcomes": merged_outcomes,
                         "eval_s": round(time.perf_counter() - t0, 1)}
        print(f"  {name}: {sum(s['correct'] for s in summaries)} correct, "
              f"{sum(s['false_checkins'] for s in summaries)} false, {results[name]['eval_s']} s", flush=True)

    # ------------------------------------------------------------------ report
    keys = []
    for s in results["baseline"]["summaries"]:
        for k, c in s["by_type"].items():
            if c["passes"] and k not in keys:
                keys.append(k)
    out = [f"### {args.name or 'switches'}: raw counts per pass type (live timing simulated; roster sizes "
           f"{', '.join(str(s['roster_size']) for s in results['baseline']['summaries'])})", "",
           "| Config | " + " | ".join(keys) + " | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) "
           "| Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |",
           "| --- | " + " | ".join("---" for _ in keys) + " | --- | --- | --- | --- | --- | --- | --- | --- |"]
    agg = {}
    for name, r in results.items():
        ss = r["summaries"]
        bt = {}
        for s in ss:
            for k, c in s["by_type"].items():
                e = bt.setdefault(k, {"passes": 0, "correct": 0, "late": 0})
                for f in ("passes", "correct", "late"):
                    e[f] += c.get(f, 0)
        outs = r["outcomes"]
        times = sorted(o.time_to_checkin for o in outs if o.time_to_checkin is not None)
        late = sorted(o.delay_after_end for o in outs if o.late and o.delay_after_end is not None)
        a = {"wrong": sum(s["wrong_names"] for s in ss), "visitor": sum(s["visitor_false_checkins"] for s in ss),
             "visitor_passes": sum(s["visitor_passes"] for s in ss),
             "t_med": round(statistics.median(times), 2) if times else None, "t_worst": round(times[-1], 2) if times else None,
             "late_n": len(late), "late_med": round(statistics.median(late), 2) if late else None,
             "late_all": [round(x, 2) for x in late],
             "late_worst": round(late[-1], 2) if late else None,
             "fps": [s["sim_fps"] for s in ss], "queue_peak": max(s["queue_peak"] for s in ss),
             "drain": max((s["drain_s_max"] or 0) for s in ss),
             "dropped": sum(len(s["dropped_passes"]) for s in ss),
             "standing": sorted(o.time_to_checkin for o in outs if o.type == "standing" and o.time_to_checkin is not None)}
        agg[name] = a
        out.append(f"| {name} | " + " | ".join(cell(bt, k) for k in keys) +
                   f" | {a['wrong']} | {a['visitor']} of {a['visitor_passes']} | 0 | {a['t_med']} / {a['t_worst']} "
                   f"| {a['late_n']}, {a['late_med']} / {a['late_worst']} | {', '.join(str(f) for f in a['fps'])} "
                   f"| {a['queue_peak']} / {a['drain']} | {a['dropped']} |")

    # Per-pass differences against baseline.
    base_out = results["baseline"]["outcomes"]
    out += ["", "#### Per-pass differences against baseline", ""]
    verdicts = {}
    for name, r in results.items():
        if name == "baseline":
            continue
        recovered, broken, visitors = [], [], []
        for b, o in zip(base_out, r["outcomes"]):
            label = f"{b.who} {b.key} {b.start:.1f}-{b.end:.1f}s"
            if b.result != "correct" and o.result == "correct" and b.type != "visitor":
                recovered.append(label + (" (late)" if o.late else ""))
            if b.result == "correct" and o.result != "correct":
                broken.append(f"{label} -> {o.result}")
            if o.result == "visitor_false":
                visitors.append(f"{label} named {o.checked_in_as}")
        a, a0 = agg[name], agg["baseline"]
        reasons = []
        if a["wrong"]:
            reasons.append(f"{a['wrong']} wrong names")
        if visitors:
            reasons.append("visitor named")
        if broken:
            reasons.append(f"{len(broken)} correct passes broken")
        if a["standing"] and a0["standing"]:
            med, med0 = statistics.median(a["standing"]), statistics.median(a0["standing"])
            if med > med0 + 0.5:
                reasons.append(f"standing median {med:.2f} s > baseline {med0:.2f} + 0.5")
        if a["late_med"] is not None and (a["late_med"] >= 10 or a["late_worst"] >= 30):
            reasons.append(f"late names too slow ({a['late_med']} / {a['late_worst']} s)")
        if a["dropped"]:
            reasons.append(f"{a['dropped']} dropped passes")
        if a["drain"] and a["drain"] > MAX_DRAIN_S:
            reasons.append(f"queue busy for {a['drain']} s at a stretch (> {MAX_DRAIN_S} s)")
        gain = len(recovered)
        verdicts[name] = {"recovered": recovered, "broken": broken, "visitor_names": visitors,
                          "meets_rule": not reasons, "reasons": reasons, "gain": gain}
        out.append(f"- **{name}**: recovered {gain} ({'; '.join(recovered) or 'none'}); "
                   f"broken {len(broken)} ({'; '.join(broken) or 'none'}); visitor names: {'; '.join(visitors) or 'none'}. "
                   f"Meets the inclusion rule on this data: **{'yes' if not reasons else 'no'}**"
                   + (f" ({'; '.join(reasons)})" if reasons else ""))
    text = "\n".join(out)
    print("\n" + text)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.name or "switches"
    (OUT_DIR / f"switches_{tag}.md").write_text(text + "\n", encoding="utf-8")
    (OUT_DIR / f"switches_{tag}.json").write_text(json.dumps(
        {"agg": agg, "verdicts": verdicts,
         "summaries": {k: [{kk: vv for kk, vv in s.items() if kk != "outcomes"} for s in r["summaries"]]
                       for k, r in results.items()}}, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
