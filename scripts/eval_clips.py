"""Replay recorded sessions and count attendance outcomes per pass.

Session folder layout (written by scripts/record_session.py, or by hand):

    data/sessions/S1/
        enroll/<Name>.jpg        one clear photo per enrolled person (file name = name)
        <clip>.mp4               one or more raw recordings
        <clip>_passes.csv        pass log for each clip: who,type,start,end (seconds)
                                 (a single passes.csv is also accepted for a single clip)

Examples
    # Tune R1/R2/R3 on S1 to zero false check-ins, then test the frozen settings on S2 once:
    uv run python scripts/eval_clips.py --tune data/sessions/S1 --test data/sessions/S2

    # Synthetic smoke run (plumbing only, not accuracy):
    uv run python scripts/eval_clips.py --tune data/synthetic

    # Doorway crop and the OpenCV backend:
    uv run python scripts/eval_clips.py --tune data/sessions/S1 --roi 0.25 0 0.75 1 --backend opencv

Detections and embeddings are cached per clip and detector configuration under
data/eval_cache/, so re-running with another rule or threshold takes seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from crabcam.config import PROJECT_ROOT, load_config
from crabcam.evaluation import evaluate, format_summary, load_session, tune_rule, with_rule
from crabcam.models import load_models

CACHE_DIR = PROJECT_ROOT / "data" / "eval_cache"


def print_misses(summary: dict) -> None:
    for o in summary["outcomes"]:
        if o.result in ("missed", "wrong_name", "visitor_false"):
            extra = f"-> {o.checked_in_as}" if o.checked_in_as else f"cause: {o.miss_reason}"
            print(f"    {o.result:13s} {o.who:12s} {o.type:11s} {o.start:7.2f}-{o.end:7.2f}s  {extra}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", type=Path, required=True, help="tuning session folder (S1)")
    ap.add_argument("--test", type=Path, help="held-out session folder (S2), run once with frozen settings")
    ap.add_argument("--enroll", type=Path, help="enrollment photo folder (default: <session>/enroll)")
    ap.add_argument("--rules", default="R1,R2,R3")
    ap.add_argument("--backend", choices=["insightface", "opencv"], help="default: from config")
    ap.add_argument("--roi", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="doorway crop as fractions of the frame")
    ap.add_argument("--only", help="use only clips whose file name contains this (e.g. one camera)")
    ap.add_argument("--json", type=Path, help="also write results as JSON here")
    ap.add_argument("--no-tune", action="store_true", help="use config thresholds as they are")
    args = ap.parse_args()

    cfg = load_config()
    if args.roi:
        cfg.detector.roi = list(args.roi)
    detector, embedder = load_models(cfg, backend=args.backend)

    print(f"Tuning session: {args.tune}")
    gallery, tune_caches = load_session(args.tune, detector, embedder, CACHE_DIR,
                                        cfg.detector.roi, args.enroll, only=args.only)
    test = None
    if args.test:
        print(f"Test session: {args.test}")
        test = load_session(args.test, detector, embedder, CACHE_DIR, cfg.detector.roi, args.enroll,
                            only=args.only)

    out = {"detector": detector.name, "recognizer": embedder.name, "roi": cfg.detector.roi,
           "roster_size": gallery.num_people, "rules": {}}
    for rule in args.rules.split(","):
        rule = rule.strip()
        if args.no_tune:
            threshold, s1 = None, evaluate(tune_caches, with_rule(cfg, rule), gallery)
        else:
            threshold, s1 = tune_rule(tune_caches, cfg, gallery, rule)
        print()
        if not args.no_tune and threshold is None:
            print(f"## {rule}: no threshold in 0.20-0.80 reaches zero false check-ins on the tuning set")
            out["rules"][rule] = {"threshold": None}
            continue
        label = "r1_t_abs" if rule == "R1" else "t_abs"
        print(f"## {rule}  ({label} = {threshold if threshold is not None else 'from config'})")
        print(format_summary(f"{rule} on {args.tune.name} (tuning set)", s1))
        print_misses(s1)
        vmax = s1.get("visitor_max_score")
        if threshold is not None and vmax is not None and threshold <= vmax:
            print(f"  WARNING: the tuned threshold {threshold} is not above the highest visitor score "
                  f"{vmax}; zero false check-ins rests on the confirmation rule alone. "
                  f"Consider freezing at about {vmax + 0.05:.2f} (docs/DECISIONS.md D19).")
        entry = {"threshold": threshold, "tune": {k: v for k, v in s1.items() if k != "outcomes"}}
        if test:
            gallery2, caches2 = test
            s2 = evaluate(caches2, with_rule(cfg, rule, threshold), gallery2)
            print()
            print(format_summary(f"{rule} on {args.test.name} (held out, frozen)", s2))
            print_misses(s2)
            entry["test"] = {k: v for k, v in s2.items() if k != "outcomes"}
        out["rules"][rule] = entry

    timing = [c for c, _ in tune_caches]
    det_ms = [m for c in timing for m in c.detect_ms]
    emb_ms = [m for c in timing for m in c.embed_ms]
    if det_ms:
        out["detect_ms_median"] = sorted(det_ms)[len(det_ms) // 2]
    if emb_ms:
        out["embed_ms_median"] = sorted(emb_ms)[len(emb_ms) // 2]
    print(f"\nLatency while caching: detector {out.get('detect_ms_median', 0):.1f} ms/frame, "
          f"recognizer {out.get('embed_ms_median', 0):.1f} ms/face (median)")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
