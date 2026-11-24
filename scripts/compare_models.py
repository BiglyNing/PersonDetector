"""Compare YuNet + SFace with SCRFD + ArcFace on the same recorded clips.

Run:  uv run python scripts/compare_models.py --tune data/sessions/S1 --test data/sessions/S2
      uv run python scripts/compare_models.py --tune data/synthetic --enroll data/synthetic/enroll_roster

Each model pair is tuned on the tuning session to ZERO false check-ins (matched
false check-ins), then both are scored on the test session (or the tuning
session if no test session is given). Prints correct check-ins per pass type
and latency side by side, with roster size.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from crabcam.config import PROJECT_ROOT, load_config
from crabcam.evaluation import evaluate, load_session, tune_rule, with_rule
from crabcam.models import load_models

CACHE_DIR = PROJECT_ROOT / "data" / "eval_cache"
PAIRS = [("insightface", "SCRFD-10G + ArcFace R50"), ("opencv", "YuNet + SFace")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", type=Path, required=True)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--enroll", type=Path)
    ap.add_argument("--rule", default=None, help="confirmation rule (default: from config)")
    ap.add_argument("--tune-only", help="tune on clips whose name contains this (e.g. _C2.)")
    ap.add_argument("--test-only", help="test on clips whose name contains this (e.g. _C3.)")
    args = ap.parse_args()

    cfg = load_config()
    rule = args.rule or cfg.decision.rule
    rows = []
    for backend, label in PAIRS:
        detector, embedder = load_models(cfg, backend=backend)
        print(f"\n== {label} ==")
        gallery, tune = load_session(args.tune, detector, embedder, CACHE_DIR, cfg.detector.roi,
                                     args.enroll, only=args.tune_only)
        threshold, _ = tune_rule(tune, cfg, gallery, rule)
        if threshold is None:
            print(f"  no threshold reaches zero false check-ins on {args.tune.name}")
            rows.append((label, None, None, tune))
            continue
        if args.test or args.test_only:
            g2, test = load_session(args.test or args.tune, detector, embedder, CACHE_DIR,
                                    cfg.detector.roi, args.enroll, only=args.test_only)
        else:
            g2, test = gallery, tune
        s = evaluate(test, with_rule(cfg, rule, threshold), g2)
        rows.append((label, threshold, s, tune))

    tuned_on = args.tune.name + (f" [{args.tune_only}]" if args.tune_only else "")
    scored_on = (args.test or args.tune).name + (f" [{args.test_only}]" if args.test_only else "")
    print(f"\n### {rule}, each pair tuned to zero false check-ins on {tuned_on}, scored on {scored_on}\n")
    print("| Pair | Threshold | Roster | Standing | Sideways | Approaching | Wrong names "
          "| Visitor false | Median / worst time | Detector ms/frame | Recognizer ms/face |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for label, th, s, tune in rows:
        det = sorted(m for c, _ in tune for m in c.detect_ms)
        emb = sorted(m for c, _ in tune for m in c.embed_ms)
        det_ms = f"{det[len(det) // 2]:.1f}" if det else "-"
        emb_ms = f"{emb[len(emb) // 2]:.1f}" if emb else "-"
        if s is None:
            print(f"| {label} | none reaches 0 | | | | | | | | {det_ms} | {emb_ms} |")
            continue
        bt = s["by_type"]
        cell = lambda t: f"{bt[t]['correct']}/{bt[t]['passes']}"  # noqa: E731
        print(f"| {label} | {th} | {s['roster_size']} | {cell('standing')} | {cell('sideways')} | "
              f"{cell('approaching')} | {s['wrong_names']} | {s['visitor_false_checkins']}/{s['visitor_passes']} | "
              f"{s['time_to_checkin_median']} / {s['time_to_checkin_worst']} s | {det_ms} | {emb_ms} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
