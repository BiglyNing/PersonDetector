"""Why do passes fail? Run every pass through versions A (live), B (decide at the end)
and C (full-resolution rescan), plus the clearest-crop check. See src/crabcam/diagnosis.py.

Run it FIRST on real clips:

    uv run python scripts/diagnose_passes.py --session data/sessions/S1
    uv run python scripts/diagnose_passes.py --clip data/sessions/S1/walk.avi --enroll data/sessions/S1/enroll

Stand-in data used on Nov 24:
    uv run python scripts/diagnose_passes.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll
    uv run python scripts/diagnose_passes.py --session data/chokepoint/P1E_S1 --only _C2.

The pass log (<clip>_passes.csv) has columns who,type,start,end[,direction] with type one of
standing | approaching | crossing_glance | crossing_profile | visitor (sideways = older logs)
and direction left | right for crossing passes. Results print as Markdown and are saved
under data/eval_results/diagnosis_<clip>.{md,json}.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from crabcam.config import PROJECT_ROOT, load_config
from crabcam.diagnosis import diagnose_clip, format_table, frame_choice_tally, summary_counts, to_json
from crabcam.evaluation import load_enrollment, read_pass_log, session_clips
from crabcam.models import load_models

CACHE_DIR = PROJECT_ROOT / "data" / "eval_cache"
OUT_DIR = PROJECT_ROOT / "data" / "eval_results"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, help="one clip (its pass log: <clip>_passes.csv or --passes)")
    ap.add_argument("--passes", type=Path)
    ap.add_argument("--session", type=Path, help="a session folder: every clip with a pass log")
    ap.add_argument("--only", help="session: only clips whose name contains this (e.g. one camera)")
    ap.add_argument("--enroll", type=Path, help="enrollment photos (default: <session or clip folder>/enroll)")
    ap.add_argument("--backend", choices=["insightface", "opencv"])
    ap.add_argument("--label", default="", help="label printed above the tables, e.g. STAND-IN")
    args = ap.parse_args()
    if not args.clip and not args.session:
        ap.error("give --clip or --session")

    cfg = load_config()
    detector, embedder = load_models(cfg, backend=args.backend)
    if args.session:
        clips = [(c, log) for c, log in session_clips(args.session) if not args.only or args.only in c.name]
        enroll = args.enroll or args.session / "enroll"
    else:
        log = args.passes or args.clip.with_name(args.clip.stem + "_passes.csv")
        clips = [(args.clip, log)]
        enroll = args.enroll or args.clip.parent / "enroll"
    gallery = load_enrollment(enroll, detector, embedder)
    print(f"Roster: {gallery.num_people} people ({', '.join(sorted(gallery.names.values()))}), "
          f"{gallery.num_templates} photos")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for clip, log in clips:
        passes = read_pass_log(log)
        print(f"\n## {clip.name}: {len(passes)} passes {args.label}")
        rows = diagnose_clip(clip, passes, gallery, detector, embedder, cfg, CACHE_DIR)
        table = format_table(rows)
        counts = summary_counts(rows)
        lines = ["| Pass type | n | A live | B end | C rescan | clearest crop recognizable "
                 "| ...but the quality gate rejects it | wrong names / visitor names |",
                 "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for key, c in counts.items():
            lines.append(f"| {key} | {c['n']} | {c['A']} | {c['B']} | {c['C']} | {c['crop_ok']} "
                         f"| {c['crop_gate_blocked']} | {c['wrong']} |")
        tally = frame_choice_tally(rows)
        lines.append("")
        lines.append("Frame choice (which gave the right person the highest score, enrolled passes): "
                     + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())))
        text = "\n".join(lines) + "\n\n" + table
        print(text)
        (OUT_DIR / f"diagnosis_{clip.stem}.md").write_text(text + "\n", encoding="utf-8")
        (OUT_DIR / f"diagnosis_{clip.stem}.json").write_text(to_json(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
