"""Build the synthetic test sets under data/synthetic/.

Run:  uv run python scripts/make_synthetic.py              # both sets
      uv run python scripts/make_synthetic.py --only sideways

standard (Nov 20): face patches cut from InsightFace's sample photo, one "clear
photo" per face for enrollment (data/synthetic/enroll/A.jpg ... F.jpg), the clip
data/synthetic/standard.mp4 and its pass log standard_passes.csv.

sideways (Nov 24): data/synthetic/sideways/: a 1920x1080 clip of crossing
passes in both directions, small distant faces, fake head turns and a neighbour
walking beside someone, with a pass log that has a direction column.
Fake turns are perspective warps of frontal photos, NOT real side views.

Roster: A-D. Visitors (never enrolled): E and F.
"""

import argparse

from crabcam.config import PROJECT_ROOT, load_config
from crabcam.models import load_models
from crabcam.synth import build_sideways_set, build_standard_set


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["standard", "sideways"])
    args = ap.parse_args()
    cfg = load_config()
    detector, _ = load_models(cfg)
    root = PROJECT_ROOT / "data" / "synthetic"
    if args.only in (None, "standard"):
        for k, v in build_standard_set(detector, root).items():
            print(f"standard {k}: {v}")
    if args.only in (None, "sideways"):
        for k, v in build_sideways_set(detector, root / "sideways").items():
            print(f"sideways {k}: {v}")


if __name__ == "__main__":
    main()
