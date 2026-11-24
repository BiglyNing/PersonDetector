"""Build the synthetic test set under data/synthetic/.

Run:  uv run python scripts/make_synthetic.py

Writes face patches cut from InsightFace's sample photo, one "clear photo" per
face for enrollment (data/synthetic/enroll/A.jpg ... F.jpg), the clip
data/synthetic/standard.mp4 and its pass log standard_passes.csv.
Roster: A-D. Visitors (never enrolled): E and F.
"""

from crabcam.config import PROJECT_ROOT, load_config
from crabcam.models import load_models
from crabcam.synth import build_standard_set


def main() -> None:
    cfg = load_config()
    detector, _ = load_models(cfg)
    out = build_standard_set(detector, PROJECT_ROOT / "data" / "synthetic")
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
