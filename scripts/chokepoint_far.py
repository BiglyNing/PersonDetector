"""A "distant" variant of a prepared ChokePoint session (STAND-IN for small faces).

Each 800x600 frame is shrunk by --scale (default 0.5) and pasted into the middle of a
1920x1080 grey canvas, like the C200's frame with people further away. Faces become
about 15-73 px wide in the full frame, i.e. 5-24 px at the 640-px live detector, while
full-resolution search still sees all of them. This tests DETECTION RANGE on real faces;
it is a resampled image, not real distance (no extra blur, noise or perspective).

Run after scripts/chokepoint_prep.py:
    uv run python scripts/chokepoint_far.py [--sequence P1E_S1] [--cameras C2,C3]

Writes data/chokepoint/<sequence>_far/<sequence>_far_<cam>.mp4 + pass logs, and copies
enroll/ (the enrollment photos are the same full-size crops as the plain session).
"""

from __future__ import annotations

import argparse
import shutil
import sys

import cv2
import numpy as np

from crabcam.config import PROJECT_ROOT

ROOT = PROJECT_ROOT / "data" / "chokepoint"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", default="P1E_S1")
    ap.add_argument("--cameras", default="C2,C3")
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    src = ROOT / args.sequence
    dst = ROOT / f"{args.sequence}_far"
    dst.mkdir(parents=True, exist_ok=True)
    if not (dst / "enroll").exists():
        shutil.copytree(src / "enroll", dst / "enroll")
    for cam in args.cameras.split(","):
        clip = src / f"{args.sequence}_{cam}.avi"
        out = dst / f"{args.sequence}_far_{cam}.mp4"
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080))
        canvas = np.full((1080, 1920, 3), 96, np.uint8)
        n = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            small = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            frame = canvas.copy()
            y = (1080 - small.shape[0]) // 2
            x = (1920 - small.shape[1]) // 2
            frame[y:y + small.shape[0], x:x + small.shape[1]] = small
            writer.write(frame)
            n += 1
        writer.release()
        shutil.copy(src / f"{args.sequence}_{cam}_passes.csv", dst / f"{args.sequence}_far_{cam}_passes.csv")
        print(f"{out.name}: {n} frames at 1920x1080 (scale {args.scale})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
