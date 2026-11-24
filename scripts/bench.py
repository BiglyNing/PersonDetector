"""Latency on this machine: milliseconds per frame (detector) and per face (recognizer).

Run:  uv run python scripts/bench.py [--frames 40]

Uses a 1920x1080 frame made from InsightFace's sample group photo (six faces),
so the numbers reflect a full-HD camera frame. Each model is warmed up first.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time

import numpy as np
import onnxruntime

from crabcam.config import load_config
from crabcam.models import (InsightFaceDetector, InsightFaceEmbedder, InsightFaceModels,
                            SFaceEmbedder, YuNetDetector, align_face)


def timed(fn, n: int) -> list[float]:
    for _ in range(3):
        fn()  # warm-up
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def full_hd_frame() -> np.ndarray:
    import insightface.data

    img = insightface.data.get_image("t1")
    canvas = np.full((1080, 1920, 3), 90, np.uint8)
    canvas[97:97 + img.shape[0], 320:320 + img.shape[1]] = img
    return canvas


def report(name: str, ms: list[float], unit: str) -> None:
    print(f"| {name} | {statistics.median(ms):.1f} | {min(ms):.1f} | {max(ms):.1f} | {unit} |")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=40)
    args = ap.parse_args()
    cfg = load_config()
    frame = full_hd_frame()
    n = args.frames

    print(f"Machine: {platform.processor() or platform.machine()} | {platform.system()} {platform.release()}"
          f" | onnxruntime {onnxruntime.__version__} | providers {onnxruntime.get_available_providers()}")
    print("\n| Model | median ms | min | max | per |\n| --- | --- | --- | --- | --- |")

    for size in (640, 320):
        cfg.detector.det_size = size
        m = InsightFaceModels(cfg)
        det = InsightFaceDetector(m)
        faces = det.detect(frame)
        report(f"SCRFD-10G, 1080p frame -> {size} px input ({len(faces)} faces)",
               timed(lambda: det.detect(frame), n), "frame")
    emb = InsightFaceEmbedder(m)
    crop = align_face(frame, faces[0].kps)
    report("ArcFace R50 (w600k_r50), one 112x112 crop", timed(lambda: emb.embed_aligned(crop), n), "face")

    yunet = YuNetDetector(cfg)
    report(f"YuNet, full 1080p frame ({len(yunet.detect(frame))} faces)", timed(lambda: yunet.detect(frame), n), "frame")
    yunet_small = YuNetDetector(cfg, max_side=640)
    report("YuNet, 1080p frame downscaled to 640 px", timed(lambda: yunet_small.detect(frame), n), "frame")
    sface = SFaceEmbedder(cfg)
    report("SFace, one 112x112 crop", timed(lambda: sface.embed_aligned(crop), n), "face")
    return 0


if __name__ == "__main__":
    sys.exit(main())
