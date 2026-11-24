"""M2 camera smoke test: what does this webcam really deliver?

Run:  uv run python scripts/camera_smoke.py [--index 0] [--seconds 10]

Opens the camera at 1920x1080 asking for MJPG, measures the real frame rate,
saves one frame to data/camera_smoke.jpg, then tries to switch to a short
manual exposure and reports which controls the driver accepted.

The whole test runs in a child process with a hard timeout, because some
webcam drivers hang forever in VideoCapture.open() or read().
"""

import argparse
import json
import multiprocessing as mp
import sys
import time

import cv2

from crabcam.capture import open_camera
from crabcam.config import PROJECT_ROOT


def probe(index: int, seconds: float, out: "mp.Queue") -> None:
    result: dict = {"index": index}
    cap, backend = open_camera(index, 1920, 1080, "MJPG", 30)
    result["backend"] = backend
    if cap is None or not cap.isOpened():
        result["error"] = "could not open camera"
        out.put(result)
        return
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    result["fourcc"] = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))
    result["reported_size"] = [cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)]
    result["reported_fps"] = cap.get(cv2.CAP_PROP_FPS)

    # Warm up: the first frames are often slow or dark while auto-exposure settles.
    for _ in range(5):
        cap.read()
    n, t0, frame = 0, time.perf_counter(), None
    while time.perf_counter() - t0 < seconds:
        ok, f = cap.read()
        if ok:
            n += 1
            frame = f
    elapsed = time.perf_counter() - t0
    result["measured_fps"] = round(n / elapsed, 2)
    if frame is not None:
        result["frame_shape"] = list(frame.shape)
        path = PROJECT_ROOT / "data" / "camera_smoke.jpg"
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), frame)
        result["saved"] = str(path)

    # Exposure controls. On DirectShow, CAP_PROP_AUTO_EXPOSURE 0.25 means manual
    # and CAP_PROP_EXPOSURE is log2(seconds), so -8 is about 1/256 s.
    controls = {}
    before = cap.get(cv2.CAP_PROP_EXPOSURE)
    controls["auto_exposure_off"] = bool(cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25))
    controls["exposure_set_-8"] = bool(cap.set(cv2.CAP_PROP_EXPOSURE, -8))
    controls["exposure_before"] = before
    controls["exposure_after"] = cap.get(cv2.CAP_PROP_EXPOSURE)
    controls["gain_set"] = bool(cap.set(cv2.CAP_PROP_GAIN, 100))
    controls["gain_after"] = cap.get(cv2.CAP_PROP_GAIN)
    # Measure fps again with the short exposure.
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min(seconds, 3):
        ok, _ = cap.read()
        n += ok
    controls["fps_after_exposure"] = round(n / (time.perf_counter() - t0), 2)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # give auto exposure back
    result["exposure_controls"] = controls
    cap.release()
    out.put(result)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--timeout", type=float, default=40.0)
    args = ap.parse_args()

    q: mp.Queue = mp.Queue()
    p = mp.Process(target=probe, args=(args.index, args.seconds, q), daemon=True)
    p.start()
    p.join(args.timeout)
    if p.is_alive():
        p.terminate()
        print(json.dumps({"index": args.index, "error": f"timed out after {args.timeout}s"}))
        return 2
    result = q.get() if not q.empty() else {"error": "probe crashed"}
    print(json.dumps(result, indent=2))
    return 0 if "error" not in result else 1


if __name__ == "__main__":
    sys.exit(main())
