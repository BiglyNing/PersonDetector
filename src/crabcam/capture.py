"""Frame sources: a live camera thread that keeps only the newest frame, and a
deterministic video-file reader for tests, evaluation and headless runs.

Every frame carries a timestamp in seconds. For a camera it is wall-clock
(time.monotonic); for a video file it is the frame's media time
(frame_index / fps), so replaying a clip always gives the same timings.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Frame:
    image: np.ndarray   # BGR, full resolution
    ts: float           # seconds
    index: int          # frame number since the source opened


def open_camera(index: int, width: int, height: int, fourcc: str, fps: int):
    """Open a webcam, asking for MJPG at the given size.

    Returns (capture, backend_name). On Windows DirectShow honours the MJPG
    request more reliably than Media Foundation, so it is tried first.
    """
    backends = [("dshow", cv2.CAP_DSHOW), ("any", cv2.CAP_ANY)] if sys.platform == "win32" \
        else [("any", cv2.CAP_ANY)]
    for name, api in backends:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap.release()
            continue
        # FOURCC must be set before the size for some drivers to switch to MJPG.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # don't queue stale frames in the driver
        return cap, name
    return None, "none"


def is_camera_source(source: str | int) -> bool:
    return isinstance(source, int) or str(source).isdigit()


class VideoFileReader:
    """Read every frame of a video file in order (no dropping, no real-time pacing)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        while True:
            ok, img = self.cap.read()
            if not ok:
                break
            yield Frame(img, i / self.fps, i)
            i += 1
        self.cap.release()


class LatestFrameGrabber:
    """Background thread that reads frames nonstop and keeps only the newest.

    If the vision worker falls behind, old frames are overwritten instead of
    queueing up, so the system never lags further and further behind reality.

    A video file source is paced at its own fps (so the live UI looks like a
    camera) and loops if ``loop`` is set. Its timestamps are media time, plus an
    offset per loop so time keeps moving forward.
    """

    def __init__(self, source: str | int, width: int = 1920, height: int = 1080,
                 fourcc: str = "MJPG", fps: int = 30, loop: bool = True,
                 exposure: float | None = None, gain: float | None = None):
        self.source = source
        self.is_camera = is_camera_source(source)
        self.loop = loop
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.measured_fps = 0.0
        self.error: str | None = None
        self.ended = False
        self.ended_at: float | None = None   # monotonic time a non-looping file ended
        # Optional hook called with EVERY captured frame, on this thread (the
        # second-look frame buffer). It must return immediately.
        self.on_frame = None

        if self.is_camera:
            # Kept so the camera can be reopened if it is unplugged and plugged back in.
            self._camera_args = (int(source), width, height, fourcc, fps)
            self._exposure, self._gain = exposure, gain
            self.cap, self.backend = open_camera(*self._camera_args)
            if self.cap is None:
                raise RuntimeError(f"cannot open camera {source}")
            self._apply_camera_controls()
            self.video_fps = fps
        else:
            if not Path(str(source)).exists():
                raise FileNotFoundError(f"video not found: {source}")
            self.cap = cv2.VideoCapture(str(source))
            self.backend = "file"
            self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def start(self) -> "LatestFrameGrabber":
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.cap.release()

    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def _apply_camera_controls(self) -> None:
        if self._exposure is not None:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # manual (DirectShow/V4L)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, self._exposure)
        if self._gain is not None:
            self.cap.set(cv2.CAP_PROP_GAIN, self._gain)

    def _reopen_camera(self) -> bool:
        """Release the dead capture and try to open the camera again."""
        self.cap.release()
        cap, backend = open_camera(*self._camera_args)
        if cap is None:
            # Keep a released placeholder so read() keeps failing until the next try.
            self.cap = cv2.VideoCapture()
            return False
        self.cap, self.backend = cap, backend
        self._apply_camera_controls()
        log.info("camera %s reopened (%s)", self.source, backend)
        return True

    # A camera that fails this many reads in a row (about 1 s) is treated as unplugged.
    REOPEN_AFTER_FAILURES = 20
    REOPEN_INTERVAL_S = 2.0

    def _run(self) -> None:
        index, count, t_window = 0, 0, time.monotonic()
        loop_offset, file_t0 = 0.0, time.monotonic()
        index_in_loop = -1  # frame number within the current pass of a video file
        failures, last_reopen = 0, 0.0
        while not self._stop.is_set():
            ok, img = self.cap.read()
            if not ok:
                if self.is_camera:
                    # Unplugged, reconnected or grabbed by another app: keep retrying,
                    # reopening the device every couple of seconds, so the demo recovers
                    # without a restart.
                    failures += 1
                    self.error = "camera read failed; retrying (is it plugged in, or open in another app?)"
                    self.measured_fps = 0.0
                    now = time.monotonic()
                    if failures >= self.REOPEN_AFTER_FAILURES and now - last_reopen >= self.REOPEN_INTERVAL_S:
                        last_reopen = now
                        if self._reopen_camera():
                            failures = 0
                    time.sleep(0.05)
                    continue
                if not self.loop:
                    self.ended_at = time.monotonic()
                    self.ended = True
                    break
                if index_in_loop < 0:
                    self.error = "video has no readable frames"
                    self.ended = True
                    break
                # Rewind the clip and keep time increasing across loops.
                loop_offset += (index_in_loop + 1) / self.video_fps
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                file_t0 = time.monotonic()
                index_in_loop = -1
                continue
            if self.is_camera:
                ts = time.monotonic()
                failures, self.error = 0, None  # the camera is delivering frames again
            else:
                index_in_loop = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                media_t = index_in_loop / self.video_fps
                ts = loop_offset + media_t
                # Pace file playback to real time.
                delay = file_t0 + media_t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            frame = Frame(img, ts, index)
            with self._lock:
                self._frame = frame
            if self.on_frame is not None:
                self.on_frame(frame)
            index += 1
            count += 1
            now = time.monotonic()
            if now - t_window >= 1.0:
                self.measured_fps = count / (now - t_window)
                count, t_window = 0, now
