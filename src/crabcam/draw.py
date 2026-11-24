"""Draw track boxes and names on the preview frame streamed to the Live page.

Colours follow the design: white while scanning, amber for a provisional
name, green once confirmed (attendance written).
"""

from __future__ import annotations

import cv2
import numpy as np

from .engine import FrameResult

# BGR colours
WHITE = (235, 235, 235)
AMBER = (0, 180, 255)
GREEN = (80, 200, 60)
GREY = (150, 150, 150)

COLOURS = {"scanning": WHITE, "provisional": AMBER, "conflict": AMBER, "confirmed": GREEN}


def label_for(status: str, name: str | None) -> str:
    if status == "confirmed":
        return name or "?"
    if status in ("provisional", "conflict") and name:
        return f"{name}?"
    return "Scanning..."


def placeholder_jpeg(text: str, width: int = 960, height: int = 540) -> bytes:
    """A dark frame with a message, shown before the first frame or without a camera."""
    img = np.full((height, width, 3), 32, dtype=np.uint8)
    for i, line in enumerate(text.split("\n")):
        cv2.putText(img, line, (40, height // 2 - 20 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (200, 200, 200), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


def draw_preview(image: np.ndarray, result: FrameResult | None, width: int,
                 roi: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Downscale the frame to ``width`` and draw boxes and labels on it."""
    h, w = image.shape[:2]
    scale = min(1.0, width / w)
    out = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1 else image.copy()
    if roi is not None and roi != (0, 0, w, h):
        x0, y0, x1, y1 = (int(v * scale) for v in roi)
        cv2.rectangle(out, (x0, y0), (x1, y1), GREY, 1)
    if result is None:
        return out
    for t in result.tracks:
        x0, y0, x1, y1 = (int(v * scale) for v in t.bbox)
        colour = COLOURS.get(t.status, WHITE)
        thick = 3 if t.status == "confirmed" else 2
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, thick)
        text = label_for(t.status, t.name)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 6, y0)
        cv2.rectangle(out, (x0, ty - th - 6), (x0 + tw + 8, ty), colour, -1)
        cv2.putText(out, text, (x0 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2,
                    cv2.LINE_AA)
    return out
