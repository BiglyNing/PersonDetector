"""Synthetic test video built from InsightFace's bundled sample photo.

Test faces may only come from images shipped with InsightFace/OpenCV, so we
cut the six faces out of InsightFace's group photo ``t1`` and animate them over
a plain background: standing still, walking past sideways (with motion blur),
approaching the camera, and two people crossing. Each clip comes with a pass
log (who, pass type, start, end), the same format real recording sessions use.

This exercises detection, tracking, quality gating and confirmation without a
camera. It does NOT measure accuracy: the enrollment photo and the video come
from the same source image, so scores are much higher than in real life.

Everything this module writes goes under data/ (faces are kept out of src/ and tests/).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import Detector

# Letters for the six faces in t1, ordered left to right.
FACE_NAMES = ["A", "B", "C", "D", "E", "F"]


@dataclass
class Pass:
    person: str          # face letter, e.g. "A"
    kind: str            # standing | sideways | approaching
    duration: float      # seconds on screen
    gap_after: float = 0.6   # empty seconds after the pass
    face_px: float = 150     # face width on screen (approaching: at the end)
    blur_px: int = 0         # horizontal motion-blur length (sideways)
    y: float = 0.45          # vertical position, fraction of frame height
    with_person: str | None = None  # a second person crossing the other way


def extract_sample_faces(detector: Detector, out_dir: Path) -> dict[str, Path]:
    """Cut each face in InsightFace's t1 photo into its own square patch PNG."""
    import insightface.data

    img = insightface.data.get_image("t1")
    faces = sorted(detector.detect(img), key=lambda f: f.bbox[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, f in zip(FACE_NAMES, faces):
        x0, y0, x1, y1 = f.bbox
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) * 0.9  # patch is ~1.8x the face box
        a, b = int(max(0, cx - half)), int(max(0, cy - half))
        c, d = int(min(img.shape[1], cx + half)), int(min(img.shape[0], cy + half))
        patch = img[b:d, a:c]
        path = out_dir / f"face_{name}.png"
        cv2.imwrite(str(path), patch)
        paths[name] = path
    return paths


def make_enroll_photo(patch: np.ndarray, size: int = 480) -> np.ndarray:
    """A 'clear photo' for enrollment: the patch on a light background, upscaled."""
    h, w = patch.shape[:2]
    canvas = np.full((int(size * 1.25), size, 3), 225, dtype=np.uint8)
    scale = size * 0.8 / max(h, w)
    p = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    y = (canvas.shape[0] - p.shape[0]) // 2
    x = (canvas.shape[1] - p.shape[1]) // 2
    canvas[y:y + p.shape[0], x:x + p.shape[1]] = p
    return canvas


def _background(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grad = np.linspace(70, 140, w, dtype=np.float32)[None, :].repeat(h, 0)
    bg = np.stack([grad, grad * 0.95, grad * 0.9], axis=2)
    bg += rng.normal(0, 4, bg.shape)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _paste(frame: np.ndarray, patch: np.ndarray, cx: float, cy: float, face_px: float,
           blur_px: int) -> None:
    """Paste a face patch centred at (cx, cy) with a soft elliptical edge."""
    # The face box is ~1/1.8 of the patch, so scale the patch to make the face face_px wide.
    side = max(8, int(face_px * 1.8))
    p = cv2.resize(patch, (side, side), interpolation=cv2.INTER_AREA if side < patch.shape[0]
                   else cv2.INTER_CUBIC).astype(np.float32)
    mask = np.zeros((side, side), np.float32)
    cv2.ellipse(mask, (side // 2, side // 2), (int(side * 0.42), int(side * 0.48)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), side * 0.04 + 0.5)
    if blur_px > 1:
        k = np.zeros((blur_px, blur_px), np.float32)
        k[blur_px // 2, :] = 1.0 / blur_px
        p = cv2.filter2D(p, -1, k)
        mask = cv2.filter2D(mask, -1, k)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    # Clip to the frame.
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(frame.shape[1], x0 + side), min(frame.shape[0], y0 + side)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    px0, py0 = fx0 - x0, fy0 - y0
    region = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    pp = p[py0:py0 + (fy1 - fy0), px0:px0 + (fx1 - fx0)]
    mm = mask[py0:py0 + (fy1 - fy0), px0:px0 + (fx1 - fx0), None]
    frame[fy0:fy1, fx0:fx1] = np.clip(region * (1 - mm) + pp * mm, 0, 255).astype(np.uint8)


def render_clip(out_path: Path, passes: list[Pass], patches: dict[str, np.ndarray],
                fps: int = 30, size: tuple[int, int] = (1280, 720), seed: int = 0,
                lead_in: float = 0.5) -> list[dict]:
    """Write an MP4 of the passes and return the pass log rows."""
    w, h = size
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write video {out_path}")
    bg = _background(w, h, seed)
    rng = np.random.default_rng(seed)
    log_rows: list[dict] = []
    t = 0.0

    def emit(n_frames: int, draw) -> None:
        for k in range(n_frames):
            frame = bg.copy()
            draw(frame, k / max(1, n_frames - 1))
            writer.write(frame)

    emit(int(lead_in * fps), lambda f, u: None)
    t += int(lead_in * fps) / fps

    for p in passes:
        n = int(p.duration * fps)
        patch = patches[p.person]
        other = patches[p.with_person] if p.with_person else None
        cy = p.y * h

        def draw(frame, u, p=p, patch=patch, other=other, cy=cy):
            if p.kind == "standing":
                jx, jy = rng.normal(0, 1.5, 2)  # small natural sway
                _paste(frame, patch, w / 2 + jx, cy + jy, p.face_px, 0)
            elif p.kind == "sideways":
                x = -0.1 * w + u * 1.2 * w
                _paste(frame, patch, x, cy, p.face_px, p.blur_px)
                if other is not None:
                    _paste(frame, other, w - x, cy + 10, p.face_px, p.blur_px)
            elif p.kind == "approaching":
                s = 0.45 + 0.55 * u
                _paste(frame, patch, w / 2, cy + (1 - u) * 0.05 * h, p.face_px * s, 0)
            else:
                raise ValueError(p.kind)

        emit(n, draw)
        log_rows.append({"who": p.person, "type": p.kind, "start": round(t, 3),
                         "end": round(t + n / fps, 3)})
        if p.with_person:
            log_rows.append({"who": p.with_person, "type": p.kind, "start": round(t, 3),
                             "end": round(t + n / fps, 3)})
        t += n / fps
        gap = int(p.gap_after * fps)
        emit(gap, lambda f, u: None)
        t += gap / fps

    writer.release()
    return log_rows


def write_pass_log(path: Path, rows: list[dict], roster: list[str]) -> None:
    """Pass log CSV: who,type,start,end. Visitors are people not in the roster."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["who", "type", "start", "end"])
        wr.writeheader()
        for r in rows:
            row = dict(r)
            if row["who"] not in roster:
                row["type"] = "visitor"
            wr.writerow(row)


# The standard synthetic session: roster A-D, visitors E and F.
ROSTER = ["A", "B", "C", "D"]
STANDARD_PASSES = [
    Pass("A", "standing", 2.5, face_px=150),
    Pass("B", "sideways", 2.5, face_px=110, blur_px=5),
    Pass("C", "approaching", 2.5, face_px=180),
    Pass("E", "sideways", 2.5, face_px=110, blur_px=5),      # visitor
    Pass("D", "sideways", 2.0, face_px=90, blur_px=9),       # faster, blurrier
    Pass("F", "standing", 2.0, face_px=140),                 # visitor
    Pass("A", "sideways", 2.5, face_px=110, blur_px=5, y=0.35, with_person="C"),  # crossing
]


def build_standard_set(detector: Detector, root: Path, fps: int = 30) -> dict:
    """Create face patches, enrollment photos, the standard clip and its pass log."""
    faces = extract_sample_faces(detector, root / "faces")
    patches = {k: cv2.imread(str(v)) for k, v in faces.items()}
    enroll_dir = root / "enroll"
    enroll_dir.mkdir(parents=True, exist_ok=True)
    enroll = {}
    for name, patch in patches.items():
        path = enroll_dir / f"{name}.jpg"
        cv2.imwrite(str(path), make_enroll_photo(patch))
        enroll[name] = path
    clip = root / "standard.mp4"
    rows = render_clip(clip, STANDARD_PASSES, patches, fps=fps)
    log_path = root / "standard_passes.csv"
    write_pass_log(log_path, rows, ROSTER)
    return {"clip": clip, "pass_log": log_path, "enroll": enroll, "patches": faces,
            "roster": ROSTER}
