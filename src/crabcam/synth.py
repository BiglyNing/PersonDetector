"""Synthetic test video built from InsightFace's bundled sample photo.

Test faces may only come from images shipped with InsightFace/OpenCV, so we
cut the six faces out of InsightFace's group photo ``t1`` and animate them over
a plain background: standing still, walking past sideways (with motion blur),
approaching the camera, and two people crossing. Each clip comes with a pass
log (who, pass type, start, end), the same format real recording sessions use.

This exercises detection, tracking, quality gating and confirmation without a
camera. It does NOT measure accuracy: the enrollment photo and the video come
from the same source image, so scores are much higher than in real life.

Night 2 adds crossing passes (walking left or right), small faces (20-45 px in
a 1920x1080 frame) and a neighbour walking beside someone. "Turned" faces are a
PERSPECTIVE WARP of a frontal photo: they move the landmarks like a head turn
and lower scores, but they are not real side views. A sample photo has no
profile to show, so these clips cannot answer the sustained-profile question.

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
    kind: str            # standing | sideways | approaching | crossing_glance | crossing_profile
    duration: float      # seconds on screen
    gap_after: float = 0.6   # empty seconds after the pass
    face_px: float = 150     # face width on screen (approaching: at the end)
    blur_px: int = 0         # horizontal motion-blur length (sideways / crossing)
    y: float = 0.45          # vertical position, fraction of frame height
    with_person: str | None = None  # a second person crossing (the other way, unless same_dir)
    direction: str = "right"        # crossing: the way the person walks
    turn: float = 0.0               # 0..0.6: perspective squeeze of one side (fake head turn)
    with_px: float | None = None    # the second person's face size (default: same)
    same_dir: bool = False          # the second person walks beside, not towards
    with_dy: float = 0.0            # second person's vertical offset, fraction of frame height
    with_dx: float = 0.12           # same_dir: how far behind the second person walks (frame width)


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


def turn_patch(patch: np.ndarray, amount: float, facing: str = "right") -> np.ndarray:
    """A fake head turn: squeeze one side of a frontal patch with a perspective warp.

    ``amount`` 0..0.6 is how far the far edge moves in (fraction of the width).
    The landmarks move like a turn (the nose leaves the eye midline), and
    recognition scores drop, but this is NOT a real side view.
    """
    if amount <= 0:
        return patch
    h, w = patch.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dx, dy = amount * w, amount * 0.25 * h
    if facing == "right":   # the head turns towards the walking direction: left side recedes
        dst = np.float32([[dx, dy], [w, 0], [w, h], [dx, h - dy]])
    else:
        dst = np.float32([[0, 0], [w - dx, dy], [w - dx, h - dy], [0, h]])
    m = cv2.getPerspectiveTransform(src, dst)
    bg = patch[0:4, 0:4].reshape(-1, 3).mean(0).tolist()
    return cv2.warpPerspective(patch, m, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=bg)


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
            elif p.kind in ("crossing_glance", "crossing_profile"):
                # Walk across the frame; "right" = left-to-right as the camera sees it.
                x = -0.08 * w + u * 1.16 * w
                if p.direction == "left":
                    x = w - x
                # A glance: frontal for the middle fifth of the crossing, turned otherwise.
                glancing = p.kind == "crossing_glance" and 0.4 <= u <= 0.6
                face = patch if glancing else turn_patch(patch, p.turn, p.direction)
                _paste(frame, face, x, cy, p.face_px, p.blur_px)
                if other is not None:
                    ox = x - p.with_dx * w if p.same_dir else w - x
                    odir = p.direction if p.same_dir else ("left" if p.direction == "right" else "right")
                    _paste(frame, turn_patch(other, p.turn, odir) if not glancing else other,
                           ox, cy + p.with_dy * h, p.with_px or p.face_px, p.blur_px)
            elif p.kind == "approaching":
                s = 0.45 + 0.55 * u
                _paste(frame, patch, w / 2, cy + (1 - u) * 0.05 * h, p.face_px * s, 0)
            else:
                raise ValueError(p.kind)

        emit(n, draw)
        crossing = p.kind.startswith("crossing")
        direction = p.direction if crossing else ""
        log_rows.append({"who": p.person, "type": p.kind, "start": round(t, 3),
                         "end": round(t + n / fps, 3), "direction": direction})
        if p.with_person:
            odir = direction if (p.same_dir or not crossing) else ("left" if direction == "right" else "right")
            log_rows.append({"who": p.with_person, "type": p.kind, "start": round(t, 3),
                             "end": round(t + n / fps, 3), "direction": odir})
        t += n / fps
        gap = int(p.gap_after * fps)
        emit(gap, lambda f, u: None)
        t += gap / fps

    writer.release()
    return log_rows


def write_pass_log(path: Path, rows: list[dict], roster: list[str]) -> None:
    """Pass log CSV: who,type,start,end,direction. Visitors are people not in the roster."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["who", "type", "start", "end", "direction"])
        wr.writeheader()
        for r in rows:
            row = {"direction": "", **r}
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


# The night-2 sideways set (1920x1080, like the C200): roster A-D, visitors E and F.
# Face sizes are on-screen widths in the full frame; the live detector at 640 px sees
# a third of that. "turn" is the fake perspective turn (not a real side view).
def _p(*args, **kw) -> Pass:
    """A night-2 pass: 2.5 s of empty frames after it, so passes are one person at a time
    (shorter gaps merge activity windows, which is not the case the timing targets are for)."""
    kw.setdefault("gap_after", 2.5)
    return Pass(*args, **kw)


SIDEWAYS_PASSES = [
    _p("A", "standing", 2.5, face_px=130),
    _p("C", "approaching", 2.5, face_px=160),
    _p("B", "crossing_glance", 2.5, face_px=80, blur_px=4, direction="right", turn=0.35),
    _p("B", "crossing_glance", 2.5, face_px=80, blur_px=4, direction="left", turn=0.35),
    _p("D", "crossing_profile", 2.5, face_px=85, blur_px=5, direction="right", turn=0.5),
    _p("D", "crossing_profile", 2.5, face_px=85, blur_px=5, direction="left", turn=0.5),
    # Small, distant walkers: about 14 px at the live detector, 40+ px at full resolution.
    _p("A", "crossing_glance", 3.0, face_px=44, blur_px=2, direction="right", turn=0.3, y=0.35),
    _p("C", "crossing_glance", 3.0, face_px=42, blur_px=2, direction="left", turn=0.3, y=0.4),
    _p("B", "crossing_profile", 3.0, face_px=46, blur_px=2, direction="right", turn=0.45, y=0.38),
    _p("D", "crossing_profile", 3.0, face_px=46, blur_px=2, direction="left", turn=0.45, y=0.38),
    # Too small for the quality gate (min 36 px) even at full resolution: should stay a miss.
    _p("B", "crossing_glance", 3.0, face_px=26, blur_px=1, direction="left", turn=0.3, y=0.3),
    # The fast, blurry walk-by from the first synthetic clip.
    _p("D", "crossing_glance", 1.6, face_px=70, blur_px=9, direction="right", turn=0.3),
    # Visitors.
    _p("E", "crossing_glance", 2.5, face_px=80, blur_px=4, direction="right", turn=0.35),
    _p("F", "crossing_glance", 3.0, face_px=44, blur_px=2, direction="left", turn=0.3, y=0.35),
    _p("F", "standing", 2.0, face_px=120),
    # A neighbour: A (large, recognized live) walks beside C (small, far behind).
    _p("A", "crossing_glance", 3.5, face_px=110, blur_px=3, direction="right", turn=0.25, y=0.5,
         with_person="C", with_px=40, same_dir=True, with_dy=-0.22, with_dx=0.2),
]


def build_sideways_set(detector: Detector, root: Path, fps: int = 30,
                       size: tuple[int, int] = (1920, 1080)) -> dict:
    """The night-2 crossing set: faces, enrollment photos, clip and pass log under ``root``."""
    faces = extract_sample_faces(detector, root / "faces")
    patches = {k: cv2.imread(str(v)) for k, v in faces.items()}
    enroll_dir = root / "enroll"
    enroll_dir.mkdir(parents=True, exist_ok=True)
    for name in ROSTER:
        cv2.imwrite(str(enroll_dir / f"{name}.jpg"), make_enroll_photo(patches[name]))
    clip = root / "sideways.mp4"
    rows = render_clip(clip, SIDEWAYS_PASSES, patches, fps=fps, size=size, seed=1)
    log_path = root / "sideways_passes.csv"
    write_pass_log(log_path, rows, ROSTER)
    return {"clip": clip, "pass_log": log_path, "enroll": enroll_dir, "roster": ROSTER}
