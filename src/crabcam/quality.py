"""Face quality gate: is this frame worth embedding?

A blurry or side-on face gives a misleading embedding, so it is skipped rather
than averaged in. Four signals, all cheap:

  size       shorter side of the detector box, in full-resolution pixels
  sharpness  variance of the Laplacian of the aligned 112x112 crop
             (edges -> high variance; motion blur and upscaled tiny faces -> low)
  yaw        head turn estimated from the 5 landmarks (see estimate_yaw)
  det_score  detector confidence

``ok`` is the hard gate; ``score`` (0..1) ranks frames that passed, and weights
them when a track's embeddings are pooled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import QualityConfig
from .models import Face

# How far the nose tip sits in front of the eyes, as a fraction of the distance
# between the eyes. A typical adult value; only used for a rough yaw estimate.
NOSE_DEPTH_RATIO = 0.6


@dataclass
class Quality:
    size: float
    sharpness: float
    yaw_deg: float
    det_score: float
    score: float = 0.0
    ok: bool = False
    reasons: list[str] = field(default_factory=list)  # why the gate said no


def sharpness(crop_bgr: np.ndarray) -> float:
    """Variance of the Laplacian: a standard, cheap focus/blur measure."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_yaw(kps: np.ndarray) -> float:
    """Rough head yaw in degrees from the eyes and nose tip (0 = facing camera).

    When the head turns by an angle t, the eyes appear closer together
    (distance D*cos t) and the nose tip shifts sideways (depth*sin t), so
        shift / eye_distance = (depth / D) * tan t.
    We measure the shift along the eye line, which also cancels head tilt (roll).
    """
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_vec = right_eye - left_eye
    eye_dist = float(np.linalg.norm(eye_vec))
    if eye_dist < 1e-6:
        return 90.0
    mid = (left_eye + right_eye) / 2.0
    shift = float(np.dot(nose - mid, eye_vec / eye_dist)) / eye_dist
    return math.degrees(math.atan(shift / NOSE_DEPTH_RATIO))


def assess(face: Face, aligned_crop: np.ndarray, cfg: QualityConfig) -> Quality:
    """Measure one face and apply the gate."""
    return from_measurements(face.size, sharpness(aligned_crop), estimate_yaw(face.kps),
                             face.score, cfg)


def from_measurements(size: float, sharp: float, yaw_deg: float, det_score: float,
                      cfg: QualityConfig) -> Quality:
    """Apply the gate to already-measured values (also used when replaying cached clips)."""
    q = Quality(size=size, sharpness=sharp, yaw_deg=yaw_deg, det_score=det_score)
    if q.size < cfg.min_face_px:
        q.reasons.append("small")
    if q.sharpness < cfg.min_sharpness:
        q.reasons.append("blurry")
    if abs(q.yaw_deg) > cfg.max_yaw_deg:
        q.reasons.append("turned")
    if q.det_score < cfg.min_det_score:
        q.reasons.append("low_confidence")
    q.ok = not q.reasons

    size_f = min(1.0, q.size / cfg.ref_face_px)
    sharp_f = min(1.0, q.sharpness / cfg.ref_sharpness)
    pose_f = max(0.0, math.cos(math.radians(q.yaw_deg)))
    q.score = size_f * sharp_f * pose_f * min(1.0, q.det_score)
    return q
