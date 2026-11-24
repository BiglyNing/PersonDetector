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

Night 2 (switch ``usable_frame_score``): ``score`` becomes the usable-frame score,
which adds a fifth signal, alignment quality (how well the 5 landmarks fit the
ArcFace template), and softens the head-turn penalty so that a sharp
three-quarter view can outrank a blurry frontal one. The gate itself (``ok``)
does not change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import QualityConfig
from .models import ARCFACE_TEMPLATE, Face

# How far the nose tip sits in front of the eyes, as a fraction of the distance
# between the eyes. A typical adult value; only used for a rough yaw estimate.
NOSE_DEPTH_RATIO = 0.6


@dataclass
class Quality:
    size: float
    sharpness: float
    yaw_deg: float
    det_score: float
    align_err: float | None = None   # landmark misfit after alignment, px in the 112 crop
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


def alignment_error(kps: np.ndarray) -> float:
    """How badly the 5 landmarks fit the ArcFace template, in pixels of the 112x112 crop.

    Fit the best similarity transform (rotation + uniform scale + shift, as
    align_face does) by least squares and return the RMS distance between the
    moved landmarks and the template. A frontal or three-quarter face with
    consistent landmarks fits within a few pixels; a profile, where the eyes
    collapse together and the nose overshoots, or a detector guess on a blurred
    face, fits badly. Closed-form (Umeyama), so it is cheap and deterministic.
    """
    src = np.asarray(kps, dtype=np.float64).reshape(5, 2)
    dst = ARCFACE_TEMPLATE.astype(np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    var_s = float((s0 ** 2).sum())
    if var_s < 1e-9:
        return 112.0
    # Similarity transform as a complex multiplication: d = a * s, a = scale * e^{i theta}.
    sc = s0[:, 0] + 1j * s0[:, 1]
    dc = d0[:, 0] + 1j * d0[:, 1]
    a = (np.conj(sc) * dc).sum() / var_s
    resid = dc - a * sc
    return float(np.sqrt((np.abs(resid) ** 2).mean()))


def usable_score(size: float, sharp: float, yaw_deg: float, det_score: float,
                 align_err: float, cfg: QualityConfig, align_err_ref: float = 6.0) -> float:
    """The usable-frame score (0..1): one number to pick the frames worth embedding.

    Five factors, each 0..1, multiplied so that any one bad signal sinks the frame:
      size       face size relative to ref_face_px
      sharpness  Laplacian variance relative to ref_sharpness
      turn       sqrt(cos yaw): 45 deg keeps 0.84, 70 deg 0.58 (cos alone would give 0.71, 0.34)
      alignment  1 / (1 + (align_err / align_err_ref)^2): halves at align_err_ref pixels
      detector   confidence
    The turn penalty is gentler than before on purpose: ArcFace still matches a
    sharp three-quarter view well, while blur destroys a frontal one.
    """
    size_f = min(1.0, size / cfg.ref_face_px)
    sharp_f = min(1.0, sharp / cfg.ref_sharpness)
    turn_f = math.sqrt(max(0.0, math.cos(math.radians(yaw_deg))))
    align_f = 1.0 / (1.0 + (align_err / align_err_ref) ** 2)
    return size_f * sharp_f * turn_f * align_f * min(1.0, det_score)


def assess(face: Face, aligned_crop: np.ndarray, cfg: QualityConfig,
           usable: bool = False, align_err_ref: float = 6.0) -> Quality:
    """Measure one face and apply the gate."""
    return from_measurements(face.size, sharpness(aligned_crop), estimate_yaw(face.kps),
                             face.score, cfg, alignment_error(face.kps) if usable else None,
                             align_err_ref)


def from_measurements(size: float, sharp: float, yaw_deg: float, det_score: float,
                      cfg: QualityConfig, align_err: float | None = None,
                      align_err_ref: float = 6.0) -> Quality:
    """Apply the gate to already-measured values (also used when replaying cached clips).

    With ``align_err`` given, ``score`` is the usable-frame score; without it,
    the original (baseline) score.
    """
    q = Quality(size=size, sharpness=sharp, yaw_deg=yaw_deg, det_score=det_score,
                align_err=align_err)
    if q.size < cfg.min_face_px:
        q.reasons.append("small")
    if q.sharpness < cfg.min_sharpness:
        q.reasons.append("blurry")
    if abs(q.yaw_deg) > cfg.max_yaw_deg:
        q.reasons.append("turned")
    if q.det_score < cfg.min_det_score:
        q.reasons.append("low_confidence")
    q.ok = not q.reasons

    if align_err is not None:
        q.score = usable_score(size, sharp, yaw_deg, det_score, align_err, cfg, align_err_ref)
        return q
    size_f = min(1.0, q.size / cfg.ref_face_px)
    sharp_f = min(1.0, q.sharpness / cfg.ref_sharpness)
    pose_f = max(0.0, math.cos(math.radians(q.yaw_deg)))
    q.score = size_f * sharp_f * pose_f * min(1.0, q.det_score)
    return q
