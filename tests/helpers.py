"""Shared test helpers: hand-made vectors with exact scores, fake faces.

Gallery templates are orthonormal basis vectors e_1, e_2, ...; a query built as
sum(s_i * e_i) + (remainder on an unused axis) then scores exactly s_i against
person i. That lets each test state the scores it needs directly.
"""

from __future__ import annotations

import math

import numpy as np

from crabcam.config import Config, config_from_dict
from crabcam.gallery import Gallery
from crabcam.models import Face
from crabcam.quality import Quality

DIM = 512
SPARE_AXIS = DIM - 1  # never used by a template


def basis(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def query(scores: dict[int, float]) -> np.ndarray:
    """A unit vector whose dot product with basis(axis) is scores[axis]."""
    v = np.zeros(DIM, dtype=np.float64)
    for axis, s in scores.items():
        v[axis] = s
    rest = 1.0 - float(np.sum(v ** 2))
    assert rest >= -1e-9, "scores too large to fit in a unit vector"
    v[SPARE_AXIS] = math.sqrt(max(0.0, rest))
    return v.astype(np.float32)


def gallery_of(people: dict[int, list[int]], names: dict[int, str] | None = None) -> Gallery:
    """people: person id -> list of basis axes used as that person's templates."""
    rows = []
    for pid, axes in people.items():
        for a in axes:
            rows.append((pid, (names or {}).get(pid, f"P{pid}"), basis(a)))
    return Gallery.from_rows(rows, model="test", dim=DIM)


def make_config(**decision) -> Config:
    cfg = config_from_dict({"tracker": {"backend": "iou"}})
    for k, v in decision.items():
        setattr(cfg.decision, k, v)
    return cfg


def face_at(x: float, y: float = 100.0, size: float = 100.0) -> Face:
    kps = np.array([[x + 30, y + 40], [x + 70, y + 40], [x + 50, y + 60],
                    [x + 35, y + 80], [x + 65, y + 80]], dtype=np.float32)
    return Face(np.array([x, y, x + size, y + size], dtype=np.float32), kps, 0.9)


class FakeFrameFaces:
    """Stands in for LiveFrameFaces: fixed embeddings and a good-quality gate."""

    def __init__(self, embeddings: list[np.ndarray], sharpness: float = 200.0, ok: bool = True):
        self.embeddings = embeddings
        self.sharp = sharpness
        self.ok = ok
        self.embedded = 0

    def crop(self, i):
        return np.zeros((112, 112, 3), np.uint8)

    def quality(self, i):
        return Quality(size=100, sharpness=self.sharp, yaw_deg=0.0, det_score=0.9,
                       score=0.8, ok=self.ok, reasons=[] if self.ok else ["blurry"])

    def embedding(self, i):
        self.embedded += 1
        return self.embeddings[i]
