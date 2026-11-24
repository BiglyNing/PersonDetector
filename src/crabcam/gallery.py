"""The gallery: every enrolled template as one NumPy matrix.

A ``Gallery`` is an immutable snapshot. Enrollment never edits it in place; it
builds a new snapshot and swaps one reference in ``GalleryStore`` under a lock
(copy-on-write). The vision worker therefore always reads a complete gallery,
never a half-written one, and needs no lock to search it.

Scores are per person: a person's score is their BEST template's cosine
similarity, so two photos of the same person never compete with each other.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Gallery:
    matrix: np.ndarray        # (N, D) unit vectors, one row per template
    person_ids: np.ndarray    # (N,) person id of each row
    names: dict[int, str] = field(default_factory=dict)
    model: str = ""           # recognizer name; vectors from other models are not comparable
    version: int = 0          # bumped on every swap so the engine can notice changes

    @classmethod
    def empty(cls, model: str = "", dim: int = 512) -> "Gallery":
        return cls(np.zeros((0, dim), dtype=np.float32), np.zeros((0,), dtype=np.int64), {}, model)

    @classmethod
    def from_rows(cls, rows: list[tuple[int, str, np.ndarray]], model: str = "", dim: int = 512,
                  version: int = 0) -> "Gallery":
        """Build from (person_id, name, vector) rows."""
        if not rows:
            g = cls.empty(model, dim)
            return Gallery(g.matrix, g.person_ids, {}, model, version)
        matrix = np.stack([np.asarray(r[2], dtype=np.float32) for r in rows])
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        names = {r[0]: r[1] for r in rows}
        return cls(matrix, ids, names, model, version)

    @property
    def num_people(self) -> int:
        return len(np.unique(self.person_ids))

    @property
    def num_templates(self) -> int:
        return int(self.matrix.shape[0])

    def person_scores(self, q: np.ndarray) -> dict[int, float]:
        """Best cosine similarity per person (vectors are unit length, so a dot product)."""
        if self.num_templates == 0:
            return {}
        sims = self.matrix @ np.asarray(q, dtype=np.float32)
        scores: dict[int, float] = {}
        for pid, s in zip(self.person_ids.tolist(), sims.tolist()):
            if pid not in scores or s > scores[pid]:
                scores[pid] = s
        return scores

    def with_template(self, person_id: int, name: str, vec: np.ndarray) -> "Gallery":
        """A NEW gallery with one more template (this one is unchanged)."""
        vec = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        matrix = np.vstack([self.matrix, vec]) if self.num_templates else vec
        ids = np.append(self.person_ids, person_id)
        names = dict(self.names)
        names[person_id] = name
        return Gallery(matrix, ids, names, self.model, self.version)

    def without_person(self, person_id: int) -> "Gallery":
        keep = self.person_ids != person_id
        names = {k: v for k, v in self.names.items() if k != person_id}
        return Gallery(self.matrix[keep], self.person_ids[keep], names, self.model, self.version)


class GalleryStore:
    """Holds the current gallery; only enrollment (the web server) replaces it."""

    def __init__(self, gallery: Gallery):
        self._gallery = gallery
        self._lock = threading.Lock()

    def get(self) -> Gallery:
        # Reading one attribute is atomic in Python, so readers need no lock.
        return self._gallery

    def update(self, change) -> Gallery:
        """Apply ``change(old) -> new`` and swap it in. Writers are serialized."""
        with self._lock:
            new = change(self._gallery)
            new = Gallery(new.matrix, new.person_ids, new.names, new.model, self._gallery.version + 1)
            self._gallery = new
            return new
