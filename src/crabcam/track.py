"""Face tracking: give each person one ID across frames.

Default: ByteTrack from Roboflow's ``trackers`` package. Its second matching
pass keeps low-confidence (often blurred) boxes attached to their track, which
matters for people walking past.

Fallback: ``IouTracker``, a simple greedy box-overlap tracker with no motion
model, used if ``trackers`` fails to import or is turned off in config.

Both return a list of (track_id, Face) pairs for the faces they are tracking.
Detections the tracker hasn't confirmed yet (ByteTrack needs two frames) are
left out; they are not ready to collect evidence.
"""

from __future__ import annotations

import logging

import numpy as np

from .config import TrackerConfig
from .models import Face

log = logging.getLogger(__name__)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two [x0, y0, x1, y1] boxes."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


class ByteTrackFaceTracker:
    name = "bytetrack"

    def __init__(self, cfg: TrackerConfig, fps: float = 30.0):
        import supervision as sv
        from trackers import ByteTrackTracker

        self._sv = sv
        self.tracker = ByteTrackTracker(
            lost_track_buffer=cfg.lost_track_buffer,
            frame_rate=fps,
            track_activation_threshold=cfg.activation,
            minimum_consecutive_frames=2,
            minimum_iou_threshold=cfg.min_iou,
            high_conf_det_threshold=cfg.high_conf,
        )

    def update(self, faces: list[Face], ts: float) -> list[tuple[int, Face]]:
        sv = self._sv
        if faces:
            xyxy = np.stack([f.bbox for f in faces]).astype(np.float32)
            conf = np.array([f.score for f in faces], dtype=np.float32)
        else:
            xyxy = np.empty((0, 4), dtype=np.float32)
            conf = np.empty((0,), dtype=np.float32)
        # Carry each face's index through the tracker so we can find its landmarks again.
        dets = sv.Detections(xyxy=xyxy, confidence=conf,
                             data={"face_index": np.arange(len(faces))})
        out = self.tracker.update(dets, timestamp=ts)
        result = []
        for tid, idx in zip(out.tracker_id, out.data.get("face_index", [])):
            if tid >= 0:
                result.append((int(tid), faces[int(idx)]))
        return result


class IouTracker:
    """Greedy IoU matching: each face joins the free track it overlaps most."""

    name = "iou"

    def __init__(self, cfg: TrackerConfig, fps: float = 30.0):
        self.min_iou = max(cfg.min_iou, 0.2)
        self.max_age_s = cfg.lost_track_buffer / 30.0
        self.tracks: dict[int, tuple[np.ndarray, float]] = {}  # id -> (last box, last ts)
        self.next_id = 1

    def update(self, faces: list[Face], ts: float) -> list[tuple[int, Face]]:
        # Forget tracks not seen for too long.
        self.tracks = {k: v for k, v in self.tracks.items() if ts - v[1] <= self.max_age_s}
        # Score every (track, face) pair, then match best-first.
        pairs = []
        for tid, (box, _) in self.tracks.items():
            for i, f in enumerate(faces):
                o = iou(box, f.bbox)
                if o >= self.min_iou:
                    pairs.append((o, tid, i))
        pairs.sort(reverse=True)
        used_tracks, used_faces, result = set(), set(), []
        for _, tid, i in pairs:
            if tid in used_tracks or i in used_faces:
                continue
            used_tracks.add(tid)
            used_faces.add(i)
            result.append((tid, faces[i]))
        for i, f in enumerate(faces):
            if i not in used_faces:
                result.append((self.next_id, f))
                self.next_id += 1
        for tid, f in result:
            self.tracks[tid] = (f.bbox.copy(), ts)
        return result


def make_tracker(cfg: TrackerConfig, fps: float = 30.0):
    if cfg.backend == "bytetrack":
        try:
            return ByteTrackFaceTracker(cfg, fps)
        except Exception as exc:  # noqa: BLE001 - any import/init failure -> fallback
            log.error("ByteTrack unavailable (%s); using the simple IoU tracker", exc)
    return IouTracker(cfg, fps)
