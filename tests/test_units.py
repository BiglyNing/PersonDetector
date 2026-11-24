"""Small units: config loading, copy-on-write gallery, quality signals, trackers,
the attendance UNIQUE constraint, and the pass-log reader."""

from __future__ import annotations

import sqlite3

import cv2
import numpy as np
import pytest

from crabcam.config import config_from_dict
from crabcam.db import Database
from crabcam.evaluation import read_pass_log
from crabcam.gallery import Gallery, GalleryStore
from crabcam.quality import estimate_yaw, sharpness
from crabcam.track import IouTracker, make_tracker
from helpers import basis, face_at


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        config_from_dict({"decision": {"t_abz": 0.4}})
    with pytest.raises(ValueError):
        config_from_dict({"nonsense": {}})
    cfg = config_from_dict({"decision": {"rule": "R3"}})
    assert cfg.decision.rule == "R3" and cfg.decision.t_abs == 0.40


def test_example_config_loads():
    from crabcam.config import PROJECT_ROOT, load_config

    cfg = load_config(PROJECT_ROOT / "config.example.yaml")
    assert cfg.decision.rule == "R2"   # R2 is the default until the eval says otherwise


def test_gallery_swap_is_copy_on_write():
    store = GalleryStore(Gallery.empty(dim=512))
    old = store.get()
    new = store.update(lambda g: g.with_template(1, "Ada", basis(0)))
    assert old.num_templates == 0 and new.num_templates == 1   # the old snapshot is untouched
    assert new.version == old.version + 1
    newer = store.update(lambda g: g.without_person(1))
    assert new.num_templates == 1 and newer.num_templates == 0


def test_yaw_estimate():
    frontal = np.array([[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], np.float32)
    assert abs(estimate_yaw(frontal)) < 1
    turned = frontal.copy()
    turned[2, 0] += 12                                  # nose shifted towards one eye
    assert 15 < estimate_yaw(turned) < 40
    turned[2, 0] -= 24
    assert -40 < estimate_yaw(turned) < -15


def test_sharpness_drops_with_blur():
    rng = np.random.default_rng(0)
    img = (rng.random((112, 112, 3)) * 255).astype(np.uint8)
    assert sharpness(cv2.GaussianBlur(img, (0, 0), 3)) < sharpness(img) / 5


@pytest.mark.parametrize("backend", ["bytetrack", "iou"])
def test_tracker_keeps_one_id_for_a_moving_face(backend):
    cfg = config_from_dict({"tracker": {"backend": backend}})
    tracker = make_tracker(cfg.tracker, 30)
    ids = set()
    for i in range(20):
        out = tracker.update([face_at(100 + 5 * i)], i / 30)
        ids |= {tid for tid, _ in out}
    assert len(ids) == 1


def test_iou_tracker_gives_two_people_two_ids():
    cfg = config_from_dict({"tracker": {"backend": "iou"}})
    tr = IouTracker(cfg.tracker)
    out = tr.update([face_at(100), face_at(500)], 0.0)
    assert len({tid for tid, _ in out}) == 2


def test_attendance_unique_constraint_and_meeting_per_date(data_dir):
    from datetime import date

    db = Database(data_dir / "t.db", data_dir)
    pid = db.add_person("Ada")
    m1 = db.meeting_for(date(2026, 11, 20))
    assert db.meeting_for(date(2026, 11, 20)) == m1          # same day -> same meeting
    assert db.meeting_for(date(2026, 11, 21)) != m1
    assert db.upsert_attendance(m1, pid, "2026-11-20T18:00:00", 0.6, None, "auto") is True
    assert db.upsert_attendance(m1, pid, "2026-11-20T19:00:00", 0.7, None, "auto") is False
    rows = db.attendance(m1)
    assert len(rows) == 1 and rows[0]["last_seen"].endswith("19:00:00") and rows[0]["best_score"] == 0.7
    assert rows[0]["first_seen"].endswith("18:00:00")
    # The database itself refuses a second row, even if someone bypasses the upsert.
    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute("INSERT INTO attendance (meeting_id, person_id, first_seen, last_seen, method)"
                        " VALUES (?, ?, 'x', 'x', 'auto')", (m1, pid))
    db.close()


def test_doorway_roi_crops_before_detection_and_maps_back_to_full_frame():
    from crabcam.models import Face, RoiDetector

    class Inner:
        name = "fake"

        def __init__(self):
            self.seen_shape = None

        def detect(self, img, input_size=None, det_thresh=None):
            self.seen_shape = img.shape
            kps = np.array([[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], np.float32)
            return [Face(np.array([20, 30, 80, 100], np.float32), kps, 0.9)]

    inner = Inner()
    det = RoiDetector(inner, [0.25, 0.5, 0.75, 1.0])
    frame = np.zeros((1080, 1920, 3), np.uint8)
    (face,) = det.detect(frame)
    assert inner.seen_shape[:2] == (540, 960)        # the full-resolution doorway, not a downscale
    assert face.bbox.tolist() == [500, 570, 560, 640]  # offset by (480, 540)
    assert face.kps[0].tolist() == [510, 580]


def test_pass_log_reader_accepts_hand_written_logs(data_dir):
    p = data_dir / "passes.csv"
    p.write_text("who,type,start,end\nAda,standing,1.0,3.5\nVisitor 1, Visitor ,4,6\n", encoding="utf-8")
    passes = read_pass_log(p)
    assert passes[1].who == "Visitor 1" and passes[1].type == "visitor"
    p.write_text("who,type,start,end\nAda,running,1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="type must be"):
        read_pass_log(p)
