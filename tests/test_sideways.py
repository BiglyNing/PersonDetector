"""Night-2 (sideways walk-bys) tests: every new behaviour behind a switch.

    Step 0       the detector input size really used; crops/tiles map back to the full frame
    frame choice a sharp three-quarter view outranks a blurry frontal one
    mirror       mirror-averaged embeddings are unit length
    end          decide-at-end confirms once, one row
    neighbour    a window with one confirmed person is still rescanned for the other
    late job     a queued job keeps its frames past the rolling buffer; drops are recorded
    memory       one shared limit holds; nothing is written to disk
    late rows    a late check-in for someone present leaves one row, also after a restart
    profiles     baseline is the default and turns everything off
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from crabcam.config import SWITCHES, config_from_dict, load_config
from crabcam.engine import CONFIRMED, Engine, FrameResult, TrackView
from crabcam.gallery import GalleryStore
from crabcam.models import (Face, detect_in_region, embed_with_mirror, frame_shaped_size, map_faces,
                            nms_faces, tile_regions)
from crabcam.quality import alignment_error, from_measurements, sharpness
from crabcam.secondlook import FrameBuffer, LateCheckin, JobOutcome, SecondLook, rescan_job
from crabcam.synth import Pass, render_clip, turn_patch
from crabcam.track import iou

from helpers import face_at, gallery_of, make_config, query


# --------------------------------------------------------------------------- profiles

def test_baseline_is_the_default_and_turns_every_switch_off():
    # The shipped file, not load_config(): a local config.yaml may choose another profile.
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.example.yaml")
    assert cfg.profile == "baseline"
    assert not any(cfg.switches().values())
    up = config_from_dict({"profile": "upgraded"})
    assert up.profile == "upgraded"
    # A per-switch false wins over the profile; a per-switch true wins over baseline.
    c = config_from_dict({"profile": "upgraded", "sideways": {"rescan": False}})
    assert not c.on("rescan")
    c = config_from_dict({"sideways": {"decide_at_end": True}})
    assert c.on("decide_at_end") and not c.on("rescan")
    with pytest.raises(ValueError):
        config_from_dict({"profile": "fast"})
    assert set(cfg.switches()) == set(SWITCHES)


# --------------------------------------------------------------------------- Step 0

def _t1_frame():
    import insightface.data

    img = insightface.data.get_image("t1")
    frame = np.full((1080, 1920, 3), 110, np.uint8)
    frame[150:150 + img.shape[0], 400:400 + img.shape[1]] = img
    return frame


def test_frame_shaped_size_keeps_the_aspect_and_multiples_of_32():
    assert frame_shaped_size((1080, 1920), 640) == (640, 384)
    assert frame_shaped_size((540, 960), 640) == (640, 384)
    assert frame_shaped_size((600, 800), 640) == (640, 480)
    assert frame_shaped_size((1080, 1920), 0) == (1920, 1088)       # native, rounded up
    assert frame_shaped_size((1920, 1080), 640) == (384, 640)       # portrait


@pytest.mark.parametrize("shaped", [False, True])
def test_detector_input_size_actually_used(models, shaped):
    """The tensor that reaches SCRFD, recorded inside forward(), not what config asks for."""
    detector, embedder = models
    cfg = config_from_dict({"sideways": {"frame_shaped_input": shaped}, "tracker": {"backend": "iou"}})
    engine = Engine(cfg, detector, embedder, GalleryStore(gallery_of({})))
    from crabcam.capture import Frame

    result = engine.process(Frame(_t1_frame(), 0.0, 0))
    assert engine.last_det_input == ((640, 384) if shaped else (640, 640))
    assert result.n_faces == 6                              # same faces either way
    # Larger inputs are honoured too (the ONNX input is symbolic): full detail is available.
    detector.detect(_t1_frame(), input_size=(1920, 1088))
    assert detector.last_input_size == (1920, 1088)


def test_map_faces_undoes_offset_and_scale():
    kps = np.array([[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], np.float32)
    f = Face(np.array([20, 30, 80, 100], np.float32), kps.copy(), 0.9)
    (g,) = map_faces([f], 100, 200, scale=2.0)
    assert g.bbox.tolist() == [110, 215, 140, 250]
    assert g.kps[0].tolist() == [115, 220]


def test_boxes_and_landmarks_from_tiles_and_zoom_crops_map_back(models):
    """Faces found in crops/tiles land where full-frame detection puts them (within 3 px)."""
    detector, _ = models
    frame = _t1_frame()
    full = detector.detect(frame, input_size=(1920, 1088))
    assert len(full) == 6
    # Overlapping tiles, each detected at its own native size, merged with NMS.
    tiled = []
    for region in tile_regions(frame.shape, (960, 640), overlap=0.3):
        tiled += detect_in_region(detector, frame, region,
                                  input_size=frame_shaped_size((region[3] - region[1], region[2] - region[0]), 0))
    tiled = nms_faces(tiled)
    assert len(tiled) == 6
    # A zoom crop around each face, upscaled by the detector.
    for f in full:
        t = max(tiled, key=lambda g: iou(g.bbox, f.bbox))
        assert np.abs(t.bbox - f.bbox).max() < 3 and np.abs(t.kps - f.kps).max() < 3
        cx, cy, side = (f.bbox[0] + f.bbox[2]) / 2, (f.bbox[1] + f.bbox[3]) / 2, 2.2 * (f.bbox[2] - f.bbox[0])
        z = detect_in_region(detector, frame, (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2),
                             input_size=(256, 256))
        best = max(z, key=lambda g: iou(g.bbox, f.bbox))
        assert iou(best.bbox, f.bbox) > 0.8
        assert np.abs(best.kps - f.kps).max() < 3


# --------------------------------------------------------------------------- frame choice

def test_sharp_three_quarter_outranks_blurry_frontal(models, synth):
    """Real crops: a sharp, turned face vs the same face frontal but motion-blurred."""
    detector, _ = models
    patch = synth["patches"]["B"]
    big = cv2.resize(patch, (400, 400), interpolation=cv2.INTER_CUBIC)
    frontal = cv2.blur(big, (1, 1))
    k = np.zeros((15, 15), np.float32)
    k[7, :] = 1 / 15                                     # 15-px horizontal motion blur
    blurry = cv2.filter2D(frontal, -1, k)
    turned = turn_patch(big, 0.35, "right")
    cfg = load_config().quality
    out = {}
    for name, img in (("blurry_frontal", blurry), ("sharp_three_quarter", turned)):
        f = max(detector.detect(img), key=lambda f: f.area)
        from crabcam.models import align_face

        crop = align_face(img, f.kps)
        from crabcam.quality import estimate_yaw

        q = from_measurements(f.size, sharpness(crop), estimate_yaw(f.kps), f.score, cfg,
                              alignment_error(f.kps))
        out[name] = q
    assert abs(out["sharp_three_quarter"].yaw_deg) > abs(out["blurry_frontal"].yaw_deg)
    assert out["sharp_three_quarter"].sharpness > out["blurry_frontal"].sharpness
    assert out["sharp_three_quarter"].score > out["blurry_frontal"].score


def test_usable_score_numbers():
    cfg = load_config().quality
    frontal_kps = np.array([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7], [41.5, 92.4], [70.7, 92.2]], np.float32)
    assert alignment_error(frontal_kps) < 0.5                 # the template fits itself
    blurry = from_measurements(100, 35, 0, 0.85, cfg, alignment_error(frontal_kps))
    three_q = from_measurements(100, 200, 40, 0.80, cfg, 2.5)
    assert three_q.ok and blurry.ok                           # both pass the same gate
    assert three_q.score > blurry.score
    # Badly fitting landmarks sink the score even when everything else is good.
    misfit = from_measurements(100, 200, 0, 0.9, cfg, 18.0)
    assert misfit.score < three_q.score / 3


# --------------------------------------------------------------------------- mirror

def test_mirror_averaged_live_embedding_is_unit_length(models, synth):
    detector, embedder = models
    from crabcam.engine import LiveFrameFaces

    img = cv2.imread(str(synth["enroll"]["A"]))
    faces = detector.detect(img)
    cfg = config_from_dict({"sideways": {"mirror_live": True}})
    ff = LiveFrameFaces(img, faces, embedder, cfg)
    e = ff.embedding(0)
    assert abs(float(np.linalg.norm(e)) - 1.0) < 1e-5
    plain = embedder.embed_aligned(ff.crop(0))
    assert float(e @ plain) > 0.9                             # same face, slightly different vector
    assert abs(float(np.linalg.norm(embed_with_mirror(embedder, ff.crop(0)))) - 1.0) < 1e-5


# --------------------------------------------------------------------------- decide at the end

class EndFrameFaces:
    """One face per frame; votes only on the frames listed in ``good``; cache-like embeddings."""

    def __init__(self, good: bool):
        self.emb = query({0: 0.8}) if good else query({0: 0.2})

    def crop(self, i):
        return np.zeros((112, 112, 3), np.uint8)

    def quality(self, i):
        from crabcam.quality import Quality

        return Quality(size=100, sharpness=200.0, yaw_deg=0.0, det_score=0.9, score=0.8, ok=True)

    def free_embedding(self, i):
        return self.emb

    def embedding(self, i):
        return self.emb


def test_decide_at_end_confirms_once_with_one_row(make_app):
    """Live R2 never fires (the frames it embeds don't vote); all crops together do."""
    app = make_app()
    app.cfg.sideways.decide_at_end = True
    app.cfg.tracker.backend = "iou"
    store = GalleryStore(gallery_of({1: [0], 2: [1]}, {1: "Ada", 2: "Ben"}))
    app.store = store
    pid = app.db.add_person("Ada")
    app.db.add_person("Ben")
    assert pid == 1
    engine = Engine(app.cfg, None, None, store, fps=30)
    app.engine = engine
    sl = app.make_second_look(sync=True)
    good_ts = {1, 11}                    # frames 1 and 11 (0.033 s and 0.367 s) would vote
    events = []
    for k in range(13):                  # 0.4 s of one face; live embeds frames 0, 4, 8, 12
        ts = k / 30
        r = engine.step(ts, [face_at(100 + k)], EndFrameFaces(k in good_ts))
        events += r.events
        sl.observe(r)
    assert not any(e.type == "checkin" for e in events)          # live never confirmed
    r = engine.step(2.5, [], None)                                 # the track ends
    assert any(e.type == "track_end" and e.end_job is not None for e in r.events)
    sl.observe(r)
    assert [m["name"] for m in app.late_checkins] == ["Ada"]
    assert app.late_checkins[0]["source"] == "decide_at_end"
    rows = app.book.rows()
    assert len(rows) == 1 and rows[0]["method"] == "second_look" and rows[0]["delay_s"] is not None


def test_decide_at_end_respects_the_voting_rule():
    """The end decision uses the same vote: a near-tie never confirms, however many crops."""
    from crabcam.decide import Observation, decide_from_observations

    cfg = make_config()
    g = gallery_of({1: [0], 2: [1]})
    tie = query({0: 0.6, 1: 0.57})
    obs = [Observation(k * 0.1, tie, 0.8, 200.0) for k in range(20)]
    pid, _ = decide_from_observations(obs, g, cfg.decision, "R2")
    assert pid is None


# --------------------------------------------------------------------------- neighbour + rescan

@pytest.fixture(scope="module")
def neighbour_clip(models, synth):
    root = Path(synth["root"])
    clip = root / "neighbour.mp4"
    rows = render_clip(clip, [Pass("A", "crossing_glance", 3.0, gap_after=1.5, face_px=120, blur_px=2,
                                   direction="right", turn=0.2, y=0.55, with_person="C", with_px=50,
                                   same_dir=True, with_dy=-0.25, with_dx=0.25)],
                       synth["patches"], fps=30, size=(1920, 1080), seed=3)
    return clip, rows


def test_window_with_a_recognized_neighbour_is_still_rescanned(models, synth, neighbour_clip):
    """A is confirmed live; C is never detected live. The window is still queued (unexplained
    motion), A's faces are skipped per face, and the rescan finds and names C."""
    detector, embedder = models
    clip, _ = neighbour_clip
    from crabcam.capture import VideoFileReader
    from crabcam.evaluation import load_enrollment

    enroll = Path(synth["root"]) / "enroll_neighbour"
    enroll.mkdir(exist_ok=True)
    for n in ("A", "C", "B"):
        (enroll / f"{n}.jpg").write_bytes(synth["enroll"][n].read_bytes())
    gallery = load_enrollment(enroll, detector, embedder)
    pid = {v: k for k, v in gallery.names.items()}
    cfg = config_from_dict({"sideways": {"rescan": True, "zoom_crops": True}})
    outcomes = []
    sl = SecondLook(cfg, detector, embedder, GalleryStore(gallery), outcomes.append, sync=True)
    for fr in VideoFileReader(clip):
        sl.add_frame_sync(fr.image, fr.ts, fr.index)
        # The live path saw only A (the large face), confirmed: C was never detected live.
        faces = [f for f in detector.detect(fr.image, input_size=(1920, 1088)) if f.size > 80]
        tracks = [TrackView(1, [float(x) for x in f.bbox], CONFIRMED, "A", pid["A"], 0.9, 0.1, 0.8,
                            True, 0.9, [], 3, 0) for f in faces]
        r = FrameResult(fr.ts, fr.index, len(faces), tracks, [],
                        det_boxes=[([float(x) for x in f.bbox], f.score) for f in faces],
                        confirmed_boxes=[(t.bbox, pid["A"]) for t in tracks])
        sl.observe(r)
    sl.flush()
    windows = [o for o in outcomes if o.kind == "window"]
    assert windows, "the window must be rescanned even though A was recognized"
    out = windows[0]
    assert out.skipped_faces > 0                                   # A skipped per face
    named = {gallery.names[c.person_id] for o in windows for c in o.checkins}
    assert named == {"C"}                                          # C found; A not re-named


def test_window_where_everyone_was_confirmed_is_not_rescanned():
    cfg = config_from_dict({"sideways": {"rescan": True}, "rescan": {"motion_min_frac": 0.5}})
    jobs = []
    from crabcam.secondlook import WindowTracker

    buf = FrameBuffer(cfg)
    wt = WindowTracker(cfg, buf, jobs.append)
    img = np.zeros((120, 160, 3), np.uint8)
    for k in range(60):
        ts = k / 30
        buf.add(img, ts, k)
        box = [10.0, 10.0, 50.0, 50.0]
        tv = TrackView(1, box, CONFIRMED, "A", 1, 0.9, 0.1, 0.8, True, 0.9, [], 3, 0)
        wt.observe(FrameResult(ts, k, 1, [tv], [], det_boxes=[(box, 0.9)]))
    for k in range(60, 150):
        buf.add(img, k / 30, k)
        wt.observe(FrameResult(k / 30, k, 0, [], []))
    assert jobs == []                                              # nothing left unrecognized
    assert buf.stats()["bytes"] < 200_000                          # and the frames were released


# --------------------------------------------------------------------------- late jobs, memory

def _noise(k: int) -> np.ndarray:
    rng = np.random.default_rng(k)
    return rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)


def test_queued_job_keeps_its_frames_after_they_leave_the_rolling_buffer():
    cfg = config_from_dict({"sideways": {"rescan": True}, "rescan": {"buffer_s": 1.0, "memory_mb": 64}})
    sl = SecondLook(cfg, None, None, GalleryStore(gallery_of({})), None, sync=False)
    buf = sl.buffer
    for k in range(15):
        buf.add(_noise(k), k / 30, k)
    pinned = buf.pin_range(0.0, 0.5, set())
    from crabcam.secondlook import RescanJob

    job = RescanJob(0.0, 0.5, pinned, [], set(), {}, ["test"])
    sl.submit(job)                         # queued (no worker thread started): it waits
    for k in range(15, 150):               # 5 s later: the rolling buffer moved on
        buf.add(_noise(k), k / 30, k)
    assert all(f.ts > 3.0 for f in buf.between(-1, 99))            # history no longer has them
    assert len(job.frames) == 15 and all(not f.in_buffer for f in job.frames)
    assert all(f.image().shape == (240, 320, 3) for f in job.frames)   # still decodable
    assert sl.dropped == []


def test_memory_limit_drops_a_whole_job_and_records_it():
    one = len(cv2.imencode(".jpg", _noise(0), [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
    limit_mb = 40 * one / (1024 * 1024)    # room for about 40 frames, in total
    cfg = config_from_dict({"sideways": {"rescan": True},
                            "rescan": {"buffer_s": 1.0, "memory_mb": limit_mb}})
    sl = SecondLook(cfg, None, None, GalleryStore(gallery_of({})), None, sync=False)
    buf = sl.buffer
    from crabcam.secondlook import RescanJob

    for k in range(30):
        buf.add(_noise(k), k / 30, k)
    job = RescanJob(0.0, 1.0, buf.pin_range(0.0, 1.0, set()), [], set(), {}, ["test"])
    sl.submit(job)
    for k in range(30, 120):
        buf.add(_noise(k), k / 30, k)
        assert buf.total_bytes <= buf.limit_bytes                  # the shared limit holds
    # Holding the old job and a full 1 s history does not fit: the job was dropped, on record.
    assert len(sl.dropped) == 1
    assert sl.dropped[0]["start"] == 0.0 and "memory limit" in sl.dropped[0]["reason"]
    assert sl.stats()["queue"] == 0


def test_buffer_and_rescan_write_nothing_to_disk(models, synth, neighbour_clip, monkeypatch, tmp_path):
    """Frames live as JPEG bytes in memory: no image or video is written while buffering
    and rescanning."""
    detector, embedder = models
    clip, _ = neighbour_clip

    def refuse(*a, **k):
        raise AssertionError("nothing may be written to disk by the frame buffer or the rescan")

    from crabcam.capture import VideoFileReader

    frames = list(VideoFileReader(clip))[:45]
    monkeypatch.setattr(cv2, "imwrite", refuse)
    monkeypatch.setattr(cv2, "VideoWriter", refuse)
    before = {p for p in Path(synth["root"]).parent.rglob("*")}
    cfg = config_from_dict({"sideways": {"rescan": True, "zoom_crops": True}})
    sl = SecondLook(cfg, detector, embedder, GalleryStore(gallery_of({})), None, sync=True)
    for fr in frames:
        sl.add_frame_sync(fr.image, fr.ts, fr.index)
    from crabcam.secondlook import RescanJob

    job = RescanJob(0, 1.5, sl.buffer.pin_range(0, 1.5, set()), [], set(), {}, ["test"])
    rescan_job(job, detector, embedder, GalleryStore(gallery_of({})), cfg, search="full")
    after = {p for p in Path(synth["root"]).parent.rglob("*")}
    assert after == before
    assert sl.buffer.total_bytes <= sl.buffer.limit_bytes


# --------------------------------------------------------------------------- late check-in rows

def test_late_checkin_for_someone_present_keeps_one_row_also_after_restart(make_app, synth, data_dir):
    from fastapi.testclient import TestClient

    from crabcam.server import create_app

    app = make_app()
    client = TestClient(create_app(app, start_workers=False))
    r = client.post("/api/people", files={"file": ("a.jpg", synth["enroll"]["A"].read_bytes())},
                    data={"name": "Ada"})
    pid = r.json()["person_id"]
    r = client.post("/api/people", files={"file": ("b.jpg", synth["enroll"]["B"].read_bytes())},
                    data={"name": "Ben"})
    ben = r.json()["person_id"]
    from crabcam.engine import EngineEvent

    app.handle_events([EngineEvent("checkin", 1.0, 1, pid, "Ada", 0.8, 0.5)])   # live check-in
    first = app.book.rows()[0]
    late = JobOutcome("window", 0, 3, 3, [LateCheckin(pid, 0.7, 1.0, 2.0, None, "window")])
    msgs = app.handle_outcome(late)
    assert msgs[0]["type"] == "late_checkin" and msgs[0]["new_row"] is False
    rows = app.book.rows()
    assert len(rows) == 1 and rows[0]["method"] == "auto"           # only last_seen may change
    assert rows[0]["first_seen"] == first["first_seen"] and rows[0]["best_score"] == first["best_score"]
    # A late check-in for someone not yet present: a new row, method second_look, with the delay.
    msgs = app.handle_outcome(JobOutcome("end", 0, 3, 3, [LateCheckin(ben, 0.66, 1.0, 2.0, None, "end")]))
    assert msgs[0]["new_row"] is True
    ben_row = [r for r in app.book.rows() if r["person_id"] == ben][0]
    assert ben_row["method"] == "second_look" and ben_row["delay_s"] >= 0
    app.db.close()
    # Restart: same database, same day. Another late check-in for both: still one row each.
    app2 = make_app()
    msgs = app2.handle_outcome(JobOutcome("window", 0, 3, 3, [LateCheckin(pid, 0.7, 1.0, 2.0, None, "window"),
                                                              LateCheckin(ben, 0.7, 1.0, 2.0, None, "window")]))
    assert [m["new_row"] for m in msgs] == [False, False]
    assert app2.db.count_attendance() == 2


def test_old_database_gets_the_delay_column(data_dir):
    import sqlite3

    from crabcam.db import Database

    path = data_dir / "old.db"
    con = sqlite3.connect(str(path))
    con.executescript("""CREATE TABLE attendance (id INTEGER PRIMARY KEY, meeting_id INTEGER, person_id INTEGER,
        first_seen TEXT, last_seen TEXT, best_score REAL, thumbnail_path TEXT, method TEXT,
        flagged INTEGER DEFAULT 0, UNIQUE (meeting_id, person_id));""")
    con.close()
    db = Database(path, data_dir)
    cols = {r[1] for r in db.conn.execute("PRAGMA table_info(attendance)").fetchall()}
    assert "delay_s" in cols
    db.close()


# --------------------------------------------------------------------------- angled enrollment

def _upload(client, data: bytes, name: str = "", **form):
    fields = {"name": name, **{k: str(v) for k, v in form.items()}}
    return client.post("/api/people", files={"file": ("p.jpg", data, "image/jpeg")}, data=fields)


def _jpeg(img) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_angled_enrollment_leaves_frontal_only_people_unchanged(make_app, synth, data_dir):
    """Same photos with the switch on and off: a frontal-only person scores exactly the same.
    With it on, B's extra turned photo only adds a template (B's score = best of B's photos)."""
    from fastapi.testclient import TestClient

    from crabcam.server import create_app

    probe_img = cv2.imread(str(synth["enroll"]["A"]))
    turned_b = turn_patch(cv2.imread(str(synth["enroll"]["B"])), 0.35, "right")
    results = {}
    for on in (False, True):
        app = make_app(subdir=f"angled_{on}")       # two separate databases
        app.cfg.sideways.angled_enrollment = on
        client = TestClient(create_app(app, start_workers=False))
        ids = {n: _upload(client, synth["enroll"][n].read_bytes(), n).json()["person_id"] for n in ("A", "B")}
        if on:
            r = client.post(f"/api/people/{ids['B']}/photos", files={"file": ("t.jpg", _jpeg(turned_b))},
                            data={"angled": "true"})
            assert r.status_code == 200, r.text
        else:   # the switch off: the angled route refuses
            r = client.post(f"/api/people/{ids['B']}/photos", files={"file": ("t.jpg", _jpeg(turned_b))},
                            data={"angled": "true"})
            assert r.status_code >= 400
        det, emb = app.detector, app.embedder
        f = max(det.detect(probe_img), key=lambda f: f.area)
        from crabcam.models import align_face

        q = embed_with_mirror(emb, align_face(probe_img, f.kps))
        g = app.store.get()
        results[on] = (g.person_scores(q), g.num_templates, ids)
        # B's score is the max over B's photos (frontal and turned), never a sum or average.
        tf = max(det.detect(turned_b), key=lambda f: f.area)
        qb = embed_with_mirror(emb, align_face(turned_b, tf.kps))
        rows = [r for r in app.db.templates() if r["person_id"] == ids["B"]]
        assert g.person_scores(qb)[ids["B"]] == pytest.approx(max(float(r["vector"] @ qb) for r in rows), abs=1e-5)
        app.db.close()
    off, on_ = results[False], results[True]
    a_off, a_on = off[0][off[2]["A"]], on_[0][on_[2]["A"]]
    assert a_on == pytest.approx(a_off, abs=1e-6)                  # frontal-only A: identical
    assert on_[1] == off[1] + 1                                    # one extra template, B's


def test_angled_photo_that_looks_like_someone_else_is_refused(make_app, synth):
    from fastapi.testclient import TestClient

    from crabcam.server import create_app

    app = make_app()
    app.cfg.sideways.angled_enrollment = True
    client = TestClient(create_app(app, start_workers=False))
    ids = {n: _upload(client, synth["enroll"][n].read_bytes(), n).json()["person_id"] for n in ("A", "B")}
    before = app.store.get().num_templates
    r = client.post(f"/api/people/{ids['B']}/photos", files={"file": ("a.jpg", synth["enroll"]["A"].read_bytes())},
                    data={"angled": "true"})
    assert r.status_code >= 400 and "looks more like" in r.json()["message"]
    assert app.store.get().num_templates == before


def test_rescan_model_copy_with_fewer_threads_matches_the_live_models(models):
    """The live worker builds its own sessions (rescan.threads); same faces, same vectors."""
    from crabcam.models import load_models

    det, emb = models
    det2, emb2 = load_models(load_config(), threads=2)
    frame = _t1_frame()
    a = det.detect(frame, input_size=(1920, 1088))
    b = det2.detect(frame, input_size=(1920, 1088))
    assert len(a) == len(b) == 6
    assert det2.last_input_size == (1920, 1088)
    from crabcam.models import align_face

    for f, g in zip(sorted(a, key=lambda f: f.bbox[0]), sorted(b, key=lambda f: f.bbox[0])):
        assert np.abs(f.bbox - g.bbox).max() < 1.0
        e1 = emb.embed_aligned(align_face(frame, f.kps))
        e2 = emb2.embed_aligned(align_face(frame, g.kps))
        assert float(e1 @ e2) > 0.999
    # Zoom-crop sizes work on the dynamic-shape session too.
    assert det2.detect(frame[100:400, 300:700], input_size=(256, 256)) is not None
