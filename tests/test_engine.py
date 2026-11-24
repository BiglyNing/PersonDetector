"""Engine-level rules with fake faces and embeddings (no models needed):
evidence reset triggers, one track per person, check-in only on confirmation,
re-matching after an upload, and empty-roster safety."""

from crabcam.engine import CONFIRMED, PROVISIONAL, Engine
from crabcam.gallery import Gallery, GalleryStore
from helpers import FakeFrameFaces, basis, face_at, gallery_of, make_config, query

FPS = 10  # frames 0.1 s apart


def make_engine(gallery, **decision):
    cfg = make_config(**decision)
    return Engine(cfg, None, None, GalleryStore(gallery))


def run(engine, frames):
    """frames: list of (ts, [(face, embedding), ...]); returns all events."""
    events = []
    for ts, items in frames:
        faces = [f for f, _ in items]
        result = engine.step(ts, faces, FakeFrameFaces([e for _, e in items]))
        events += result.events
    return events, result


def checkins(events):
    return [e for e in events if e.type == "checkin"]


def test_empty_roster_runs_and_never_checks_in():
    eng = make_engine(Gallery.empty(dim=512))
    events, result = run(eng, [(i / FPS, [(face_at(100), query({0: 0.9}))]) for i in range(20)])
    assert checkins(events) == []
    assert result.tracks[0].status == "scanning"


def test_standing_person_checks_in_once_after_confirmation():
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    events, result = run(eng, [(i / FPS, [(face_at(100), query({0: 0.7}))]) for i in range(20)])
    ci = checkins(events)
    assert len(ci) == 1 and ci[0].person_id == 1
    assert ci[0].ts >= 0.3                       # R2 needed two votes 0.3 s apart
    assert result.tracks[0].status == CONFIRMED


def test_provisional_before_confirmation():
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    _, result = run(eng, [(0.0, [(face_at(100), query({0: 0.7}))])])
    assert result.tracks[0].status == PROVISIONAL and result.tracks[0].name == "P1"


def test_overlapping_boxes_reset_evidence():
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    frames = []
    for i in range(10):  # two faces slide into each other (boxes meet around i = 5)
        frames.append((i / FPS, [(face_at(100 + 20 * i), query({0: 0.7})),
                                 (face_at(400 - 20 * i), query({1: 0.7}))]))
    run(eng, frames)
    resets = [r for t in eng.tracks.values() for r in t.evidence.resets]
    assert "overlap" in resets


def test_reacquired_track_resets_evidence():
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    face = face_at(100)
    run(eng, [(0.0, [(face, query({0: 0.7}))]), (0.1, [(face, query({0: 0.7}))])])
    # Gone for 0.8 s (more than reacquire_gap_s = 0.5, less than track_lost_s = 1.5):
    # the camera keeps delivering frames, just without this face...
    run(eng, [(0.1 + k / FPS, []) for k in range(1, 8)])
    # ...then the face is back.
    run(eng, [(0.9, [(face, query({0: 0.7}))])])
    (t,) = eng.tracks.values()
    assert t.evidence.resets == ["reacquired"]
    assert len(t.evidence.observations) == 1     # only the vote after re-acquisition


def test_slow_laptop_does_not_count_every_frame_as_reacquired():
    # At under 2 fps every frame is > 0.5 s after the last, but the face never left.
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    events, result = run(eng, [(0.6 * i, [(face_at(100), query({0: 0.7}))]) for i in range(4)])
    (t,) = eng.tracks.values()
    assert t.evidence.resets == []
    assert len(checkins(events)) == 1


def test_embedding_jump_resets_evidence_and_blocks_mixed_confirmation():
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    face = face_at(100)
    frames = [(0.0, [(face, query({0: 0.9}))]), (0.15, [(face, query({0: 0.9}))]),
              # The same box suddenly carries a different face (an ID swap):
              (0.30, [(face, query({1: 0.9}))])]
    events, _ = run(eng, frames)
    (t,) = eng.tracks.values()
    assert "embedding_jump" in t.evidence.resets
    assert checkins(events) == []


def test_one_track_per_person():
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    frames = [(i / FPS, [(face_at(100), query({0: 0.7})), (face_at(600), query({0: 0.7}))])
              for i in range(10)]
    events, result = run(eng, frames)
    assert len(checkins(events)) == 1
    assert sorted(v.status for v in result.tracks) == ["confirmed", "conflict"]
    assert any(e.type == "conflict" for e in events)


def test_rematch_after_upload_confirms_person_in_view():
    store = GalleryStore(gallery_of({2: [1]}))
    eng = Engine(make_config(rule="R2"), None, None, store)
    face = face_at(100)
    events, _ = run(eng, [(i / FPS, [(face, query({0: 0.7}))]) for i in range(6)])
    assert checkins(events) == []                # unknown so far
    store.update(lambda g: g.with_template(1, "New", basis(0)))   # the upload
    events, result = run(eng, [(0.6, [(face, query({0: 0.7}))])])
    ci = checkins(events)
    assert len(ci) == 1 and ci[0].name == "New"


def test_lost_track_reports_unknown_for_review():
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    run(eng, [(i / FPS, [(face_at(100), query({5: 0.9}))]) for i in range(5)])
    events, _ = run(eng, [(3.0, [])])
    ends = [e for e in events if e.type == "track_end"]
    assert len(ends) == 1 and ends[0].status == "scanning" and ends[0].person_id is None


def test_bad_quality_frames_are_never_embedded():
    eng = make_engine(gallery_of({1: [0], 2: [1]}), rule="R2")
    ff = FakeFrameFaces([query({0: 0.9})], ok=False)
    for i in range(10):
        eng.step(i / FPS, [face_at(100)], ff)
    assert ff.embedded == 0
