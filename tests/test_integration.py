"""Integration tests: the judge's workflow end to end with the real models.

    * an upload only enrolls (no attendance row)
    * an upload while the person is in view -> exactly one row, after confirmation
    * leave, return, restart -> still exactly one row
    * "Who is this?" writes nothing
    * EXIF-rotated and HEIC photos enroll correctly
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from crabcam.capture import VideoFileReader
from crabcam.engine import Engine
from crabcam.runtime import run_headless
from crabcam.server import create_app


def client_for(app) -> TestClient:
    return TestClient(create_app(app, start_workers=False))


def upload(client, path_or_bytes, name="", **form):
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else path_or_bytes.read_bytes()
    fields = {"name": name, **{k: str(v) for k, v in form.items()}}
    return client.post("/api/people", files={"file": ("photo.jpg", data, "image/jpeg")}, data=fields)


def table_counts(app) -> dict:
    q = lambda sql: app.db._query(sql)[0]["n"]  # noqa: E731
    return {t: q(f"SELECT COUNT(*) AS n FROM {t}")
            for t in ("people", "templates", "attendance", "sightings")}


# ------------------------------------------------------------------ enrollment only enrolls

PROFILES = ["baseline", "upgraded"]   # the judge's workflow must hold under both


@pytest.mark.parametrize("profile", PROFILES)
def test_upload_writes_no_attendance(make_app, synth, profile):
    app = make_app(profile=profile)
    client = client_for(app)
    r = upload(client, synth["enroll"]["A"], "Ada")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "Ada" and body["num_people"] == 1
    counts = table_counts(app)
    assert counts["people"] == 1 and counts["templates"] == 1
    assert counts["attendance"] == 0 and counts["sightings"] == 0
    assert app.store.get().num_people == 1          # gallery swapped in memory


def test_no_code_path_in_enroll_or_identify_writes_attendance(make_app, synth, monkeypatch):
    app = make_app()
    client = client_for(app)

    def boom(*a, **k):
        raise AssertionError("enrollment/identify must never write attendance")

    monkeypatch.setattr(app.db, "upsert_attendance", boom)
    monkeypatch.setattr(app.book, "record_checkin", boom)
    assert upload(client, synth["enroll"]["A"], "Ada").status_code == 200
    assert upload(client, synth["enroll"]["B"], "Ben").status_code == 200
    r = client.post("/api/identify", files={"file": ("x.jpg", synth["enroll"]["A"].read_bytes())})
    assert r.status_code == 200
    r = client.post("/api/analyze", files={"file": ("x.jpg", synth["enroll"]["A"].read_bytes())})
    assert r.status_code == 200


@pytest.mark.parametrize("profile", PROFILES)
def test_upload_while_in_view_gives_exactly_one_row_after_confirmation(make_app, synth, models, profile):
    app = make_app(rule="R2", profile=profile)
    client = client_for(app)
    reader = VideoFileReader(synth["clip"])
    app.engine = Engine(app.cfg, *models, app.store, reader.fps)
    frames = list(reader)
    a_start = 0.5  # A stands in view from 0.5 s to 2.0 s (SHORT_PASSES)

    # A is in view, but nobody is enrolled yet: tracked, never checked in.
    for f in frames:
        if f.ts > a_start + 0.6:
            break
        app.handle_events(app.engine.process(f).events)
    assert app.engine.tracks, "A should be tracked"
    assert table_counts(app)["attendance"] == 0

    # The judge uploads A's photo. The upload itself writes nothing.
    assert upload(client, synth["enroll"]["A"], "Ada").status_code == 200
    assert table_counts(app)["attendance"] == 0

    # The next camera frames re-match A's recent embeddings and confirm under R2.
    checkins = []
    for f in frames:
        if f.ts <= a_start + 0.6:
            continue
        for m in app.handle_events(app.engine.process(f).events):
            if m["type"] == "checkin":
                checkins.append(m)
    assert checkins and checkins[0]["name"] == "Ada" and checkins[0]["new_row"] is True
    # Confirmed within half a second of the upload, still while A was standing there.
    assert checkins[0]["ts"] < a_start + 1.2
    # A walks past again later in the clip: confirmed again, but still one row.
    assert len(checkins) >= 2 and all(not c["new_row"] for c in checkins[1:])
    rows = app.book.rows()
    assert [r["name"] for r in rows] == ["Ada"]
    assert table_counts(app)["attendance"] == 1


@pytest.mark.parametrize("profile", PROFILES)
def test_leave_return_and_restart_keep_one_row(make_app, synth, models, data_dir, profile):
    app = make_app(profile=profile)
    client = client_for(app)
    assert upload(client, synth["enroll"]["A"], "Ada").status_code == 200
    app.db.close()

    seen = []
    first = run_headless(app.cfg, str(synth["clip"]), seen.append, models=models)
    meeting = first.book.today()
    assert [r["name"] for r in first.book.rows()] == ["Ada"]
    assert len(seen) >= 2 and seen[0]["new_row"] and not any(m["new_row"] for m in seen[1:])
    first.db.close()

    # "Restart the app": a new process opens the same database the same day.
    seen2 = []
    second = run_headless(app.cfg, str(synth["clip"]), seen2.append, models=models)
    assert second.book.today() == meeting           # today's meeting reopened, not a new one
    assert seen2 and not any(m["new_row"] for m in seen2)
    assert [r["name"] for r in second.book.rows()] == ["Ada"]
    assert second.db.count_attendance() == 1
    # The visitor (E) never checked in either time.
    second.db.close()


@pytest.mark.parametrize("profile", PROFILES)
def test_who_is_this_writes_nothing(make_app, synth, profile):
    app = make_app(profile=profile)
    client = client_for(app)
    upload(client, synth["enroll"]["A"], "Ada")
    upload(client, synth["enroll"]["B"], "Ben")
    before = table_counts(app)
    version = app.store.get().version
    r = client.post("/api/identify", files={"file": ("a.jpg", synth["enroll"]["A"].read_bytes())})
    assert r.status_code == 200
    res = r.json()["results"]
    assert len(res) == 1 and res[0]["match"] == "Ada"
    r = client.post("/api/identify", files={"file": ("e.jpg", synth["enroll"]["E"].read_bytes())})
    assert r.json()["results"][0]["match"] is None            # a stranger is not recognized
    assert table_counts(app) == before
    assert app.store.get().version == version                 # gallery untouched


def test_who_is_this_with_empty_roster(make_app, synth):
    client = client_for(make_app())
    r = client.post("/api/identify", files={"file": ("a.jpg", synth["enroll"]["A"].read_bytes())})
    assert r.status_code == 200
    body = r.json()
    assert body["roster_size"] == 0 and body["results"][0]["reason"] == "empty_roster"


def test_gallery_is_reembedded_from_stored_crops_when_the_model_changes(make_app, synth):
    """Vectors from different models don't compare, so templates keep their aligned crop."""
    from crabcam.config import load_config
    from crabcam.enroll import load_gallery
    from crabcam.models import SFaceEmbedder

    app = make_app()
    client = client_for(app)
    upload(client, synth["enroll"]["A"], "Ada")
    upload(client, synth["enroll"]["B"], "Ben")
    sface = SFaceEmbedder(load_config())
    g = load_gallery(app.db, sface)                  # switch recognizer: ArcFace -> SFace
    assert g.model == "sface_2021dec" and g.matrix.shape == (2, 128)
    assert sorted(g.names.values()) == ["Ada", "Ben"]
    models = sorted({t["model"] for t in app.db.templates()})
    assert models == ["arcface_w600k_r50", "sface_2021dec"]   # originals kept
    assert len(load_gallery(app.db, sface).person_ids) == 2   # no duplicates on reload


# ------------------------------------------------------------------ photo formats

def _exif_rotated_jpeg(path) -> bytes:
    """Store the photo rotated 90 degrees, with EXIF orientation 6 saying 'rotate to view'.

    This is how many phones save portrait photos: pixels sideways, rotation in EXIF.
    """
    im = Image.open(path).convert("RGB")
    sideways = im.rotate(90, expand=True)          # pixels stored turned 90 degrees CCW
    exif = Image.Exif()
    exif[0x0112] = 6                               # viewer must rotate 90 degrees CW
    buf = io.BytesIO()
    sideways.save(buf, "JPEG", exif=exif.tobytes(), quality=92)
    return buf.getvalue()


def test_exif_rotated_upload_enrolls_upright(make_app, synth):
    from crabcam.enroll import decode_image

    data = _exif_rotated_jpeg(synth["enroll"]["A"])
    upright = Image.open(synth["enroll"]["A"])
    img = decode_image(data)
    assert (img.shape[1], img.shape[0]) == upright.size     # EXIF rotation applied

    app = make_app()
    client = client_for(app)
    r = upload(client, data, "Ada")
    assert r.status_code == 200, r.text
    # The rotated upload must match the same person as the upright photo.
    r = client.post("/api/identify", files={"file": ("a.jpg", synth["enroll"]["A"].read_bytes())})
    top = r.json()["results"][0]
    assert top["match"] == "Ada" and top["best"] > 0.8


def test_heic_upload_enrolls(make_app, synth):
    pillow_heif = pytest.importorskip("pillow_heif")
    im = Image.open(synth["enroll"]["A"]).convert("RGB")
    buf = io.BytesIO()
    try:
        heif = pillow_heif.from_pillow(im)
        heif.save(buf, quality=90)
    except Exception as exc:  # noqa: BLE001 - some builds can decode but not encode HEIC
        pytest.skip(f"this pillow-heif build cannot write HEIC for the test: {exc}")
    data = buf.getvalue()
    assert data[4:12] in (b"ftypheic", b"ftypmif1", b"ftypheix", b"ftypmsf1")  # it really is HEIF
    app = make_app()
    client = client_for(app)
    r = client.post("/api/people", files={"file": ("a.heic", data, "image/heic")}, data={"name": "Ada"})
    assert r.status_code == 200, r.text
    r = client.post("/api/identify", files={"file": ("a.jpg", synth["enroll"]["A"].read_bytes())})
    assert r.json()["results"][0]["match"] == "Ada"


def test_large_photo_is_shrunk(synth):
    from crabcam.enroll import MAX_SIDE, decode_image

    im = Image.open(synth["enroll"]["A"]).convert("RGB").resize((3000, 3750))
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    img = decode_image(buf.getvalue())
    assert max(img.shape[:2]) == MAX_SIDE
