"""REST API: manual attendance fixes, CSV export, people management, duplicate
check, several faces / no face, and the human-confirmed Review actions."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from crabcam.server import create_app


def client_for(app) -> TestClient:
    return TestClient(create_app(app, start_workers=False))


def jpeg(img) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


def enroll(client, path, name):
    r = client.post("/api/people", files={"file": ("p.jpg", path.read_bytes())}, data={"name": name})
    assert r.status_code == 200, r.text
    return r.json()["person_id"]


def test_no_face_gives_clear_error(make_app):
    client = client_for(make_app())
    blank = np.full((400, 300, 3), 200, np.uint8)
    r = client.post("/api/people", files={"file": ("b.jpg", jpeg(blank))}, data={"name": "Nobody"})
    assert r.status_code == 422
    assert r.json()["error"] == "no_face" and "No face found" in r.json()["message"]


def test_not_an_image_gives_clear_error(make_app):
    client = client_for(make_app())
    r = client.post("/api/people", files={"file": ("x.jpg", b"definitely not a photo")}, data={"name": "X"})
    assert r.status_code == 422 and r.json()["error"] == "not_an_image"


def test_missing_name_is_rejected(make_app, synth):
    client = client_for(make_app())
    r = client.post("/api/people", files={"file": ("p.jpg", synth["enroll"]["A"].read_bytes())},
                    data={"name": "  "})
    assert r.status_code == 422 and r.json()["error"] == "no_name"


def test_several_faces_return_boxes_and_default_to_largest(make_app):
    import insightface.data

    group = insightface.data.get_image("t1")
    client = client_for(make_app())
    r = client.post("/api/analyze", files={"file": ("t1.jpg", jpeg(group))})
    body = r.json()
    assert r.status_code == 200 and len(body["faces"]) == 6
    areas = [(f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]) for f in body["faces"]]
    assert body["default_index"] == int(np.argmax(areas))
    # Enroll the face the user picked (not the default) and check that one was used.
    pick = (body["default_index"] + 1) % 6
    r = client.post("/api/people", files={"file": ("t1.jpg", jpeg(group))},
                    data={"name": "Picked", "face_index": str(pick)})
    assert r.status_code == 200 and r.json()["face_index"] == pick


def test_duplicate_is_detected_and_can_be_added_as_another_photo(make_app, synth):
    app = make_app()
    client = client_for(app)
    pid = enroll(client, synth["enroll"]["A"], "Ada")
    r = client.post("/api/people", files={"file": ("p.jpg", synth["enroll"]["A"].read_bytes())},
                    data={"name": "Ada again"})
    assert r.status_code == 409
    dup = r.json()["duplicate"]
    assert dup["person_id"] == pid and dup["score"] > 0.9
    # The user chooses "Add photo to Ada".
    r = client.post("/api/people", files={"file": ("p.jpg", synth["enroll"]["A"].read_bytes())},
                    data={"add_to_person": str(pid)})
    assert r.status_code == 200
    people = client.get("/api/people").json()
    assert len(people) == 1 and people[0]["n_templates"] == 2
    assert app.store.get().num_people == 1 and app.store.get().num_templates == 2


def test_manual_mark_remove_reassign_and_csv(make_app, synth):
    app = make_app()
    client = client_for(app)
    ada = enroll(client, synth["enroll"]["A"], "Ada")
    ben = enroll(client, synth["enroll"]["B"], "Ben")

    assert client.post(f"/api/attendance/{ada}").json()["new_row"] is True
    assert client.post(f"/api/attendance/{ada}").json()["new_row"] is False   # still one row
    rows = client.get("/api/attendance").json()["rows"]
    assert [(r["name"], r["method"]) for r in rows] == [("Ada", "manual")]

    # Wrong name: move the row from Ada to Ben.
    r = client.post(f"/api/attendance/{ada}/reassign", json={"to_person_id": ben})
    assert r.status_code == 200
    assert [r["name"] for r in client.get("/api/attendance").json()["rows"]] == ["Ben"]

    csv_text = client.get("/api/attendance.csv").text
    lines = csv_text.strip().splitlines()
    assert lines[0].startswith("date,name,first_seen") and len(lines) == 2 and ",Ben," in lines[1]

    assert client.delete(f"/api/attendance/{ben}").status_code == 200
    assert client.get("/api/attendance").json()["rows"] == []


def test_rename_and_delete_person_update_gallery(make_app, synth):
    app = make_app()
    client = client_for(app)
    ada = enroll(client, synth["enroll"]["A"], "Ada")
    assert client.patch(f"/api/people/{ada}", json={"name": "Ada L."}).status_code == 200
    assert app.store.get().names[ada] == "Ada L."
    client.post(f"/api/attendance/{ada}")
    assert client.delete(f"/api/people/{ada}").status_code == 200
    assert app.store.get().num_people == 0
    assert client.get("/api/people").json() == []
    assert app.db.count_attendance() == 0
    # Their crop files are deleted too (privacy: a delete button that really deletes).
    assert not list((app.cfg.data_dir / "crops" / "templates").glob("*"))


def test_review_add_crop_only_on_explicit_request(make_app, synth):
    app = make_app()
    client = client_for(app)
    ada = enroll(client, synth["enroll"]["A"], "Ada")
    crop = cv2.resize(synth["patches"]["A"], (112, 112))
    sid = app.db.add_sighting(app.book.today(), "unknown", 7, None, 0.3, crop, None, "test")
    assert app.store.get().num_templates == 1
    listed = client.get("/api/sightings").json()
    assert [s["id"] for s in listed] == [sid]
    # Only the explicit click adds a template.
    r = client.post(f"/api/sightings/{sid}/add-to-person", json={"person_id": ada})
    assert r.status_code == 200
    assert app.store.get().num_templates == 2
    assert client.get("/api/sightings").json() == []        # resolved
    assert app.db.count_attendance() == 0                   # and it wrote no attendance


def test_review_enroll_new_person_from_crop(make_app, synth):
    app = make_app()
    client = client_for(app)
    crop = cv2.resize(synth["patches"]["E"], (112, 112))
    sid = app.db.add_sighting(app.book.today(), "unknown", 3, None, 0.1, crop, None, "test")
    r = client.post(f"/api/sightings/{sid}/enroll", json={"name": "Eve"})
    assert r.status_code == 200
    assert app.store.get().names[r.json()["person_id"]] == "Eve"


def test_dismissing_a_sighting_deletes_the_face_crop(make_app, synth):
    app = make_app()
    client = client_for(app)
    crop = cv2.resize(synth["patches"]["E"], (112, 112))
    sid = app.db.add_sighting(app.book.today(), "unknown", 3, None, 0.1, crop, np.ones(512), "test")
    path = app.db.abs_path(app.db.get_sighting(sid)["crop_path"])
    assert path.exists()
    assert client.post(f"/api/sightings/{sid}/dismiss").status_code == 200
    assert not path.exists()
    s = app.db.get_sighting(sid)
    assert s["resolved"] == 1 and s["crop_path"] is None and s["embedding"] is None


def test_enroll_from_camera_snapshot_writes_no_attendance(make_app, synth):
    from crabcam.capture import Frame

    class StubGrabber:  # the "camera" currently shows A
        def latest(self):
            return Frame(cv2.imread(str(synth["enroll"]["A"])), 1.0, 1)

    app = make_app()
    client = client_for(app)
    assert client.post("/api/people/from-camera", json={"name": "Ada"}).json()["error"] == "no_frame"
    app.grabber = StubGrabber()
    r = client.post("/api/people/from-camera", json={"name": "Ada"})
    assert r.status_code == 200, r.text
    assert app.db.templates()[0]["source"] == "camera"
    assert app.db.count_attendance() == 0
    assert client.post("/api/people/from-camera", json={"name": "Ada 2"}).status_code == 409


def test_media_route_refuses_paths_outside_crops(make_app):
    client = client_for(make_app())
    assert client.get("/media/../crabcam.db").status_code == 404
    assert client.get("/media/crabcam.db").status_code == 404


def test_status_and_index(make_app):
    client = client_for(make_app())
    s = client.get("/api/status").json()
    assert s["roster_size"] == 0 and s["rule"] == "R2" and s["recognizer"]
    r = client.get("/")
    assert r.status_code == 200 and "CrabCam" in r.text
    for asset in ("/static/app.js", "/static/style.css"):
        assert client.get(asset).status_code == 200
    # No CDN: the page loads nothing from other hosts.
    assert "http://" not in r.text.replace("http://www.w3.org", "") and "https://" not in r.text
