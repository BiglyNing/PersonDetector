"""The real live path: capture thread + vision thread + WebSocket, on a video file.

This is the judge's demo in miniature: the app runs, a photo is uploaded over
HTTP, and a "checkin" event arrives on the WebSocket once the camera (here, a
looping video) confirms the person.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from crabcam.server import create_app


@pytest.mark.parametrize("profile", ["baseline", "upgraded"])
def test_upload_while_running_then_checkin_arrives_on_websocket(make_app, synth, profile):
    app = make_app(source=str(synth["clip"]), profile=profile)
    with TestClient(create_app(app, start_workers=True)) as client:   # starts the threads
        with client.websocket_connect("/events") as ws:
            assert ws.receive_json()["type"] == "status"
            r = client.post("/api/people", files={"file": ("a.jpg", synth["enroll"]["A"].read_bytes())},
                            data={"name": "Ada"})
            assert r.status_code == 200
            got, deadline = [], time.monotonic() + 30
            while time.monotonic() < deadline:
                msg = ws.receive_json()          # "tracks" arrives ~5 times a second
                got.append(msg["type"])
                if msg["type"] == "checkin":
                    assert msg["name"] == "Ada" and msg["new_row"] is True
                    break
            assert "checkin" in got, f"no check-in within 30 s; saw {set(got)}"
            assert "tracks" in got
        status = client.get("/api/status").json()
        assert status["present"] == 1 and status["source_kind"] == "video"
        # Step 0, checked through the running app: the tensor the live detector really
        # received. The test clip is 960x540: square 640x640, or frame-shaped 640x384.
        assert status["profile"] == profile
        shaped = app.cfg.on("frame_shaped_input")
        assert status["detector_input"] == ([640, 384] if shaped else [640, 640])
        assert status["switches"]["frame_shaped_input"] == shaped
        deadline = time.monotonic() + 3          # fps is measured over 1 s windows
        while status["capture_fps"] == 0 and time.monotonic() < deadline:
            time.sleep(0.2)
            status = client.get("/api/status").json()
        assert status["capture_fps"] > 0
        r = client.get("/api/snapshot.jpg")
        assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"   # a JPEG


def test_app_starts_without_a_camera(make_app):
    app = make_app(source="7")   # no camera 7 on any test machine
    with TestClient(create_app(app, start_workers=True)) as client:
        s = client.get("/api/status").json()
        assert s["camera_error"]
        # The UI still works: enrollment and pages respond.
        assert client.get("/").status_code == 200
        assert client.get("/api/people").json() == []
