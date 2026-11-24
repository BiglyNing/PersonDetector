"""FastAPI web server: the browser UI's only connection to CrabCam.

    GET  /                    the single-page UI (src/crabcam/web/)
    GET  /video               annotated live video as MJPEG
    WS   /events              check-ins, provisional names, debug overlay data
    GET  /api/status          camera, models, roster size, rule (read-only)
    POST /api/analyze         find faces in a photo (to let the user pick one)
    POST /api/people          enroll: photo + name           (never writes attendance)
    POST /api/identify        "Who is this?"                 (writes nothing)
    GET/PATCH/DELETE /api/people[/{id}], POST /api/people/{id}/photos
    GET  /api/attendance, POST/DELETE /api/attendance/{person_id},
    POST /api/attendance/{person_id}/reassign, GET /api/attendance.csv
    GET  /api/sightings, POST /api/sightings/{id}/add-to-person | /enroll | /dismiss
    GET  /media/{path}        face crops from data/crops (local only)
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .enroll import EnrollError
from .runtime import CrabCam

WEB_DIR = Path(__file__).parent / "web"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024


class ReassignBody(BaseModel):
    to_person_id: int


class PersonBody(BaseModel):
    person_id: int


class NameBody(BaseModel):
    name: str


class CameraEnrollBody(BaseModel):
    name: str = ""
    add_to_person: int | None = None
    allow_duplicate: bool = False


def _error(exc: EnrollError) -> JSONResponse:
    status = 409 if exc.code == "duplicate" else 422
    return JSONResponse({"error": exc.code, "message": exc.message, **exc.extra}, status_code=status)


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (30 MB max)")
    return data


def create_app(app_state: CrabCam, start_workers: bool = True) -> FastAPI:
    cc = app_state

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_workers:
            cc.start()
        yield
        if start_workers:
            cc.stop()

    api = FastAPI(title="CrabCam", lifespan=lifespan)
    api.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @api.middleware("http")
    async def revalidate_ui(request, call_next):
        # The browser must re-check the UI files on every load (cheap: ETag), or a tab that
        # opened an older CrabCam keeps running old JavaScript after an update (found on Nov 24).
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    # ------------------------------------------------------------- pages

    @api.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @api.get("/media/{path:path}", include_in_schema=False)
    def media(path: str):
        crops = (cc.cfg.data_dir / "crops").resolve()
        full = (cc.cfg.data_dir / path).resolve()
        if not full.is_relative_to(crops) or not full.is_file():  # no path tricks
            raise HTTPException(404)
        return FileResponse(full)

    # ------------------------------------------------------------- live

    @api.get("/video")
    def video():
        def frames():
            last, last_sent = -1, 0.0
            while True:
                jpeg = cc.preview_jpeg
                # Send each new frame; re-send the old one every 2 s so a closed
                # browser tab is noticed even when the video has stopped.
                if jpeg is not None and (cc.preview_seq != last or time.monotonic() - last_sent > 2):
                    last, last_sent = cc.preview_seq, time.monotonic()
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.03)
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @api.get("/api/snapshot.jpg")
    def snapshot():
        if cc.preview_jpeg is None:
            raise HTTPException(404, "no frame yet")
        return Response(cc.preview_jpeg, media_type="image/jpeg")

    @api.websocket("/events")
    async def events(ws: WebSocket):
        await ws.accept()
        q = cc.hub.subscribe()
        try:
            await ws.send_json({"type": "status", **cc.status()})
            while True:
                msg = await q.get()
                await ws.send_json(msg)
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            pass
        finally:
            cc.hub.unsubscribe(q)

    @api.get("/api/status")
    def status():
        return cc.status()

    # ------------------------------------------------------------- people

    @api.get("/api/people")
    def people():
        rows = cc.db.list_people()
        present = {r["person_id"] for r in cc.book.rows()}
        for r in rows:
            r["present"] = r["id"] in present
            r["photo_url"] = f"/media/{r['crop_path']}" if r.get("crop_path") else None
        return rows

    @api.post("/api/analyze")
    async def analyze(file: UploadFile = File(...)):
        data = await _read_upload(file)
        try:
            return await asyncio.to_thread(lambda: cc.enroller.analyze(data).to_json())
        except EnrollError as exc:
            return _error(exc)

    @api.post("/api/people")
    async def enroll(file: UploadFile = File(...), name: str = Form(""),
                     face_index: int | None = Form(None), add_to_person: int | None = Form(None),
                     allow_duplicate: bool = Form(False)):
        data = await _read_upload(file)
        try:
            result = await asyncio.to_thread(cc.enroller.enroll, data, name, face_index,
                                             add_to_person, allow_duplicate)
        except EnrollError as exc:
            return _error(exc)
        cc.hub.publish({"type": "enrolled", "person_id": result.person_id, "name": result.name})
        return asdict(result)

    @api.post("/api/people/from-camera")
    async def enroll_from_camera(body: CameraEnrollBody):
        """Enroll the largest face in the current camera frame. Same path as an upload."""
        frame = cc.grabber.latest() if cc.grabber else None
        if frame is None:
            return JSONResponse({"error": "no_frame", "message": "No camera frame yet."}, status_code=422)
        data = cv2.imencode(".png", frame.image)[1].tobytes()   # lossless, full resolution
        try:
            result = await asyncio.to_thread(cc.enroller.enroll, data, body.name, None,
                                             body.add_to_person, body.allow_duplicate, "camera")
        except EnrollError as exc:
            return _error(exc)
        cc.hub.publish({"type": "enrolled", "person_id": result.person_id, "name": result.name})
        return asdict(result)

    @api.post("/api/people/{person_id}/photos")
    async def add_photo(person_id: int, file: UploadFile = File(...),
                        face_index: int | None = Form(None), angled: bool = Form(False)):
        """Another photo of an existing person; ``angled`` = a turned-head photo (switch)."""
        data = await _read_upload(file)
        try:
            result = await asyncio.to_thread(cc.enroller.enroll, data, None, face_index, person_id,
                                             False, "upload", angled)
        except EnrollError as exc:
            return _error(exc)
        return asdict(result)

    @api.patch("/api/people/{person_id}")
    def rename(person_id: int, body: NameBody):
        try:
            cc.enroller.rename_person(person_id, body.name)
        except EnrollError as exc:
            return _error(exc)
        return {"ok": True}

    @api.delete("/api/people/{person_id}")
    def delete_person(person_id: int):
        cc.enroller.delete_person(person_id)
        return {"ok": True}

    @api.post("/api/identify")
    async def identify(file: UploadFile = File(...)):
        data = await _read_upload(file)
        try:
            return await asyncio.to_thread(cc.enroller.identify, data)
        except EnrollError as exc:
            return _error(exc)

    # --------------------------------------------------------- attendance

    @api.get("/api/attendance")
    def attendance(meeting_id: int | None = None):
        mid = meeting_id or cc.book.today()
        rows = cc.book.rows(mid)
        for r in rows:
            r["thumbnail_url"] = f"/media/{r['thumbnail_path']}" if r.get("thumbnail_path") else None
        return {"meeting_id": mid, "meetings": cc.db.list_meetings(), "rows": rows}

    @api.post("/api/attendance/{person_id}")
    def mark_present(person_id: int):
        if cc.db.get_person(person_id) is None:
            raise HTTPException(404, "no such person")
        new = cc.book.mark_present(person_id)
        return {"ok": True, "new_row": new}

    @api.delete("/api/attendance/{person_id}")
    def remove(person_id: int, meeting_id: int | None = None):
        cc.book.remove(person_id, meeting_id)
        return {"ok": True}

    @api.post("/api/attendance/{person_id}/reassign")
    def reassign(person_id: int, body: ReassignBody, meeting_id: int | None = None):
        try:
            cc.book.reassign(person_id, body.to_person_id, meeting_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"ok": True}

    @api.get("/api/attendance.csv")
    def export_csv(meeting_id: int | None = None):
        mid = meeting_id or cc.book.today()
        date = next((m["date"] for m in cc.db.list_meetings() if m["id"] == mid), "meeting")
        return Response(cc.book.export_csv(mid), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="attendance-{date}.csv"'})

    # ------------------------------------------------------------- review

    @api.get("/api/sightings")
    def sightings():
        rows = cc.db.sightings(unresolved_only=True)
        for r in rows:
            r["crop_url"] = f"/media/{r['crop_path']}" if r.get("crop_path") else None
        return rows

    def _sighting_crop(sighting_id: int):
        s = cc.db.get_sighting(sighting_id)
        if s is None or not s.get("crop_path"):
            raise HTTPException(404, "no such sighting or it has no crop")
        crop = cv2.imread(str(cc.db.abs_path(s["crop_path"])))
        if crop is None:
            raise HTTPException(404, "crop file missing")
        return s, crop

    @api.post("/api/sightings/{sighting_id}/add-to-person")
    def add_crop_to_person(sighting_id: int, body: PersonBody):
        """The human-confirmed "Add this crop to <name>". Never automatic."""
        _, crop = _sighting_crop(sighting_id)
        try:
            cc.enroller.add_crop(body.person_id, crop, source="review")
        except EnrollError as exc:
            return _error(exc)
        cc.db.resolve_sighting(sighting_id)
        return {"ok": True}

    @api.post("/api/sightings/{sighting_id}/enroll")
    def enroll_from_sighting(sighting_id: int, body: NameBody):
        if not body.name.strip():
            raise HTTPException(422, "name required")
        _, crop = _sighting_crop(sighting_id)
        pid = cc.db.add_person(body.name)
        cc.enroller.add_crop(pid, crop, source="review")
        cc.db.resolve_sighting(sighting_id)
        return {"ok": True, "person_id": pid}

    @api.post("/api/sightings/{sighting_id}/dismiss")
    def dismiss(sighting_id: int):
        cc.db.resolve_sighting(sighting_id)
        return {"ok": True}

    return api
