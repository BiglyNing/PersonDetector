"""CrabCam runtime: wires the parts together and runs the two worker threads.

    capture thread  ->  newest frame  ->  vision thread  ->  engine events
                                                         ->  attendance (check-ins only)
                                                         ->  sightings (Review page)
                                                         ->  EventHub -> browsers
                                                         ->  annotated JPEG for /video

The web server (server.py) and the headless CLI (cli.py) both use this class,
so they share exactly one code path from a frame to an attendance row.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict

import cv2

from .attendance import AttendanceBook
from .capture import LatestFrameGrabber, VideoFileReader, is_camera_source
from .config import Config
from .db import Database
from .draw import draw_preview, placeholder_jpeg
from .engine import Engine, EngineEvent, FrameResult
from .enroll import Enroller, load_gallery
from .events import EventHub
from .gallery import GalleryStore
from .models import load_models
from .secondlook import JobOutcome, SecondLook

log = logging.getLogger(__name__)


class CrabCam:
    def __init__(self, cfg: Config, source: str | None = None, models=None):
        self.cfg = cfg
        self.source = str(source if source is not None else cfg.camera.source)
        self.db = Database(cfg.db_path, cfg.data_dir)
        self._shared_models = models is not None
        self.detector, self.embedder = models or load_models(cfg)
        self.store = GalleryStore(load_gallery(self.db, self.embedder))
        self.book = AttendanceBook(self.db)
        self.enroller = Enroller(cfg, self.detector, self.embedder, self.store, self.db)
        self.hub = EventHub()
        self.engine: Engine | None = None
        self.grabber: LatestFrameGrabber | None = None
        self.camera_error: str | None = None
        self.preview_jpeg: bytes = placeholder_jpeg("Starting video...")
        self.preview_seq = 0
        self.fps_processed = 0.0
        self.last_timings: dict = {}
        self.on_checkin = None          # optional callback(event dict), used by the headless CLI
        self.second_look: SecondLook | None = None   # decide-at-end / rescan (night-2 switches)
        self.late_checkins: list[dict] = []          # every late check-in message, for status/eval
        self._running = threading.Event()
        self._vision_thread: threading.Thread | None = None

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Open the camera/video and start the vision thread. Never raises on a bad camera."""
        c = self.cfg.camera
        try:
            # Opened now, started below: everything that must see the first frame
            # (the engine, the second look and its model copy) is ready before capture runs.
            self.grabber = LatestFrameGrabber(self.source, c.width, c.height, c.fourcc, c.fps,
                                              loop=c.loop_video, exposure=c.exposure,
                                              gain=c.gain)
            fps = self.grabber.video_fps
        except Exception as exc:  # noqa: BLE001 - the UI must still work without a camera
            self.camera_error = str(exc)
            log.error("video source %s unavailable: %s", self.source, exc)
            self.preview_jpeg = placeholder_jpeg(
                f"No video: {exc}\nEnrollment still works.\n"
                "Plug in a webcam, or run: uv run crabcam --source clip.mp4")
            self.preview_seq += 1
            fps = 30.0
        self.engine = Engine(self.cfg, self.detector, self.embedder, self.store, fps)
        self.second_look = self.make_second_look(sync=False)
        if self.second_look is not None:
            self.second_look.start()
            if self.grabber is not None and self.second_look.buffer is not None:
                self.grabber.on_frame = self.second_look.push_frame
        if self.grabber is not None:
            self.grabber.start()
        self._running.set()
        self._vision_thread = threading.Thread(target=self._vision_loop, name="vision", daemon=True)
        self._vision_thread.start()

    def make_second_look(self, sync: bool) -> SecondLook | None:
        """The second-look worker, if decide_at_end or rescan is on (else None).

        Live, it gets its own copy of the models with fewer ONNX threads
        (rescan.threads), so it cannot starve the live path. Tests and
        deterministic replays share the already-loaded models.
        """
        if not (self.cfg.on("decide_at_end") or self.cfg.on("rescan")):
            return None
        if sync or self._shared_models:
            det, emb = self.detector, self.embedder
        else:
            det, emb = load_models(self.cfg, threads=self.cfg.rescan.threads)

        def busy() -> int:
            # Read the vision thread's latest result (an immutable snapshot swapped in
            # atomically), never engine.tracks, which that thread is mutating.
            latest = self.engine.latest if self.engine else None
            return latest.active_unconfirmed if latest is not None else 0

        return SecondLook(self.cfg, det, emb, self.store, self.handle_outcome, sync=sync, live_busy=busy)

    def stop(self) -> None:
        self._running.clear()
        if self._vision_thread:
            self._vision_thread.join(timeout=3)
        if self.second_look is not None:
            self.second_look.stop()
        if self.grabber:
            self.grabber.stop()
        self.db.close()

    # --------------------------------------------------------- vision thread

    def _vision_loop(self) -> None:
        last_index, n, t_window, last_tracks_msg = -1, 0, time.monotonic(), 0.0
        while self._running.is_set():
            frame = self.grabber.latest() if self.grabber else None
            if frame is None or frame.index == last_index:
                if self.grabber and self.grabber.ended:
                    break
                time.sleep(0.005)
                continue
            last_index = frame.index
            try:
                result = self.engine.process(frame)
                self.handle_events(result.events)
                if self.second_look is not None:
                    self.second_look.observe(result)
                self._update_preview(frame.image, result)
            except Exception:  # noqa: BLE001 - one bad frame must not stop the camera mid-demo
                log.exception("vision step failed on frame %d", frame.index)
                continue
            n += 1
            now = time.monotonic()
            if now - t_window >= 1.0:
                self.fps_processed = n / (now - t_window)
                n, t_window = 0, now
            if now - last_tracks_msg >= 0.2:  # debug overlay at 5 Hz is plenty
                last_tracks_msg = now
                self.hub.publish(self.tracks_message(result))

    def _update_preview(self, image, result: FrameResult) -> None:
        roi = self.detector.roi_pixels(image.shape) if hasattr(self.detector, "roi_pixels") else None
        preview = draw_preview(image, result, self.cfg.server.preview_width, roi)
        ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.server.jpeg_quality])
        if ok:
            self.preview_jpeg = buf.tobytes()
            self.preview_seq += 1
        self.last_timings = result.timings_ms

    # ---------------------------------------------------------------- events

    def handle_events(self, events: list[EngineEvent]) -> list[dict]:
        """Turn engine events into records and UI messages. Returns the messages."""
        messages = []
        model = self.embedder.name
        for e in events:
            msg = {"type": e.type, "track_id": e.track_id, "person_id": e.person_id,
                   "name": e.name, "score": e.score, "ts": e.ts}
            if e.type == "checkin":
                # The ONLY automatic write to attendance: a confirmed check-in.
                msg["new_row"] = self.book.record_checkin(e)
                msg["first_seen_ts"] = e.first_seen_ts
            elif e.type == "disputed":
                self.book.flag_disputed(e)
                msg["candidate_id"] = e.candidate_id
                msg["candidate"] = self.store.get().names.get(e.candidate_id)
                self.db.add_sighting(self.book.today(), "disputed", e.track_id, e.candidate_id,
                                     e.score, e.crop, None, model)
            elif e.type == "conflict":
                self.db.add_sighting(self.book.today(), "conflict", e.track_id, e.person_id,
                                     e.score, e.crop, None, model)
            elif e.type == "track_end":
                kind = "confirmed" if e.status == "confirmed" else "unknown"
                msg["status"] = e.status
                self.db.add_sighting(self.book.today(), kind, e.track_id,
                                     e.person_id if kind == "confirmed" else None,
                                     e.score, e.crop, e.embedding, model)
            messages.append(msg)
            self.hub.publish(msg)
            if self.on_checkin and e.type == "checkin":
                self.on_checkin(msg)
        return messages

    def stream_ts(self) -> float | None:
        """Timestamp of the newest captured frame (same clock as track timestamps)."""
        frame = self.grabber.latest() if self.grabber else None
        if frame is None:
            return None
        if self.grabber.ended_at is not None:
            # A video file that ended: its clock keeps running in real time.
            return frame.ts + (time.monotonic() - self.grabber.ended_at)
        return frame.ts

    def handle_outcome(self, out: JobOutcome) -> list[dict]:
        """A second-look job finished: write its late check-ins (same UNIQUE upsert).

        Runs on the worker thread (live) or the caller's (sync replay). The delay
        is measured from when the person was last seen to now, on the stream clock;
        a sync replay uses queue time + processing time instead.
        """
        messages = []
        now_ts = self.stream_ts()
        names = self.store.get().names
        for c in out.checkins:
            if c.person_id not in names:
                continue        # deleted while the job waited
            done_ts = now_ts if now_ts is not None else out.queued_at + out.process_s
            delay = max(0.0, done_ts - c.last_ts)
            new = self.book.record_late_checkin(c.person_id, c.score, c.crop, delay)
            msg = {"type": "late_checkin", "person_id": c.person_id, "name": names[c.person_id],
                   "score": c.score, "delay_s": round(delay, 2), "new_row": new,
                   "source": "decide_at_end" if c.source == "end" else "rescan",
                   "ts": done_ts, "seen_ts": c.last_ts}
            messages.append(msg)
            self.late_checkins.append(msg)
            self.hub.publish(msg)
            if self.on_checkin:
                self.on_checkin(msg)
        if self.cfg.on("angled_enrollment"):
            # Walk-by faces the rescan could not name go to Review, where only a human
            # click ("Add this walk-by crop to <name>") can add one to the gallery (rule 9).
            for crop, best in out.unknown_crops:
                if crop is not None:
                    self.db.add_sighting(self.book.today(), "unknown", None, None, best, crop, None,
                                         self.embedder.name)
        return messages

    def tracks_message(self, result: FrameResult) -> dict:
        return {"type": "tracks", "ts": result.ts, "n_faces": result.n_faces,
                "tracks": [asdict(t) for t in result.tracks],
                "timings_ms": {k: round(v, 1) for k, v in result.timings_ms.items()},
                "fps": round(self.fps_processed, 1)}

    # ----------------------------------------------------------------- status

    def status(self) -> dict:
        g = self.store.get()
        d = self.cfg.decision
        cam_fps = self.grabber.measured_fps if self.grabber else 0.0
        return {
            "source": self.source,
            "source_kind": "camera" if is_camera_source(self.source) else "video",
            "camera_error": self.camera_error or (self.grabber.error if self.grabber else None),
            "capture_fps": round(cam_fps, 1),
            "processed_fps": round(self.fps_processed, 1),
            "timings_ms": {k: round(v, 1) for k, v in self.last_timings.items()},
            "detector": self.detector.name,
            "recognizer": self.embedder.name,
            "roster_size": g.num_people,
            "templates": g.num_templates,
            "rule": d.rule, "t_abs": d.t_abs, "lead": d.lead,
            "profile": self.cfg.profile,
            "switches": self.cfg.switches(),
            # Step 0 check: the (w, h) tensor the live detector really received last frame.
            "detector_input": list(self.engine.last_det_input) if self.engine and self.engine.last_det_input else None,
            "second_look": self.second_look.stats() if self.second_look else None,
            "meeting_id": self.book.today(),
            "present": self.db.count_attendance(self.book.today()),
        }


def run_headless(cfg: Config, source: str, emit, models=None, realtime: bool = False) -> CrabCam:
    """Process a video file (or camera) without the web UI.

    For a video file every frame is processed in order (deterministic, as fast
    as the CPU allows); ``emit`` is called with each check-in message.
    """
    app = CrabCam(cfg, source, models)
    if is_camera_source(source) or realtime:
        app.on_checkin = emit
        app.cfg.camera.loop_video = False
        app.start()
        try:
            while app._vision_thread.is_alive():
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        app.stop()
        return app
    reader = VideoFileReader(source)
    app.engine = Engine(cfg, app.detector, app.embedder, app.store, reader.fps)
    app.on_checkin = emit
    # Deterministic replay: second-look jobs run in this thread as soon as they are queued.
    app.second_look = app.make_second_look(sync=True)
    sl = app.second_look
    for frame in reader:
        if sl is not None:
            sl.add_frame_sync(frame.image, frame.ts, frame.index)
        result = app.engine.process(frame)
        app.handle_events(result.events)
        if sl is not None:
            sl.observe(result)
    # Flush: let remaining tracks end so their sightings (and end jobs) are recorded.
    if app.engine.tracks:
        last_ts = max(t.last_ts for t in app.engine.tracks.values())
        result = app.engine.step(last_ts + cfg.tracker.track_lost_s + 1, [], None)
        app.handle_events(result.events)
        if sl is not None:
            sl.observe(result)
    if sl is not None:
        sl.flush()
    return app
