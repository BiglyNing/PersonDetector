# Code tour: follow one face from the camera to the attendance row

A reading order for `src/crabcam/`, so you can explain every line. Each step
names the function to open. Roughly 2 hours of careful reading.

## 1. The rules first (no camera, no models): `decide.py`, `gallery.py`

- `gallery.Gallery.person_scores(q)`: one matrix multiply, then the best score per
  person. This is "two photos of Alex never compete".
- `decide.decide_from_scores()`: the voting rule from the design, line for line:
  empty roster -> no decision; below `t_abs` -> no; with 2+ people, lead below `lead` -> no.
- `decide.TrackEvidence`: a track's recent embedded frames (`Observation`s) since its last
  reset; `pooled_vector()` is the quality-weighted mean of the best 5; `disagrees()`
  compares a new embedding with the running mean.
- `decide.rule_r1/r2/r3` and `confirm()`: the three confirmation rules, plus the
  one-person-roster safeguard (a second agreeing frame).
- `decide.rematch()`: after an upload, re-vote stored embeddings against the new gallery
  and replay them through the same rule.
- `gallery.GalleryStore.update()`: copy-on-write swap under a lock.
- Tests that pin all of this down: `tests/test_decide.py`.

## 2. One frame through the engine: `engine.py`

`Engine.process(frame)` = detect, then `Engine.step()`:

1. If the gallery version changed (someone enrolled), `_on_gallery_change()` re-matches
   every unconfirmed track.
2. `tracker.update()` (ByteTrack) gives track IDs; a track seen again after a gap is
   "re-acquired" and reset.
3. Any two overlapping boxes: both tracks reset (they may have swapped people).
4. For each track: quality gate (`quality.assess`), `_should_embed()` decides whether this
   frame is worth the recognizer, `embedding()`, embedding-jump reset, a vote, then
   `confirm()`. A confirmation goes through `_confirm()` (one track per person) and
   emits a `checkin` event.
5. Tracks unseen for 1.5 s end, with a `track_end` event (for the Review page).

The engine never touches the database: it returns events. Tests: `tests/test_engine.py`.

## 3. Where pixels come from and go: `models.py`, `quality.py`, `track.py`, `capture.py`

- `models.align_face()`: the 5-landmark similarity warp to 112x112 (shared by both model pairs).
- `models.RoiDetector`: the doorway crop, taken at full resolution before the detector downscales.
- `InsightFaceDetector/Embedder` (SCRFD + ArcFace) and `YuNetDetector`/`SFaceEmbedder`; `load_models()` falls back to the second pair.
- `quality.estimate_yaw()`: nose offset along the eye line, divided by eye distance -> angle.
- `capture.LatestFrameGrabber`: the thread that keeps only the newest frame.

## 4. From events to records: `runtime.py`, `attendance.py`, `db.py`

- `runtime.CrabCam._vision_loop()`: newest frame -> `engine.process` -> `handle_events` -> preview JPEG.
- `runtime.CrabCam.handle_events()`: the **only** place a `checkin` becomes a row,
  via `attendance.AttendanceBook.record_checkin()`.
- `db.Database.upsert_attendance()`: `INSERT ... ON CONFLICT(meeting_id, person_id) DO UPDATE`.
  `meeting_for()` uses `INSERT OR IGNORE` on the UNIQUE date.

## 5. The upload: `enroll.py`

`decode_image()` (EXIF, HEIC, resize) -> `Enroller.analyze()` (faces + warnings) ->
`Enroller.enroll()` (mirror-averaged embedding, duplicate check, save, gallery swap).
`identify()` is the same up to the embedding, then only reads. Nothing here imports
`attendance`.

## 6. The web layer: `server.py`, `events.py`, `web/`

- `server.create_app()`: thin routes over `CrabCam`; uploads run in a worker thread.
- `events.EventHub`: hands messages from the vision thread to the asyncio loop with
  `call_soon_threadsafe`.
- `web/app.js`: one file, sections per page; `setupUploader()` is the enroll/identify widget.

## 7. Measuring: `evaluation.py` and `scripts/`

`cache_clip()` -> `replay()` (calls `Engine.step` with cached faces: same rules as live)
-> `score()` (assign each check-in to one pass) -> `summarize()` -> `tune_rule()`.
