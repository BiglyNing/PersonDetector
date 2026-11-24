# CLAUDE.md: standing instructions for AI assistants on CrabCam

CrabCam is a face-recognition attendance camera for the CrabBots FRC team.
The binding design is `docs/DESIGN.md`; the challenge text is `docs/CHALLENGE.pdf`.
If they conflict, the challenge wins, then the design, then any prompt; log the
conflict in `docs/DECISIONS.md`.

## Commands

```powershell
uv sync                                   # install pinned deps (uv.lock)
uv run crabcam                            # start camera + web UI, prints the URL
uv run crabcam --source data/clip.mp4     # same, replaying a video instead of a camera
uv run crabcam run --source X --headless  # no UI; prints check-ins as JSON lines
uv run crabcam enroll --name "Ada" photo.jpg   # enroll from the command line
uv run pytest                             # all tests (model tests download buffalo_l once)
uv run python scripts/check_models.py     # M1 model smoke test
uv run python scripts/camera_smoke.py     # webcam fps / exposure probe
uv run python scripts/make_synthetic.py   # build synthetic test clips into data/synthetic/
uv run python scripts/eval_clips.py --tune data/sessions/S1 --test data/sessions/S2
uv run python scripts/compare_models.py --tune data/sessions/S1 --test data/sessions/S2
uv run python scripts/bench.py            # ms per frame / per face on this machine
uv run python scripts/record_session.py --session data/sessions/S1 --people "A,B" --visitors "V1"
uv run python scripts/chokepoint_prep.py  # public-dataset proxy session (see docs/EVAL.md)
uv run python scripts/chokepoint_far.py   # "distant" ChokePoint variant (small faces, stand-in)
uv run python scripts/diagnose_passes.py --session data/sessions/S1   # A live / B end / C rescan per pass
uv run python scripts/eval_switches.py --session data/sessions/S1     # baseline vs each switch vs all
uv run python scripts/realtime_check.py --clip X --enroll DIR --profile upgraded   # real threads, timing
```

On this Windows machine uv lives in `C:\Users\Alex\.local\bin`; if `uv` is not
found, run `$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"` first.

## Architecture map (src/crabcam/)

| Module | Job |
| --- | --- |
| config.py | Dataclass settings loaded from config.yaml / config.example.yaml. All thresholds live here. |
| models.py | `Detector` / `Embedder` interfaces; SCRFD+ArcFace (InsightFace) and YuNet+SFace (OpenCV) backends; `align_face`; doorway ROI crop. |
| capture.py | Camera opener (MJPG), `LatestFrameGrabber` thread (keeps newest frame), `VideoFileReader` (deterministic). |
| quality.py | Face quality: size, Laplacian sharpness on the aligned crop, yaw from landmarks, detector score. |
| track.py | ByteTrack (Roboflow `trackers`) wrapper with an IoU-tracker fallback. |
| gallery.py | Immutable gallery snapshot (NumPy matrix) + copy-on-write `GalleryStore`. Per-person scores. |
| decide.py | `vote()`, `TrackEvidence`, confirmation rules R1/R2/R3, evidence reset. Pure, no I/O. |
| engine.py | Vision worker: detect -> track -> quality -> embed -> decide; emits events. Never touches the DB. `step()` also replays cached data. |
| runtime.py | `CrabCam`: wires DB, models, gallery, engine, capture + vision threads; turns events into attendance/sightings. `run_headless()`. |
| evaluation.py | Clip caching, replay through `Engine.step`, per-pass scoring, miss attribution, threshold tuning. |
| db.py | SQLite schema and queries (people, templates, meetings, attendance, sightings). |
| attendance.py | Meeting-of-today, check-in upsert, manual mark/remove/reassign, CSV export. |
| enroll.py | Image decode (EXIF, HEIC), face pick, quality warnings, mirror-averaged embedding, duplicate check, "Who is this?". |
| events.py | Thread-safe fan-out of engine events to WebSocket clients. |
| draw.py | Draws amber/green boxes and the debug overlay on preview frames. |
| server.py | FastAPI app: `/video` MJPEG, `/events` WebSocket, REST API, static UI. |
| cli.py | `crabcam` entry point. |
| synth.py | Synthetic test-video generator from InsightFace sample images (incl. the crossing set). |
| secondlook.py | Night 2: in-memory JPEG frame buffer, activity windows, rescan, decide-at-end jobs, worker. |
| diagnosis.py | Night 2: versions A/B/C per pass, clearest-crop check, frame-choice comparison. |
| web/ | Plain HTML/CSS/JS UI, no CDN, no build step. |

## Rules that must not be broken (each has a test in tests/)

1. **Embeddings, not training.** Pretrained detector + recognizer + per-person gallery. No training or fine-tuning.
2. **Per-person scores.** A person's score is the max over that person's templates; two photos of one person never compete.
3. **Voting rule.** Vote only if score >= `t_abs`; with 2+ people enrolled the top must lead the runner-up by `lead`. Empty roster: no decisions, no crash. One-person roster: threshold only, plus a second agreeing frame.
4. **Confirmation rules** R1 (one sharp frame, stricter threshold), R2 (two votes >= 0.3 s apart, none for anyone else between), R3 (pooled vector of >= 3 good frames). Default R2; chosen in config.
5. **Attendance only on confirmation.** UI shows amber provisional names, then green + toast on check-in.
6. **Evidence reset** on box overlap with another track, on re-acquisition after loss, and on a sharp embedding disagreement.
7. **One row per person per meeting.** `UNIQUE(meeting_id, person_id)` + upsert; meetings UNIQUE per date.
8. **Upload only enrolls.** Enrollment and "Who is this?" never write attendance. After enrollment, active tracks are re-matched, but check-ins still go through rules 3-5.
9. **No automatic gallery updates.** Only a human click on "Add this crop to <name>" in Review adds a template.
10. **Thresholds live in config.yaml**, never editable in the UI. The Live page debug overlay is read-only.
11. **`profile: baseline` is the default.** Every night-2 behaviour is behind a switch (`Config.on(name)`); late (second-look) check-ins use the same vote, confirmation and UNIQUE upsert. Buffered frames never touch the disk.

## Conventions

- **Faces stay in `data/`.** Face images, video, the database and model weights live only under `data/` and `models/` (both git-ignored). Never put them in `src/`, `tests/` or `docs/`. Tests write their fixtures under `data/_test/`.
- Everything is BGR (OpenCV order). The model wrappers handle any RGB conversion.
- Embeddings are L2-normalized float32; cosine similarity is a dot product.
- Timestamps are seconds: wall-clock for cameras, media time for video files.
- No cloud APIs, no images sent anywhere, no CDN in the UI.
- Clear, commented, conventional code: the author must be able to explain every line in an interview.
- Log decisions in `docs/DECISIONS.md`, what broke in `docs/DEVLOG.md`, measurements in `docs/EVAL.md`.
