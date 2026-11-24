# Dev log

Timestamped notes on what was tried, what broke and how it was fixed or worked
around, with the commands and numbers that prove it. Times are local (machine
clock), Friday 2026-11-20 unless stated. The overnight build was done by Claude
Code (Opus 5.5) unattended, from the prompt saved in docs/PROMPTS.md.

## 02:39 Start: empty machine

- Project folder held only `docs/DESIGN.md`. No Python, no `uv`, no `git`, no
  `ffmpeg` on PATH (`python --version` -> Microsoft Store stub; `py` missing).
- Installed uv 0.13.9 with the official installer (`irm https://astral.sh/uv/install.ps1 | iex`)
  into `C:\Users\Alex\.local\bin`. Then `uv python install 3.11 3.12` (CPython
  3.11.18 and 3.12.16 into uv's own cache). Project pinned to 3.11 (`.python-version`).
- `uv sync` installed the base deps; `uv add insightface` resolved **insightface 2.1**
  as a prebuilt wheel: no C++ compiler needed (the old 0.7.x sdist needed MSVC on
  Windows, which was my biggest install worry). `uv add trackers` -> trackers 2.7.0
  (pulls in supervision 0.32.0, which prints harmless FutureWarnings on import).

## 02:41 M1 models

- InsightFace 2.1's `FaceAnalysis(name, root, allowed_modules)` still exists; models
  download to `<root>/models/<pack>`. With `root=<project>` buffalo_l (282 MB zip)
  landed in `models/buffalo_l/` in ~4 s.
- Wrote my own `align_face()` (cv2.estimateAffinePartial2D onto the ArcFace
  5-point template) so both backends share one 112x112 crop, and call the
  detector and recognizer separately (detect every frame, embed only when chosen).
- `uv run python scripts/check_models.py`:
  ```
  models loaded in 6.3s: scrfd_10g + arcface_w600k_r50
  t1: 1280x886, 6 faces detected
  embedding norms: min 1.0000 max 1.0000
  face 0: mirror 0.972  best other 0.065  ok   ... face 5: mirror 0.945  best other 0.214  ok
  PASS
  ```
  A face vs its own mirror image scores 0.93-0.97; the best score against a
  different face is 0.21. Colour order is right (a swapped order would drop
  every self-score).
- Fallback YuNet + SFace (OpenCV Zoo) also verified: 6 faces in t1, max
  cross-person score 0.311. OpenCV prints a harmless
  `setPreferableTarget Targets are not supported by the new graph engine` warning.

## 02:43 M2 camera smoke test: no camera attached

- `uv run python scripts/camera_smoke.py --seconds 10 --timeout 45` ->
  `{"index": 0, "backend": "none", "error": "could not open camera"}`; index 1 the same.
- `Get-PnpDevice -Class Camera` lists one device, **Anker PowerConf C200, status Unknown**:
  Windows knows it but it is not plugged in. Nothing hung (the probe runs in a
  child process with a hard timeout, so a stuck driver can't stall anything).
- Worked around: everything runs from video files (`--source clip.mp4`) tonight.
  The fps / MJPG / exposure measurements are a human step for the morning
  (see MORNING_REPORT.md).

## 02:46-03:03 M3-M6: engine, storage, enrollment, server, UI

- Wrote the engine as detect -> track -> quality -> embed -> vote -> confirm, with the
  decision step (`Engine.step`) separable from detection so evaluation can replay cached
  detections/embeddings through the exact live rules.
- **Synthetic video.** Cut the six faces out of InsightFace's `t1` sample and animated them
  (standing, sideways with motion blur, approaching, two people crossing) over a plain
  background: `uv run python scripts/make_synthetic.py` -> `data/synthetic/standard.mp4`
  (21 s, 636 frames, 1280x720) + pass log. Roster A-D, visitors E, F.
- First engine run on it (R2, ArcFace): A standing checked in 0.43 s after the pass
  started; B sideways, C approaching, and A + C crossing all checked in; visitors E and F
  never did (best scores 0.22, 0.16). **D missed**: the fastest, blurriest walk-by (9 px
  blur, 90 px face) got one provisional vote, then every frame failed the blur gate. That's
  the kind of miss the S1 eval must attribute (crop/quality, not recognizer).
  Detection averaged 61 ms/frame on this CPU at det_size 640.
- **Bug 1 (test caught it):** R2 refused two votes at ts 0.4 and 0.7 because
  `0.7 - 0.4 = 0.29999999999999993 < 0.3`. Fixed with a 1 microsecond tolerance and a comment.
- **Bug 2 (my test was wrong):** the overlap-reset test slid two boxes 8 px/frame and they
  never met; fixed the test (20 px/frame), not the code.
- `uv run pytest` -> 32 passed (rules, engine resets, one-track-per-person, rematch).
- CLI check: `crabcam enroll` x4 then `crabcam run --source data/synthetic/standard.mp4 --headless`
  printed 5 JSON check-ins; the second passes of A and C came back `"new_row": false`
  (one row per person). Enrolling A's photo twice was refused as a duplicate (score 1.00).
- Server on the looping clip (`crabcam run --source ... --port 8765`): 30 fps in, ~13 fps
  processed (detect ~75 ms). Enrolled A through `POST /api/people` while running; it
  checked in on camera. Headless Edge screenshots of Live and Review pages look right.
- **UI risk found in the screenshot:** Review pre-selected the first person in "Add this
  crop to...", so one careless click would attach a stranger's face to someone. Now there is
  no default; the button stays disabled until a person is chosen.

## 03:05-03:20 M7 tests

- Integration tests use the real models, a short synthetic clip (A stands, visitor E
  stands, A walks past) and a fresh `data/_test/runs/<id>/` folder per test.
- Proven by tests (`uv run pytest`):
  - upload writes no attendance; a monkeypatch makes any attendance write raise during
    enroll / analyze / identify, and they all still succeed;
  - A in view and unknown -> judge uploads A -> 0 rows right after the upload -> the next
    camera frames re-match A's stored embeddings and R2 confirms -> exactly 1 row, while A
    is still standing there; A walks past again later -> still 1 row;
  - headless run, then a "restart" (new app, same database, same day) -> same meeting id,
    still 1 row, the visitor never checked in;
  - "Who is this?" leaves every table and the gallery version unchanged;
  - EXIF orientation 6 JPEG decodes upright and matches the upright photo; a real HEIC
    (written with pillow-heif) enrolls; a 3000x3750 photo is shrunk to 1600 px;
  - manual mark present / remove / reassign / CSV; duplicate -> 409 -> "add as another
    photo"; 6-face photo returns 6 boxes, default = largest, a picked face is honoured;
    no-face and not-an-image errors; delete removes crop files; `/media` refuses `..`.
  - live threads: app running on a looping clip, upload over HTTP, a `checkin` message
    arrives on the WebSocket about 1 s later. Without a camera the app still starts and
    the UI and enrollment work.
- **Failure:** the live test first failed on `capture_fps == 0`: fps was averaged over
  2 s windows and the check-in came after ~1 s. Shortened the window to 1 s, and the test
  now polls for up to 3 s instead of asserting instantly.

## 03:10-03:25 M8 evaluation tooling

- `src/crabcam/evaluation.py`: cache detections + quality measurements + embeddings per
  clip and detector configuration (pickle under `data/eval_cache/`), replay them through
  `Engine.step` (the live code), score per pass, attribute misses.
- **Design fix while writing it:** my first scoring pass looked at "all check-ins within
  each pass window", so a late check-in from the previous pass could count against the
  next person. Rewrote it to assign each check-in to exactly one pass first.
- Synthetic run (`eval_clips.py --tune data/synthetic --enroll data/synthetic/enroll_roster`):
  every rule reaches zero false check-ins; R2/R3 miss only D (the 9 px blur walk-by,
  attributed to "decision": one vote, never a second); R1 gets D too.
- `compare_models.py` on the same clip: both pairs reach zero false check-ins; YuNet+SFace
  caught D as well. My console filter (`-notmatch '\+ '`) hid the table rows because the
  pair names contain "+"; the script was fine.
- `bench.py` on this laptop (AMD Ryzen family 25 model 97, CPU only): SCRFD-10G 57 ms
  per 1080p frame at 640 px input, 17 ms at 320; ArcFace 23 ms per face; YuNet 28 ms
  full 1080p, 3.4 ms at 640; SFace 3.5 ms per face.
- `record_session.py` tested with scripted keys on the synthetic clip; `eval_clips.py`
  replayed its `.avi` + pass log. A partial pass log shows up as "check-ins outside any
  logged pass", now its own row in the summary so it isn't mistaken for wrong names.

## 03:20-03:30 Self-review fixes

- **Slow-laptop bug (found by re-reading engine.py, not by a test):** re-acquisition was
  time-only (unseen > 0.5 s), so at < 2 fps every frame would have reset every track and
  nothing would ever confirm. Now it also needs >= 2 missed processed frames. Added
  `test_slow_laptop_does_not_count_every_frame_as_reacquired`; updated the re-acquisition
  test to feed the empty frames a real camera would deliver.
- **Thread safety:** OpenCV's YuNet/SFace objects are not thread-safe, and enrollment
  (web worker thread) runs alongside the vision thread. Added a lock around each call.
  (InsightFace's SCRFD wrapper already locks its session pool; ONNX Runtime `run` is thread-safe.)
- **Privacy:** dismissing or resolving a Review item now deletes the stranger's crop file
  and vector, not just a flag. Test added.
- Added "Add from the camera" (snapshot enrollment) on the People page; test with a stub grabber.

## 03:30-03:45 ChokePoint proxy, and a scoring bug it exposed

- Downloaded ChokePoint (Zenodo 815657, CC BY-NC 4.0): `groundtruth.tar.xz` (0.5 MB) and one
  sequence, `P1E_S1.tar.xz` (385 MB: portal 1, entering, session 1, cameras C1-C3,
  2292 frames each, 800x600, 30 fps). Extracted with `tarfile(..., filter="data")`
  (untrusted archive) by `scripts/chokepoint_prep.py`, which writes one `.avi` + pass log
  per camera. 25 people: the first 16 by id enrolled, 9 visitors. Enrollment photo = the
  frame where the person's eyes are furthest apart on C1 (the README's most frontal
  camera), cropped around the face. So **C1 is optimistic** (its own frame is enrolled);
  C2 and C3 are the fairer proxy.
- First C1 run, frozen config (T_ABS 0.40, not tuned on this data): R2 and R3 16/16,
  0 false; R1 14/16 plus "2 wrong names outside any logged pass".
- **Those 2 were not wrong names.** A diagnostic replay printed every R1 check-in next to
  the person's ground-truth window: 0003 checked in at 7.33 s, window starts 7.37 s;
  0005 at 11.60 s, window starts 11.67 s. The detector sees the face a frame or two
  before the eye annotations begin, and R1 can fire on that first sharp frame. The
  scorer allowed 1 s of grace after a pass but none before. Fixed: a check-in within 1 s
  on either side of the named person's own pass counts for it (other people's passes
  still use [start, end + 1 s]). Test: `test_checkin_just_before_own_pass_starts_counts_for_it`.
  Lesson for S1: a hand-pressed pass start will lag the real arrival even more.
- Re-scored all three cameras with the fixed scorer, frozen config (T_ABS 0.40, nothing
  tuned on this data), roster 16, 9 visitors: R2 and R3 16/16 on every camera, 0 wrong
  names, 0 of 9 visitors; R1 16/16 on C1 and C2, 15/16 on C3 (person 0007's annotated pass
  is only 0.43 s; attributed to "decision"). Full table: docs/EVAL.md section 3.
- Score margins (quality-gated frames): genuine best-per-pass min 0.92 / 0.71 / 0.61 on
  C1 / C2 / C3; visitors' best never above 0.36; no genuine frame led the runner-up by
  less than 0.08. ChokePoint is easy for us (cooperative, frontal, same-day enrollment).
- `compare_models.py --tune-only _C2. --test-only _C3.`: both pairs 16/16, 0 false on C3;
  YuNet + SFace 5.9 + 3.8 ms vs SCRFD + ArcFace 67.8 + 31.0 ms on this CPU.
- **Finding about my own tuning rule:** "lowest threshold with zero false check-ins" chose
  T_ABS 0.28 on C2, below the best visitor score (0.355). Zero false check-ins there held
  only because R2 needs a second vote. Added "highest score any visitor frame reached" to
  every eval summary, and `eval_clips.py` now prints a warning when the tuned threshold
  is not above it. Recommendation in DECISIONS D19: freeze around visitor max + 0.05.

## 03:35-03:40 Wrap-up checks

- `uv run --with pyflakes python -m pyflakes src tests scripts`: 4 unused imports, fixed;
  clean after.
- Added `test_gallery_is_reembedded_from_stored_crops_when_the_model_changes`
  (ArcFace templates -> SFace gallery from stored crops, originals kept, no duplicates).
- `.gitignore`: stopped ignoring `config.yaml`; it will hold the thresholds frozen after S1.
- Full suite: `uv run pytest` -> **76 passed**, 0 failed, 0 skipped (~3 min on this laptop;
  the HEIC test really writes and reads a HEIC).
- Headless-Edge screenshots of People (with the new "Add from the camera" card) and
  Attendance look right. The Attendance page also showed restart behaviour for real:
  the row from the 03:02 server run was still one row after two later restarts,
  `last_seen` updated to 03:37.

## 03:40 Fallback path end to end, final state

- Webcam re-checked at 03:39: still "Anker PowerConf C200, status Unknown" (unplugged). M2 stays blocked.
- Whole app on the YuNet + SFace backend (`detector.backend: opencv`): `crabcam enroll` x4
  then `crabcam run --source data/synthetic/standard.mp4 --headless` -> A, B, C **and D**
  checked in, repeat passes `new_row: false`, visitors never. SFace scores run on a
  different scale (e.g. A 0.87 vs ArcFace 0.96; A in the crossing 0.52), so thresholds
  are per model: noted in `config.example.yaml`.
- Final: 76 tests pass; MORNING_REPORT.md, EVAL.md, DECISIONS.md (D1-D26) up to date.

## Nov 20, evening: camera plugged in (M2 unblocked)

- Windows now lists "Anker PowerConf C200, status OK". `scripts/camera_smoke.py`: DirectShow,
  MJPG, 1920x1080, **30.0 fps measured**; manual exposure accepted (-6 -> -8, still 30 fps);
  gain not settable (`gain_set: false`).
- **Bug:** the running app (started 17:12) showed `camera read failed`, 0 fps, while the smoke
  test could read the same camera. The camera had been (re)connected after the app opened it,
  and `LatestFrameGrabber` opened the device once and then retried `read()` on the dead
  handle forever.
- **Fix:** after 20 failed reads in a row (~1 s) the grabber releases the capture and reopens
  the camera, at most every 2 s, re-applying exposure/gain; the error clears on the next
  good frame. Checked on the C200: release the handle -> 0 fps -> back to 30 fps within
  a few seconds without a restart. `test_live.py` + `test_units.py` pass.
