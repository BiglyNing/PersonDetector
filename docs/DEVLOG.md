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

# Overnight session 2: sideways walk-bys (Tue 2026-11-24, unattended)

Goal from the prompt (saved in docs/PROMPTS.md): more correct check-ins for people
walking past sideways, zero wrong names, every change behind a switch, `profile: baseline`
stays the default. Times below are local machine time on Tue 2026-11-24.

## 00:30 Read-through (Section 1)

- Read docs/CHALLENGE.pdf, docs/DESIGN.md, MORNING_REPORT.md, DEVLOG, DECISIONS, EVAL,
  config.example.yaml and every module in src/crabcam/.
- `config.yaml` does **not** exist; the app runs from `config.example.yaml` (the loader
  falls back to it). Logged as D27.
- The prompt's Step 0 path `~/.insightface/models/buffalo_l/det_10g.onnx` does not exist:
  weights live in `models/buffalo_l/` (D9). Used that file instead.
- Baseline suite started: `uv run pytest -q` (result below).

## 00:32 Step 0: what input size does the detector really accept?

```
uv run python -c "import onnxruntime as ort; s=ort.InferenceSession('models/buffalo_l/det_10g.onnx'); print(s.get_inputs()[0].shape)"
[1, 3, '?', '?']
```

Height and width are **symbolic**, so larger and non-square inputs are legal. Read
InsightFace 2.1's `SCRFD._resolve_input_sizes`: it forces a size only when
`static_input_size` is set (fixed-shape models); otherwise a per-call
`input_size=(w, h)` is used as given. `_detect_candidates` letterboxes the frame into
that size with zero padding, so today's 640x640 input wastes 44% of its pixels on a
16:9 frame (the image fills 640x360). To be confirmed through the running app (below).

Baseline suite before any change: `uv run pytest -q -x` -> exit 0 (all pass).

Confirmed on the loaded model rather than trusting the ONNX header. InsightFace 2.1
derives its own `static_input_size` from the model file, separately from the session
shape, so I printed it and wrapped `SCRFD.forward` to record the tensor that really
reaches the network (scratch probe, 1920x1080 frame with InsightFace's `t1` sample
pasted in, median of 8 runs):

```
static_input_size None  input_size (640, 640)  session shape [1, 3, '?', '?']
requested (640, 640)   -> tensor 640x640    6 faces   73.6 ms
requested (640, 384)   -> tensor 640x384    6 faces   39.3 ms
requested (1280, 736)  -> tensor 1280x736   6 faces  154.9 ms
requested (1920, 1088) -> tensor 1920x1088  6 faces  334.4 ms
```

So: (1) frame-shaped input is real and nearly halves live detection cost (74 -> 39 ms)
with identical face scale; (2) full-resolution detail is available directly, at about
8.5x the cost of the frame-shaped live input. The rescan can therefore search native
resolution (`rescan.det_long_side: 0`) instead of tiling. Tiling and zoom-crop helpers
are still built (`models.tile_regions`, `models.detect_in_region`) because zoom crops
need them and because a fixed-shape detector would.

## 00:50-01:23 Building the switches, the second look and the diagnosis tool

- **Profile switch** (`config.py`): top-level `profile: baseline | upgraded` plus a
  `sideways:` section with one switch per change (`null` = follow the profile). Baseline
  stays the default; `Config.on(name)` is the only place a switch is resolved.
- **Detector interface** now takes `input_size` and `det_thresh` per call. InsightFace's
  `SCRFD.forward` is wrapped (per thread) to record the tensor it really receives;
  `/api/status` reports it as `detector_input`.
- **Bug caught by a test:** frame-shaped input was first decided when the models were
  *loaded*. The live threaded test, run under `profile: upgraded` with the session's shared
  models, reported `detector_input [640, 640]` where `[640, 384]` was expected. The engine
  now chooses the input size per frame from its own config (`models.live_input_size`).
- **Second look** (`secondlook.py`): JPEG frame buffer fed by a capture-thread hook (never
  blocks; an encoder thread does the work), activity windows with pinning, one shared memory
  limit, the rescan, decide-at-end jobs and a worker thread. Late check-ins go through the
  same `UNIQUE(meeting, person)` upsert with `method='second_look'` and `delay_s`
  (new column, added by a migration for old databases).
- **Policy gap found while writing the memory test:** trimming unpinned history to stay under
  the limit could evict the newest frames before the vision thread pinned them into the open
  window: a silent loss. The newest second of history is now never trimmed; past that, the
  only way to free memory is dropping a whole job, which is logged and reported.
- **Synthetic sideways clip** (`make_synthetic.py --only sideways`): 1920x1080, 17 passes,
  crossing left and right, glance vs sustained "profile" (a perspective warp of a frontal
  photo, NOT a real side view), faces down to 26 px, a fast blurry walker, visitors, and a
  neighbour walking beside someone.
- **Diagnosis tool, first run, and what was wrong with it.** First run took 12.8 min on the
  synthetic clip. Two problems in my own tool: (1) it reported C's misses as "detector" when
  C *had* found the faces and the quality gate rejected them; (2) the clearest-crop check only
  looked at gated crops, which hid the most interesting case. Fixed: C now reports found /
  gated / voted per track, and the clearest crop is taken from every detected face with a
  landmark fit under 8 px, saying whether the gate would accept it.
- **Rescan tracker bug (neighbour test caught it):** C (31-38 px, ~25 px/frame) became a
  string of one-frame tracks, so R2 never had two votes on one track although every frame
  voted C at 0.84-0.87. My centre-distance gate allowed 1.2 face widths regardless of the
  time gap; over the 2-frame find stride the face moves 1.6. Now the tolerance grows with the
  gap (up to walking speed, ~10 face widths/s, for a new track). After the fix: one track,
  63 detections, 13 past the gate, named C; A's 77 faces skipped per face.
- Tests: `tests/test_sideways.py` (new) all pass; judge workflow (`test_integration.py`,
  `test_live.py`) parametrized over both profiles, all pass.

## 01:25-01:34 Replay found two more problems before the measurements started

- **Trigger bug (visitor released without a rescan).** Smoke run of `eval_switches.py` on the
  short test clip: the `rescan` row had no jobs, although visitor E stands there unnamed.
  Instrumented the window tracker: one window, `triggers []`. E stands exactly where A stood
  0.8 s earlier; ByteTrack handed E A's track id; the engine reset the evidence correctly
  ("re-acquired"), but my trigger code treated every box of a track id that was ever
  confirmed as explained. Fixed by keying confirmation on track *segments* (id + reset count).
  After: `triggers ['unconfirmed_detection', 'unexplained_motion']`, rescanned, E stays unknown.
  This would have happened in a real doorway (people stop at the same spot).
- **The stand-in clip couldn't test the timing target.** The synthetic passes were 0.6 s
  apart, shorter than the window tail (1 s) + padding, so every pass merged into one long
  window, cut at `max_window_s`; a late name for an early pass would wait for the whole
  window. The target is for one person at a time, so the clip now has 2.5 s gaps
  (83 s total). Also lowered `max_window_s` 20 -> 12 s and the buffer's JPEG quality 90 -> 85:
  a 20 s window of real 1080p camera frames (~300 KB each) would pin ~180 MB on its own.
- Killed and restarted the measurement chain (`scripts/_night2_chain.ps1`), which runs every
  heavy job one at a time so cached detector timings are not inflated by other work. An
  earlier synthetic diagnosis that had overlapped the test suite was discarded for that reason.

## 01:34-01:51 Synthetic diagnosis, clean run (STAND-IN)

`uv run python scripts/diagnose_passes.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll`
(17 passes, 83 s, 1028 s to run; full table in docs/EVAL.md and `data/eval_results/diagnosis_sideways.md`).

| Pass type | n | A live | B end | C rescan | clearest crop recognizable | ...but gate rejects it |
| --- | --- | --- | --- | --- | --- | --- |
| standing | 1 | 1 | 1 | 1 | 1 | 0 |
| approaching | 1 | 1 | 1 | 1 | 1 | 0 |
| crossing_glance/right | 5 | 2 | 2 | 3 | 4 | 2 |
| crossing_glance/left | 3 | 1 | 1 | 1 | 2 | 2 |
| crossing_profile/right | 2 | 0 | 0 | 0 | 2 | 2 |
| crossing_profile/left | 2 | 0 | 0 | 0 | 2 | 2 |
| visitors (unknown) | 3 | 3 | 3 | 3 | - | - |

- **An earlier conclusion was wrong, and why.** The first run (00:58, contended) said "80 px
  crossings: A misses, B recovers: waiting for evidence is enough". In the clean run A names
  both. That first run cached detector times while the test suite ran in parallel; A's
  frame-dropping simulation uses those times, so it dropped far more frames than this laptop
  really would. Lesson kept: timing-driven simulations only from uncontended runs (the chain).
- Only C recovered a pass (#7, a 44-px walker the 640-px live detector never saw).
- 8 of 12 crossing passes end at the **quality gate**: the clearest aligned crop is
  recognizable (e.g. C 0.81, margin 0.74) but its box is under `min_face_px` 36. C uses the
  same gate, so it can't help. Synthetic face boxes are smaller than the pasted "face width"
  and the fake turn squeezes them further, so this may say more about the clip than the gate.
- 1 true recognition limit: #12, the 9-px-blur walker (clearest crop D 0.25).
- Frame choice: five frames spread in time beat the single most usable frame or the five
  most usable in 6 of 7 enrolled passes where it could be compared.
- No visitor named by A, B or C.

## 01:51-02:38 ChokePoint diagnoses (STAND-IN), one camera at a time

`uv run python scripts/diagnose_passes.py --session data/chokepoint/P1E_S1 --only _C2.` (and `_C3.`,
and `--session data/chokepoint/P1E_S1_far` for the distant variant; 7-16 min each).

| Clip (16 enrolled + 9 visitor passes, all "approaching") | A live | B end | C rescan | clearest crop recognizable | ...gate rejects it | visitors named |
| --- | --- | --- | --- | --- | --- | --- |
| P1E_S1 C2 (800x600) | 16 | 16 | 16 | 16 | 0 | 0 of 9 |
| P1E_S1 C3 (800x600) | 16 | 16 | 16 | 16 | 0 | 0 of 9 |
| distant C2 (frame x0.5 in 1080p) | 11 | 11 | 13 | 16 | 0 | 0 of 9 |
| distant C3 | 3 | 4 | 7 | 15 | 7 | 0 of 9 |

- Plain ChokePoint is easy (as on Nov 20): every version names everyone.
- Distant C2: all 5 live misses are "decision": votes for the right person, but R2's second
  agreeing vote 0.3 s later never comes, because only the last few frames of an approach pass
  the size gate. B re-decides on the same crops and gains nothing; C finds more gated frames
  (native-resolution detection + zoom landmarks) and recovers 2.
- Distant C3: C recovers 4 passes, B 1. Of the 9 passes nothing recovers, 7 are a
  recognizable face rejected by the gate (`small` / `blurry`), 2 are decision misses.
- Frame choice is data-dependent: on plain ChokePoint the five most usable frames win
  (C2 13 of 16, C3 9 of 16); on the distant variant and the synthetic clip five frames spread
  in time win (C2-far 10 of 15, C3-far 11 of 11, synthetic 6 of 7). Not settled: rerun on S1.

## 02:38-02:55 First switch evaluation: the rescan recovered nothing and the queue never drained

`uv run python scripts/eval_switches.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll --name synthetic`
(first run, discarded): every switch alone and all together gave the same counts as baseline
(no recovery, no breakage, no wrong names), but the rescan's simulated queue peaked at 3-10
jobs with a longest drain of 106-147 s. That fails "the queue drains between arrivals", and
it contradicted the diagnosis, where C had named pass 7. Stopped the chain and instrumented
the rescan inside the replay (one line per job):

- **Pass 7 never got a window.** The live path never detected the 44-px walker, so only
  motion could trigger, and its motion fraction was 0.0022 (measured per pass: quiet 0.0000,
  80-px walker 0.0050, 26-px 0.0008) against `motion_min_frac` 0.004. A pasted face has no
  body, so a real walker moves far more pixels, but the threshold was too high for small
  people anyway. Now 0.0015 (D39).
- **About 10 s of CPU per 4 s window (zoom off).** In the 'auto' search, a frame with no motion
  blob and no live box fell back to a full native-resolution search (0.33 s). The padding
  and tail frames of every window are such frames. Now they are skipped.
- **Up to 690 zoom crops per window.** Fragmented tracks of small, ungateable faces kept being
  zoomed at stale predicted positions for 0.6 s each. Now only tracks seen in the last 0.2 s.

After: jobs 3-6 s per 4-5 s window (the neighbour window 9 s), pass 7 recovered as a late
check-in, nothing wrongly named. The chain was restarted for the switch evaluations only.
The A/B/C diagnoses above were run before these changes; C there uses `search='full'`, which
the first two don't touch, and only the zoom change could shift it slightly.

## 03:06 ChokePoint switch run: queue too slow again; skip confirmed faces before zooming

- `eval_switches.py --session data/chokepoint/P1E_S1 --only _C2.`: every configuration 16 of
  16, 0 wrong names, 0 of 9 visitors; but `rescan+zoom_crops` kept the worker busy 65 s at a
  stretch and `all` 80 s (queue peak 5). On ChokePoint someone passes every ~3 s and almost
  everyone is recognized live, yet the rescan zoomed every face it found and only *then*
  skipped the live-confirmed ones. The per-face skip now happens before any zoom crop.
- My inclusion check had not flagged this (it checked late-name delays and drops, not drain
  time). Added: the worker must be idle again within 30 s of becoming busy.
- Restarted the switch evaluations from the synthetic clip.

## 03:10-03:18 ChokePoint again: continuous traffic, and where the cost really is

- After the skip-before-zoom change, ChokePoint C2 still showed the worker busy 64 s
  (`rescan+zoom_crops`) and 80 s (`all`); `rescan` alone 10.6 s. The new drain check now
  marks the zoom configurations as failing the inclusion rule.
- Instrumented again (`DBG_DIR=chokepoint/P1E_S1`): activity never stops on ChokePoint
  (25 people in 76 s), so windows are cut every 12 s; each cost 9-14 s of CPU, about 32 ms
  per frame, the whole frame budget at 30 fps. Most windows had many unexplained detections
  (e.g. 154 of 188, 123 of 136): 9 of the 25 people are visitors, who stay unexplained by
  design, and live tracks re-segmented after frame drops count as unconfirmed until they
  re-confirm.
- Added `RescanJob.focus`: the rescan only works on frames within 1 s
  (`rescan.focus_pad_s`) of an unexplained detection or motion. On ChokePoint this covered
  ~100% of each window (no saving); on sparse arrivals it skips the frames where everyone was
  recognized. Kept, because it is "skip per face" applied over time and costs nothing.
- Conclusion I am not tuning away: the rescan with zoom crops cannot keep up with
  back-to-back traffic on this CPU. Rerunning all switch evaluations and letting the rule decide.

## 03:42-04:02 Final measurements: profile membership, real threads, two more fixes

- **Profile decided (D41):** `upgraded` = `frame_shaped_input` + `rescan`. Final round,
  `eval_switches.py --configs baseline,upgraded,rescan,rescan+zoom_crops` on all five stand-in
  sets: upgraded recovered 5 passes (synthetic 1, distant C2 2, distant C3 2), broke none,
  0 wrong names, 0 of 30 visitor passes named, late names 3.7-14.6 s after leaving (median
  per set <= 9.4 s), worker idle again within <= 10.2 s, simulated live rate ~18 -> ~28-30 fps.
  `rescan+zoom_crops` recovered more on distant C3 (4) but failed drain on C2 (63 s) and
  late-name speed on the distant sets (median 10.1-12.6 s).
- **My own median bug:** `eval_switches.py` took the upper middle element as the median; with
  two late names the "median" was the slower one. Fixed (`statistics.median`) before the
  final round.
- **Real threads** (`scripts/realtime_check.py`, synthetic clip paced at 30 fps):

  | | baseline | upgraded (2 worker threads) | upgraded (4 worker threads) |
  | --- | --- | --- | --- |
  | capture fps / frames reaching the buffer | 30 / - | 30 / 2493 of 2493, 0 encoder drops | 30 / 2493 of 2493, 0 encoder drops |
  | live (processed) fps | 14.0 | 19.4 | 19.4 |
  | detector ms per frame (median) | 68.7 | 49.7 | (same) |
  | preview fps | 14 | 20 | 20 |
  | photo analysis during the run (max) | 111 ms | 174 ms | 242 ms |
  | enrolled passes named (of 14) / wrong / visitors named (of 3) | 4 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
  | standing check-in | 0.40 s | 0.33 s | 0.40 s |
  | late names, delay after leaving | - | 1, 9.6 s | 1, 4.9 s |
  | worker busy at a stretch (max) / queue peak / dropped | - | 38.7 s / 1 / 0 | 9.6 s / 1 / 0 |
  | peak buffer memory | - | 28 MB of 400 | (same) |

- **Startup bug found by the real-time run:** the first upgraded run had a 1.13 s standing
  check-in (baseline 0.40). `CrabCam.start()` started capture *before* loading the second
  look's model copy (several seconds), so the first frames went by with no vision thread; on
  a real demo the first seconds after launch would be lost the same way. Capture now starts
  last (also so the buffer gets the very first frame). After: 0.33-0.40 s.
- **Worker threads 2 -> 4 (D42):** with 2 the worker stayed busy 38.7 s at a stretch (arrivals
  5.5 s apart in this clip); with 4 it is idle again within 9.6 s, live fps unchanged, photo
  analysis up to 242 ms.

## 04:03 Full suite after the last code change

`uv run pytest -q` -> 102 passed (102 collected: test_api 13, test_decide 22, test_engine 11,
test_eval 7, test_integration 14, test_live 3, test_sideways 21, test_units 11), 0 failed,
0 skipped, exit code 0. The judge workflow (upload while running, one row, leave/return,
restart, "Who is this?" writes nothing) passes under `profile: baseline` and `profile: upgraded`.

## 04:05-04:11 The UI in a real browser, last fixes, final suite

- No Node.js here, so app.js changes had never been executed. Ran the real app under
  `profile: upgraded` (+ `angled_enrollment`) on a scratch database under `data/_ui/`, enrolled
  A and B over HTTP, and loaded pages in headless Edge (`--dump-dom`, `--screenshot`). The page
  rendered and the status bar showed "profile upgraded", so the JS parses and runs.
- **Two bugs found that way:** (1) People and Review rendered before `/api/status` arrived, so
  "Add turned-head photo" / "Add this walk-by crop" never showed; both pages now load the
  status first. (2) Even after the fix the old buttons stayed: the Edge profile was running a
  cached `app.js` from earlier. A demo browser that opened CrabCam on Nov 20-21 would do the
  same and miss the late-check-in toast, so `/` and `/static/*` are now served with
  `Cache-Control: no-cache` (D43). After: 2 of 2 "Add turned-head photo" buttons, 3 of 3
  walk-by labels in Review, header present.
- Running app (`/api/status`): `profile upgraded`, `detector_input [640, 384]`, live 19.7 fps,
  5 rescan jobs done, queue 0, longest busy stretch 4.6 s, no dropped passes, buffer peak 18.5 MB.
  Scratch data deleted afterwards.
- Final `uv run pytest -q`: 102 passed, exit code 0 (04:11).

- 04:14 `uv run --with pyflakes python -m pyflakes src tests scripts`: removed 2 unused imports in tests/test_sideways.py, 1 in scripts/eval_switches.py and an unused variable in scripts/realtime_check.py; clean after. `tests/test_sideways.py` re-run: 21 passed.

## Nov 24, morning: first live test of `profile: upgraded` on the real camera

- **No WebSocket library.** `uvicorn` was installed without `websockets`, so `/events` was
  refused ("Unsupported upgrade request") and no toast could arrive. Tests missed it because
  the test client serves WebSockets in-process. Added `websockets>=12` to pyproject.toml.
- **The second look fell behind.** `/api/status` showed queue 9-14, 8 passes dropped at the
  400 MB limit (queued jobs pin their frames). Measured on the `/video` preview with the
  app's own `MotionMeter`, nobody in view: 99% of frames 0.0000, but single-frame spikes up
  to 0.011 (exposure/flicker) against `motion_min_frac` 0.0015, so a job every ~10 s. No weak
  face detections in the empty room (detector at 0.25 on 60 frames: none). Local
  `config.yaml`: `rescan.motion_min_frac: 0.02` (D39 predicted this).
- After restarting with 0.02, real walking (motion up to 0.14) still queued 6-8 jobs and one
  job took ~20 s. Suspect `yield_while_live`: the rescan pauses up to 2 s before every frame
  while the live path has an unconfirmed track, i.e. while an unrecognized person is in view.
  Not confirmed yet. Added one INFO log line per finished job (frames, embeds, verdict,
  time taken, time paused for live, queue left) so this can be read off the terminal.
- `test_baseline_is_the_default...` read the local config.yaml; now reads config.example.yaml.
