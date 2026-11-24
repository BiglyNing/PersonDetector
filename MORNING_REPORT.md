# Morning report: CrabCam overnight build (Fri 2026-11-20, 02:39-03:45)

Written for Alex. Claude Code (Opus 5.5) built this unattended from your prompt
(docs/PROMPTS.md), the challenge PDF (docs/CHALLENGE.pdf) and docs/DESIGN.md.
Full story with commands and numbers: docs/DEVLOG.md. Every judgment call:
docs/DECISIONS.md.

**Bottom line:** the judge's workflow works end to end on video, and tests prove
it: upload a photo while the app runs -> the person in view is confirmed by the
camera about 1 s later -> exactly one attendance row, surviving leave/return and
restart. **No webcam was plugged in tonight**, so nothing has been verified with
a real camera or a real person yet. That is the first thing to do (below).

## 1. Challenge checklist (from docs/CHALLENGE.pdf)

| Requirement | Status | Evidence |
| --- | --- | --- |
| Recognize a person standing still, facing the camera | **Partly met**: works on video, not yet on a live camera | `tests/test_integration.py`, `test_live.py`; synthetic standing passes 1/1 for every rule |
| Recognize a person moving, e.g. walking past | **Partly met**: works on synthetic and proxy video; real walk-bys (S1) not recorded | docs/EVAL.md: synthetic sideways 3/4 (R2), 4/4 (R1); ChokePoint walking toward the cameras 16/16 on all 3 cameras (R2), 0 false. No real sideways walk-by has been tested. |
| Polished and easy to use | **Met, pending a human look** | Browser UI (Live / People / Attendance / Review), drag-drop, toasts, amber->green boxes; headless-Edge screenshots checked |
| Live demo: upload a clear photo, recognized right then | **Met in tests**, pending a real-person run | `test_upload_while_in_view_gives_exactly_one_row_after_confirmation`, `test_upload_while_running_then_checkin_arrives_on_websocket` (check-in ~1 s after upload) |
| You decide approach, tools, trade-offs | Met | docs/DECISIONS.md (D1-D26) |
| A working demo, live or recorded | **Not met yet**: needs you + the webcam | docs/DEMO.md is the runbook and recording checklist |
| A GitHub repo someone else could run | **Partly met**: README 3-command quick start, uv.lock, models auto-download; not pushed (source control skipped as instructed); not tried on a clean machine | README.md |
| One-page write-up of what you built and why | **Partly met**: a draft with [placeholders] for S1/S2 numbers | docs/WRITEUP_DRAFT.md: rewrite it in your words |
| Walkthrough answering questions about your choices | Prep material ready | docs/DESIGN.md, DECISIONS.md, DEVLOG.md, PROMPTS.md, EVAL.md |
| Interview: your pipeline | Ready | README "How it works", DESIGN.md diagrams, WRITEUP_DRAFT pipeline block |
| Interview: how you made it, what failed | Ready | docs/DEVLOG.md (failures and fixes, with commands) |
| Interview: what you set up around the build | Ready | CLAUDE.md, docs/DECISIONS.md, DEVLOG.md, PROMPTS.md, EVAL.md |
| Interview: model used, prompting strategy | Ready | docs/PROMPTS.md (Opus 5.5, the overnight prompt verbatim, strategy note) |
| Ground rule: be able to explain everything | **On you**: the code is commented and conventional, but read every module before Monday | Start with `decide.py`, `engine.py`, `enroll.py` |

## 2. Status by milestone

| Milestone | Status | Proof |
| --- | --- | --- |
| M0 layout and notes | Done | `CLAUDE.md`, `docs/*.md`, `docs/CHALLENGE.pdf`, `pyproject.toml`, `uv.lock` |
| M1 models | Done | `uv run python scripts/check_models.py` -> PASS (6 faces in t1, unit norms, mirror 0.93-0.97 vs other <= 0.21). YuNet+SFace fallback also verified. |
| M2 camera smoke test | **Blocked**: no camera attached | `uv run python scripts/camera_smoke.py` -> "could not open camera"; Windows lists "Anker PowerConf C200, status Unknown" (unplugged). App runs from `--source <video>`. |
| M3 core engine | Done | `uv run pytest tests/test_decide.py tests/test_engine.py`; `uv run crabcam run --source data/synthetic/standard.mp4 --headless` prints JSON check-ins |
| M4 storage | Done | `tests/test_units.py::test_attendance_unique_constraint_and_meeting_per_date`; crops stored per template |
| M5 enrollment | Done | `tests/test_integration.py` (EXIF, HEIC, shrink), `tests/test_api.py` (no face, several faces, duplicates) |
| M6 server and UI | Done | `uv run crabcam --source data/synthetic/standard.mp4`; `tests/test_live.py` |
| M7 tests | Done | `uv run pytest` -> see §4 |
| M8 evaluation tooling | Done on synthetic and ChokePoint; real sessions pending | `uv run python scripts/eval_clips.py --tune data/chokepoint/P1E_S1 --only _C2. --no-tune`; `compare_models.py`, `bench.py`, `record_session.py` (scripted run in `tests/test_eval.py`), `chokepoint_prep.py`; docs/EVAL.md |
| M9 README and report | Done | README.md, this file |

## 3. How to run it now

```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"   # uv was installed here; new terminals get it automatically
cd C:\Users\Alex\PersonDetector
uv run crabcam                                         # camera 0 + UI at http://localhost:8000
uv run crabcam --source data/synthetic/standard.mp4    # no camera: replay the synthetic clip
uv run pytest                                          # ~3 min, uses the real models
```

Try the judge's flow without a camera: run the second command, open the page,
drag `data/synthetic/enroll/A.jpg` onto **Add a person**, name it, and watch the
face turn green the next time A appears in the clip (it loops every 21 s).

## 4. Test results

`uv run pytest` at 03:36: **76 passed, 0 failed, 0 skipped** (about 3 minutes; the
first run also downloads the models). Only warning: Starlette's deprecation notice
about `httpx` in its TestClient, harmless.

| File | Tests | What it covers |
| --- | --- | --- |
| test_decide.py | 22 | Every voting/confirmation rule: empty and one-person rosters, near-tie, two photos of one person, threshold and lead edges, R1/R2/R3, resets, rematch |
| test_engine.py | 11 | Overlap / re-acquisition / embedding-jump resets, one track per person, provisional then confirmed, rematch after upload, slow-laptop case |
| test_integration.py | 10 | Upload writes nothing; upload while in view -> exactly one row; leave/return/restart -> one row; "Who is this?" writes nothing; EXIF, HEIC, huge photos; re-embedding stored crops |
| test_api.py | 13 | Manual mark/remove/reassign, CSV, duplicates, several faces, no face, delete, Review actions, camera snapshot, path safety |
| test_live.py | 2 | Real capture + vision threads + WebSocket: upload while running -> check-in message ~1 s later; app starts without a camera |
| test_eval.py | 7 | Pass scoring, miss attribution, R1/R2/R3 replay on synthetic video, recorder in scripted mode |
| test_units.py | 11 | Config, copy-on-write gallery, yaw, sharpness, trackers, UNIQUE constraint, doorway ROI, pass-log reader |

## 5. Blocked / worked around

| Issue | What I tried | Fallback | What you should check |
| --- | --- | --- | --- |
| No Python / uv / git on the machine | - | Installed uv 0.13.9 to `~\.local\bin` (official installer; it added that folder to your user PATH) and CPython 3.11 via `uv python install` | Open a new terminal: `uv --version` |
| No webcam (M2) | camera 0 and 1 via DirectShow and the default backend, with a 40 s watchdog | Everything verified on video files (`--source`) | Plug in the C200, run `uv run python scripts/camera_smoke.py`, record fps / MJPG / exposure results in DEVLOG |
| Manual exposure untested | Code sets `CAP_PROP_AUTO_EXPOSURE 0.25` + `CAP_PROP_EXPOSURE` (DirectShow, log2 seconds) | `camera.exposure` in config.yaml, default auto | Whether the C200 honours it on Windows (`camera_smoke.py` prints what stuck) |
| Real accuracy unknown | Synthetic clip (same-source faces, optimistic) and ChokePoint (a different room and camera) | Proxy numbers clearly labelled in docs/EVAL.md | Record S1/S2 |
| git not installed | Skipped, as instructed | - | Install git, `git init`, check `.gitignore` covers `data/` and `models/` before the first commit |

Nothing was stubbed: every milestone's main path runs.

## 6. Decisions I made for you (details in docs/DECISIONS.md)

- D6 this folder is the `crabcam/` root; D7 insightface 2.1 (pure-Python wheel); D8 own alignment shared by both model backends; D9 weights in `models/`.
- D10 default rule R2 kept (synthetic data is no reason to switch); D11 one-person roster needs a second agreeing frame under every rule.
- D12 starting thresholds (T_ABS 0.40, LEAD 0.08, R1 0.50; quality gate guesses), all to tune on S1.
- D13 an evidence reset turns a green box back to scanning but keeps the row; D14 a second box matching an already-held person turns amber ("conflict") and goes to Review.
- D16 embedding budget: a small, logged deviation from "at most about five frames per track".
- D17 enrollment = analyze -> pick face -> enroll; duplicates over 0.45 ask first.
- D18 Review never pre-selects a person; dismissing deletes the crop.
- D19 eval tuning picks the lowest zero-false-check-in threshold (as the design says) **with no automatic margin**. On ChokePoint that landed *below* the best visitor score, so the eval now prints the highest visitor score and warns. Freeze T_ABS at about visitor max + 0.05.
- D22 not built: `calibrate.py` (covered by `eval_clips.py --tune`), multi-frame head-turn camera enrollment (a single camera snapshot is built, D26).
- D25 "re-acquired" needs 2+ missed frames as well as 0.5 s, so a slow laptop doesn't reset every track every frame.
- `.gitignore` keeps `data/` and `models/` out of git but **not** `config.yaml` (frozen thresholds belong in the repo).

## 6b. Other docs written for you

- docs/DEMO.md: preflight checklist and the 3-minute demo script, with a troubleshooting table.
- docs/CODE_TOUR.md: reading order through the code, following one face from camera to row.
- docs/WRITEUP_DRAFT.md: the one-page write-up, drafted; bracketed placeholders for S1/S2.

Data on disk (all git-ignored): `data/chokepoint/` (~970 MB: one ChokePoint sequence,
CC BY-NC 4.0, delete whenever you like; `chokepoint_prep.py` rebuilds it from
`download/`), `data/synthetic/` (test clip + enrollment photos from InsightFace's sample
image), `data/eval_cache/`, `data/eval_results/` (JSON), `models/` (~360 MB weights).
Your real `data/crabcam.db` has not been created yet; the first `uv run crabcam` makes it.

## 7. Measured numbers

| What | Number | What it is |
| --- | --- | --- |
| Camera fps | **not measured**: no camera attached | Run `scripts/camera_smoke.py` |
| Detector latency | SCRFD-10G 57 ms per 1080p frame at 640 px input, 17 ms at 320 px; YuNet 28 ms full 1080p, 3.4 ms at 640 px | `scripts/bench.py`, this laptop's CPU |
| Recognizer latency | ArcFace R50 23 ms per face; SFace 3.5 ms per face | same |
| App throughput | ~13 fps processed on a 1280x720 clip (30 fps in) | `/api/status` while running |
| Upload -> check-in | about 1 s wall-clock (live threaded test); within 0.6 s of video time (deterministic test) | person already in view when the photo is uploaded |
| Synthetic clip, R2 | 5/6 enrolled passes, 0 wrong names, 0/2 visitors; the miss is the 9 px-blur walk-by ("decision") | Plumbing check only: enrollment and video come from the same image |
| ChokePoint P1E_S1, R2, frozen config | 16/16 on each of C1, C2, C3; 0 wrong names; 0/9 visitors; median check-in 0.38-0.44 s | **Proxy**: a public dataset, cooperative frontal walks, enrollment from the same session (C1 optimistic) |
| ChokePoint score margins | genuine min 0.61-0.92 per camera; visitor max 0.36 | T_ABS 0.40 sits in the gap |
| Model pairs on ChokePoint (tune C2, test C3) | both 16/16, 0 false; YuNet+SFace ~10x faster | Proxy |

Details and tables: docs/EVAL.md.

## 8. What needs a human next, in order

1. **Judge-workflow test with a real person** (docs/DEMO.md "The script"): plug in the
   camera, `uv run crabcam`, upload a phone photo of someone standing there, confirm one
   green check-in, walk out and back, restart, still one row. Try a HEIC from an iPhone
   and a photo with several faces.
2. **Camera numbers:** `uv run python scripts/camera_smoke.py`: real fps with MJPG, and
   which exposure controls the C200 accepts. Paste the JSON into DEVLOG.
3. **Recording sessions S1 and S2:** put one phone photo per person in
   `data/sessions/S1/enroll/<Name>.jpg`, then
   `uv run python scripts/record_session.py --session data/sessions/S1 --people "..." --visitors "..."`
   (keys: 1-9 pick, s/w/a start a standing/sideways/approaching pass, space ends, q quits).
   Then `uv run python scripts/eval_clips.py --tune data/sessions/S1` and, later, `--test data/sessions/S2` once.
4. **Exposure A/B in the real room:** record the same walk-bys with `--exposure` unset and
   with e.g. `--exposure -8` (two clip names), and compare sideways check-ins and the
   "crop" miss count from `eval_clips.py`.
5. **README test on a teammate's machine:** the three commands from a clean clone.
   Watch the first-run model download (~280 MB) and the browser opening.
6. Read the code (especially `decide.py`, `engine.py`, `enroll.py`, `runtime.py`) so you
   can explain every line; rewrite docs/WRITEUP_DRAFT.md in your own words.
7. Push to GitHub after `git init` (check that `git status` shows no `data/` or `models/`).

## 9. Risks for Monday, most serious first

1. **Never run with a real camera.** Driver quirks (MJPG not honoured, ~5 fps, exposure
   ignored) would show up only on the day. Mitigation: step 2 above, today.
2. **Real accuracy unknown.** Thresholds are starting guesses; real faces, lighting and
   phone-photo vs webcam differences could leave people amber or, worse, named wrong.
   Mitigation: S1 tuning; the debug overlay shows exactly why a box isn't green.
3. **Laptop speed.** About 13 fps processed on this laptop at 720p (SCRFD-10G 57 ms per
   1080p frame). A slower demo laptop could drop walk-by frames. Mitigation:
   `detector.det_size: 320` (17 ms) or the doorway ROI; `scripts/bench.py` on the demo laptop.
4. **Model license.** buffalo_l weights are non-commercial research only; fine for the
   challenge, but say so if asked (YuNet + SFace are the MIT/Apache fallback, already wired).
5. **Spoofing.** A held-up photo will check someone in (no liveness). Say so plainly if asked.
6. **Explaining the code.** About 5,300 lines were written overnight (app package 2,960
   lines of Python, plus 740 of HTML/CSS/JS, tests and scripts); the interview is about
   your decisions. Budget real time to read it; docs/CODE_TOUR.md gives the order.
7. **The proxy numbers look better than reality will.** ChokePoint P1E_S1 is cooperative
   people walking straight at the cameras, enrolled from the same session. Don't quote
   16/16 as CrabCam's accuracy; quote S2.
