## Demo

https://github.com/user-attachments/assets/30528b22-3878-4de5-9ba7-b915e587f069

﻿# CrabCam 🦀

A camera at the door that takes attendance for the CrabBots FRC team. It
recognizes people standing in front of it or walking past, and anyone can be
added by uploading **one clear photo** while it runs: no training, no restart.

Everything runs on one laptop: pretrained face models on the CPU, a SQLite file,
and a web page. No cloud services, nothing leaves the machine.

## Quick start (three commands)

```bash
# 1. Install uv (one time). Windows PowerShell:
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
#    macOS / Linux:  curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Get the code
git clone <this repo> crabcam && cd crabcam

# 3. Run it (installs pinned dependencies, downloads the face models once, opens the browser)
uv run crabcam
```

Open <http://localhost:8000> if the browser doesn't open by itself. The first
start downloads the InsightFace `buffalo_l` models (about 280 MB) into `models/`.

### No webcam? Run it on a video

```bash
uv run python scripts/make_synthetic.py                  # builds data/synthetic/standard.mp4
uv run crabcam --source data/synthetic/standard.mp4      # any .mp4/.avi works
```

Then drag `data/synthetic/enroll/A.jpg` onto **Add a person**, type a name, and
watch the box turn green when that face comes round in the video.

### Other ways to run

| Command | What it does |
| --- | --- |
| `uv run crabcam --source 1` | Use camera 1 instead of 0 |
| `uv run crabcam run --source clip.mp4 --headless` | No UI; prints each check-in as a JSON line |
| `uv run crabcam enroll --name "Ada" photo.jpg` | Enroll from the command line |
| `uv run pytest` | Run the tests (about 2 minutes; they use the real models) |

Settings live in `config.yaml` (copy `config.example.yaml`). Use
`server.host: 0.0.0.0` to let a phone on the same network open the page and upload.

## Using it

- **Live**: the kiosk view. Boxes are white while scanning, **amber** with a
  provisional name, and **green** once the person is confirmed and checked in
  (a toast pops up). Press **D** for the read-only debug overlay: best score,
  runner-up, lead, votes and quality per face.
- **Add a person**: drop a photo (JPEG, PNG or iPhone HEIC), type the name,
  click Add. If the photo has several faces, click the right one. If the face
  looks like someone already enrolled, you're asked whether to add it as
  another photo of them.
- **Who is this?**: drop a photo to see who it matches. It writes nothing.
- **People**: everyone enrolled; add photos, rename, delete (deletes their
  photos and records too), or mark present. **Add from the camera** enrolls
  whoever is standing alone in front of the camera, from a snapshot.
- **Attendance**: today's list and past meetings; mark present, remove,
  move a row to the right person, export CSV.
- **Review**: faces the camera couldn't name and check-ins a later look
  disagreed with. You can add a face crop to a person, but only by clicking.

## How it works

```
camera -> capture thread (keeps only the newest frame)
       -> detect faces (SCRFD-10G, optional doorway crop before downscaling)
       -> track (ByteTrack: one ID per person across frames)
       -> quality gate (size, sharpness, head turn) -> align 112x112 -> embed (ArcFace R50)
       -> per person: best match over their photos; vote if score >= T_ABS
          and (with 2+ people) it leads the runner-up by LEAD
       -> confirm (default R2: two agreeing votes >= 0.3 s apart) -> attendance row
```

Decisions are made per tracked person, not per frame. An attendance row is
written only when a confirmation rule fires, and `UNIQUE(meeting, person)` keeps
it to one row per person per meeting, even across restarts. Uploading a photo
only adds it to the in-memory gallery; people already in view are re-matched,
but they still have to pass the same confirmation rule. Full design:
[docs/DESIGN.md](docs/DESIGN.md). Decision log: [docs/DECISIONS.md](docs/DECISIONS.md).

## Measuring it

Accuracy is measured on recorded sessions, not guessed:

```bash
uv run python scripts/record_session.py --session data/sessions/S1 --people "Ada,Ben" --visitors "V1"
uv run python scripts/eval_clips.py --tune data/sessions/S1 --test data/sessions/S2
uv run python scripts/compare_models.py --tune data/sessions/S1 --test data/sessions/S2
uv run python scripts/bench.py
```

See [docs/EVAL.md](docs/EVAL.md) for the protocol and results so far.

## Sideways walk-bys: `profile: baseline | upgraded` (Nov 24)

Everything added for people walking past sideways is behind switches, and
**`profile: baseline` (the original pipeline) is the default**. In `config.yaml`:

```yaml
profile: upgraded          # turn on every switch that passed the stand-in checks
sideways:
  rescan: false            # ...but force any single switch off (or on) like this
```

| Switch | What it does |
| --- | --- |
| `frame_shaped_input` | live detector input 640x384 instead of 640x640 (same face sizes, about half the time) |
| `usable_frame_score` | picks frames by sharpness x size x head turn x landmark fit x confidence |
| `mirror_live` | averages each live embedding with its mirror image's |
| `weak_track_dets` | weak boxes keep tracks alive (never embedded) |
| `decide_at_end` | one more decision from all of a track's crops when it ends unconfirmed |
| `rescan` | background second look at buffered full-resolution frames (in memory only) |
| `zoom_crops` | the rescan re-detects on full-resolution crops around faces |
| `angled_enrollment` | "Add turned-head photo" per person; walk-by crops in Review |

A check-in from the second look arrives late (a green "checked in (late)" toast, marked
"second look" on the Attendance page); it goes through the same rules and the same
one-row-per-person record. `/api/status` shows the profile, every switch, the detector
input size actually used, and the second look's queue, memory and any dropped passes.
How it works: [docs/DESIGN.md](docs/DESIGN.md), "Sideways upgrade, Nov 24".

Tools for real footage (record passes with `record_session.py`: keys `l`/`r` = crossing
with a glance walking left/right, `j`/`k` = crossing in profile, `s` standing, `a` approaching):

```bash
uv run python scripts/diagnose_passes.py --session data/sessions/S1      # why each pass fails: A live / B end / C rescan
uv run python scripts/eval_switches.py --session data/sessions/S1        # baseline vs each switch vs all, per pass
uv run python scripts/realtime_check.py --clip data/sessions/S1/walk.avi --enroll data/sessions/S1/enroll --profile upgraded
```

## Model licenses

- **InsightFace** code is MIT, but the pretrained **buffalo_l** models
  (SCRFD-10G, ArcFace R50) are for **non-commercial research use only**. That
  fits a student challenge; a permanent team install should re-check the terms
  or switch to the OpenCV models below.
- **YuNet** (face detector, OpenCV Zoo) is **MIT**; **SFace** (recognizer,
  OpenCV Zoo) is **Apache 2.0**. Set `detector.backend: opencv` in
  `config.yaml` to use them. CrabCam also falls back to them automatically if
  InsightFace fails to load.

## Privacy

CrabCam stores biometric data about teammates, most of them minors. So:

- Enrollment is opt-in, with a mentor's sign-off. Don't enroll anyone who hasn't agreed.
- Everything stays on this laptop: no cloud APIs, no uploads, no CDN.
- It stores face vectors, small face crops and check-in thumbnails, never video.
  (The optional evaluation recordings in `data/sessions/` are video; delete
  them when the evaluation is done.)
- Faces the camera couldn't name wait on the Review page; dismissing (or resolving)
  one deletes its crop and vector.
- `data/` and `models/` are in `.gitignore`: no face or database ever goes to GitHub.
- **Delete** on the People page removes the person, their photos, vectors and
  attendance records.
- A held-up photo of a teammate can check them in: there is no liveness
  check yet. Don't use CrabCam where that matters.
