# Demo runbook (Monday)

The challenge: "I should be able to upload a clear photo of a person and have
your system recognize that person right then." This is the checklist and the
script for that moment.

## Preflight (the night before, then again 15 minutes before)

- [ ] Laptop on mains power; sleep/screen-off disabled.
- [ ] Webcam plugged in **directly** (not a hub). `uv run python scripts/camera_smoke.py`
      shows `measured_fps` near 30 and `fourcc` MJPG. Write the numbers in DEVLOG.
- [ ] `uv run crabcam` starts with no Wi-Fi (models are cached in `models/`, the UI has no CDN).
      Test this once with Wi-Fi off.
- [ ] Light on faces, no bright window behind people. Camera near head height,
      facing where people walk toward it.
- [ ] Exposure: if walkers blur, set `camera.exposure` in `config.yaml` (e.g. -7 or -8
      on Windows) and raise `camera.gain`. Check sharpness with the debug overlay (D):
      the Quality column should show numbers, not "blurry".
- [ ] Decide the starting roster: empty (most convincing: "nothing up my sleeve") or
      the team pre-enrolled (shows the lead-over-runner-up rule). Either works; an
      empty roster uses the one-person rule (threshold plus a second agreeing frame).
- [ ] Clear yesterday's test data if needed: stop the app, rename `data/` to `data_old/`.
- [ ] `uv run pytest` passes on the demo laptop.
- [ ] Backup: a screen recording of the full workflow (`data/` is git-ignored, so keep
      it somewhere safe), and `uv run crabcam --source <recorded clip>` ready.

## The script (about 3 minutes)

1. **Live page**, camera running, debug overlay on (press **D**). Point out: white box
   = scanning, nothing is checked in, "Checked in today" is empty.
2. Judge stands in front of the camera: their box stays white/"Scanning...", because
   they are not enrolled. The overlay shows the best score below T_ABS.
3. Judge's photo (phone photo is fine, HEIC works): drag it onto **Add a person**, type
   the name, **Add**. If the photo has several faces, click theirs.
4. Within about half a second the box turns amber with their name, then green, and the
   toast says "✓ <name> checked in". That is the re-match: their recent camera frames
   were scored against the new gallery and passed the same confirmation rule (R2: two
   agreeing votes at least 0.3 s apart).
5. Judge walks out and back in, sideways past the camera: green again, toast says
   "already checked in". **Attendance** page: still one row.
6. Optional: **Who is this?** with another photo of the judge: it names them and writes
   nothing (Attendance unchanged).
7. Optional: restart the app (Ctrl+C, `uv run crabcam`). Attendance still shows one
   row: meetings are keyed by date, rows by (meeting, person).

## If something goes wrong

| Symptom | Likely cause | Fix on the spot |
| --- | --- | --- |
| "No face found" on a good photo | Face too small or cut off | Crop the photo closer, or take a new one with the laptop's camera app |
| Box stays amber, never green | Only one vote so far (blur, turned head) | Ask the judge to face the camera for a second; check Quality in the overlay |
| Box stays white with a high-ish best score | Score just under T_ABS (0.40) | Better light / a more frontal photo; add a second photo via People -> Add photo |
| "This looks like X" on upload | Duplicate check (score >= 0.45) | If it really is a new person, choose "New person anyway" |
| Video is choppy, ~5 fps | Webcam fell back to raw YUY2 | Replug directly into the laptop; check `camera_smoke.py` reports MJPG |
| No video at all | Wrong camera index | `uv run crabcam --source 1` |

## Recording the demo video (Nov 24 additions)

Works with either profile. Decide the profile first (MORNING_REPORT.md, "Tomorrow's
real-footage test"); `/api/status` and the status bar show it ("profile upgraded" appears
in the status bar when it is not baseline). Start from a clean day: stop the app, rename
`data/crabcam.db` (or the whole `data/` folder), then `uv run crabcam`. Enroll the team
members who appear (People page) **before** recording, except the person used for the
judge-style upload.

| Take | What to do | What the viewer should see |
| --- | --- | --- |
| 1. Standing check-in | Enrolled teammate steps in, faces the camera, 2 s | white box -> amber name -> green, toast "✓ name checked in" (well under a second) |
| 2. Approaching walk | Another enrolled teammate walks straight at the camera from 4-5 m | green before they reach the camera |
| 3. Sideways walk | Enrolled teammate walks across the view, 2-3 m away, not stopping | baseline: green if a frame was good enough, else no name. **upgraded**: if the live path misses, a "✓ name checked in (late)" toast arrives a few seconds after they leave; keep recording until it does (worst case on stand-in data is in MORNING_REPORT.md), then show the Attendance row marked "(second look)" |
| 4. Judge-style upload | A person not yet enrolled stands in view (white box, "Scanning"); drag their phone photo onto **Add a person**, type the name, **Add** | within about a second: amber then green, one toast; the upload itself wrote nothing (say so) |
| 5. Leave and return | The same person walks out and back in | "already checked in" toast; Attendance still one row |
| 6. Stranger | Someone never enrolled walks past and stands in view | stays white / "Scanning", never named; optional: press D to show their best score below T_ABS |
| 7. Attendance page | Open Attendance | one row per person, times, "(second look)" on late rows; export CSV |

Tips: press **D** before take 1 if you want the debug overlay in the video. For take 3
with `upgraded`, don't cut the recording when the person leaves the frame: the point is
the late check-in arriving. If a late check-in takes longer than you want on camera,
cut to the Attendance page after it arrives and say how long it took.
