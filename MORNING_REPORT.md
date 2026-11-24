# Morning report: night 2, sideways walk-bys (Tue 2026-11-24, 00:30-04:15)

Written for Alex. Claude Code (Opus 5.5) worked unattended from your prompt (saved verbatim
in docs/PROMPTS.md). Timestamped story: docs/DEVLOG.md. Every judgment call: docs/DECISIONS.md
D27-D43. All numbers and per-pass tables: docs/EVAL.md section 4.

**Bottom line.** Everything from Section 11 is built, behind switches, with tests, and
**`profile: baseline` is still the default** (`load_config().switches()` → all False;
`tests/test_sideways.py::test_baseline_is_the_default_and_turns_every_switch_off`). On stand-in
data, `profile: upgraded` (frame-shaped input + background rescan) named **5 more passes over
five stand-in sets as late check-ins, broke none, named no visitor and no wrong person**. None
of that is evidence about your teammates in profile in your room: run the two diagnosis
commands below on real clips before choosing.

## 1. What changed tonight

| Switch (`sideways:` in config.yaml) | In `upgraded`? | What it does |
| --- | --- | --- |
| `frame_shaped_input` | **yes** | live detector input 640x384 instead of 640x640: same faces, 39 vs 74 ms |
| `rescan` | **yes** | background second look at the full-resolution frames of any window where something wasn't recognized; late check-ins |
| `zoom_crops` | no: too slow on busy traffic | re-detect on full-resolution crops around faces inside the rescan |
| `usable_frame_score` | no: no effect measured | frame ranking: sharpness x size x sqrt(cos yaw) x landmark fit x confidence |
| `mirror_live` | no: no effect measured | live embeddings averaged with their mirror image |
| `weak_track_dets` | no: no effect measured | boxes down to 0.25 confidence extend tracks (never embedded) |
| `decide_at_end` | no: no effect measured | one more decision from all of a track's crops when it ends unconfirmed |
| `angled_enrollment` | no: can't be measured without real photos | "Add turned-head photo" per person (refused if it looks more like someone else); rescan walk-by crops in Review |

Also: `scripts/diagnose_passes.py` (versions A/B/C + clearest-crop check), `scripts/eval_switches.py`
(baseline vs each switch vs all, per-pass differences, the inclusion rule), `scripts/realtime_check.py`
(real threads, timing), `scripts/chokepoint_far.py`, a synthetic crossing clip
(`make_synthetic.py --only sideways`), recorder keys for the new pass types
(`l`/`r` crossing with a glance walking left/right, `j`/`k` crossing in profile), a
`late_checkin` toast and "(second look)" on the Attendance page, `/api/status` now shows the
profile, every switch, the detector input size actually used and the second look's queue,
memory and dropped passes. Late check-ins use the same `UNIQUE(meeting_id, person_id)` upsert
with `method='second_look'` and `delay_s` (old databases get the column automatically).

## 2. Step 0

SCRFD's ONNX input is `[1, 3, '?', '?']`: symbolic; InsightFace 2.1 sets no `static_input_size`
for it. Checked on the loaded model by recording the tensor inside `SCRFD.forward`, and in the
running app (`/api/status` → `detector_input`, asserted by `tests/test_live.py` under both
profiles). For a 1080p frame: 640x640 74 ms, **640x384 39 ms**, 1280x736 155 ms, **native
1920x1088 334 ms**. So extra detail comes directly from a larger input: the rescan searches at
native resolution, only where something moved or the live path saw a face, plus zoom crops
(optional). Box/landmark mapping from tiles and zoom crops back to the full frame: within 3 px
(`test_boxes_and_landmarks_from_tiles_and_zoom_crops_map_back`).

## 3. Diagnosis on stand-in data (A live / B decide-at-end / C rescan)

| Stand-in | Enrolled passes | A | B | C | Clearest crop recognizable | ...but the quality gate rejects it | Visitors named |
| --- | --- | --- | --- | --- | --- | --- | --- |
| synthetic crossings (12 crossing + 2 other) | 14 | 5 | 5 | 6 | 12 | 8 | 0 of 3 |
| ChokePoint C2 / C3 | 16 each | 16 / 16 | 16 / 16 | 16 / 16 | 16 / 16 | 0 / 0 | 0 of 9 each |
| distant ChokePoint C2 | 16 | 11 | 11 | 13 | 16 | 0 | 0 of 9 |
| distant ChokePoint C3 | 16 | 3 | 4 | 7 | 15 | 7 | 0 of 9 |

What it suggests: **detail (C) helps where faces are small; waiting for evidence (B) barely
does** (one pass on one set). **The quality gate is the largest remaining blocker** on these
clips: many misses had a recognizable clearest crop that the gate rejected as `small` or
`blurry`. I did not loosen the gate (D36): the prompt keeps it strict, and synthetic faces are
pasted photos. Real footage must show whether `quality.min_face_px` 36 / `min_sharpness` 30 cost
real walk-bys. Frame choice: five frames spread in time beat the single best frame on the
synthetic and distant sets; the five most usable frames won on plain ChokePoint: not settled.

**What stand-in data cannot tell us:** how ArcFace scores your teammates in a real sustained
profile (the synthetic "profile" is a perspective warp of a frontal photo; ChokePoint has no
sideways pass at all); the C200's blur and noise at your doorway; how often real motion opens
rescan windows with nobody there. Every number here is from sample photos or from cooperative
people walking towards ChokePoint's cameras, enrolled from the same session.

## 4. Per-pass differences, `upgraded` vs baseline (stand-in)

- **Recovered (all late, by the rescan, except one live):** synthetic A crossing right 30.5 s
  (44-px walker the live detector never saw); distant C2 person 0004 and 0012; distant C3
  person 0005 (live, thanks to more frames per second) and 0015.
- **Broken:** none, on any set.
- **Visitors named:** none (0 of 30 visitor passes across the five sets).
- Switch by switch: docs/EVAL.md 4.3. `rescan+zoom_crops` recovered 4 on distant C3 (more than
  anything) but kept the worker busy 51-63 s at a stretch on ChokePoint C2 and its late names
  took a median 10.1-12.6 s on the distant sets, so it fails the rule.

## 5. Measured on this machine (real threads, synthetic clip at 30 fps; docs/EVAL.md 4.5)

| | baseline | upgraded |
| --- | --- | --- |
| capture fps; frames reaching the second-look buffer | 30 | 30; 2493 of 2493, 0 encoder drops |
| live (processed) fps | 14.0 | 19.4 |
| detector / recognizer ms (median) | 68.7 / 31.0 | 47.5 / 32.0 |
| preview fps | 14 | 20 |
| photo analysis while running | 94-111 ms | 58-242 ms |
| standing check-in | 0.40 s | 0.40 s |
| enrolled passes named / wrong / visitors named | 4 of 14 / 0 / 0 of 3 | 6 of 14 / 0 / 0 of 3 |
| late names: delay after leaving | - | 4.9 s (1 late name) |
| worker busy at a stretch / queue peak / dropped passes | - | 9.6 s / 1 / 0 |
| peak buffer memory | - | 20 MB of the 400 MB limit |

Stand-in simulations over all five sets: late names 3.7-14.6 s after the person left (per-set
median <= 9.4 s, worst 14.6 s); worker idle again within <= 10.2 s; no dropped pass.

## 6. Tests

`uv run pytest` at 04:03 and again at 04:11 after the last code change: **102 passed, 0 failed,
0 skipped** (Nov 20: 76). Per file: test_api 13,
test_decide 22, test_engine 11, test_eval 7, test_integration 14 (judge workflow x 2 profiles),
test_live 3, test_sideways 21 (new), test_units 11. Only warnings: the known Starlette/httpx
and supervision deprecation notices.

New: tests/test_sideways.py (profiles; Step 0 input size and mapping; usable-frame score;
mirror unit length; decide-at-end one row; recognized neighbour still rescanned; late job
keeps its frames; forced drop recorded; memory limit; nothing written to disk; late check-in
one row incl. restart; old database migration; angled enrollment frontal-only unchanged;
angled photo of someone else refused; thread-limited model copy). The judge workflow tests
(`test_integration.py`, `test_live.py`) now run under both profiles.

## 7. Blocked / worked around, and decisions made for you

Nothing was blocked: every Section 11 item runs. Worked around or decided (details in DECISIONS):

- `config.yaml` and `~/.insightface/...` don't exist: worked from `config.example.yaml` and `models/buffalo_l/` (D27). The challenge's due date (11/23) is past; followed tonight's schedule (D28).
- Quality gate kept strict despite the diagnosis (D36). Profile membership (D41). Worker threads 2 -> 4 (D42).
- Bugs found and fixed tonight (DEVLOG has each): frame-shaped input decided at model load; trigger logic fooled by a reused track id (segments now); rescan tracker splitting fast small faces; history trimming could silently lose the open window's newest frames; full-frame searches of empty padding frames; zooming faces already recognized; capture starting before the model copy loaded; a median bug in my own report; and one wrong early conclusion from a timing-contaminated run (DEVLOG 01:34-01:51).
- The UI was checked in headless Edge against the running app: two more bugs fixed (switch-dependent buttons rendered before the status loaded; a browser kept a cached old `app.js`, now `Cache-Control: no-cache`, D43).
- Killing leftover processes by name was denied by the permission system once; none were left running.

## 8. Tomorrow's real-footage test

1. Record (one phone photo per enrolled person in `data/sessions/S1/enroll/<Name>.jpg`; extra
   turned-head photos as `<Name>__2.jpg` if you want to try angled enrollment):

   ```powershell
   uv run python scripts/record_session.py --session data/sessions/S1 --people "Alex,Ben,Cara,Dee" --visitors "Visitor 1,Visitor 2"
   ```
   Keys: `1-9` pick the person, `s` standing, `a` approaching, `l` / `r` crossing with a glance
   walking left / right, `j` / `k` crossing in sustained profile walking left / right, space ends
   the pass, `q` quits. Do every enrolled person: standing, approaching, `l`, `r`, `j`, `k`; then
   each visitor crossing and standing. Leave 3+ s between passes (one person at a time).
2. Diagnose, then compare profiles on the same frames:

   ```powershell
   uv run python scripts/diagnose_passes.py --session data/sessions/S1
   uv run python scripts/eval_switches.py --session data/sessions/S1 --configs baseline,upgraded,rescan+zoom_crops,decide_at_end,usable_frame_score --name S1
   uv run python scripts/realtime_check.py --clip data/sessions/S1/<clip>.avi --enroll data/sessions/S1/enroll --profile upgraded
   ```
3. **Rule for choosing:** set `profile: upgraded` in `config.yaml` only if, on S1, it recovers
   misses, breaks no correct pass, and names no visitor (`eval_switches.py` prints exactly that
   per configuration). Otherwise stay on baseline. If the diagnosis says "quality gate blocks a
   recognizable face" a lot, that's a threshold question for S1 tuning, not a switch.

## 9. Demo video: recording script (either profile)

Full table in docs/DEMO.md, "Recording the demo video". Takes: (1) standing check-in; (2)
approaching walk; (3) sideways walk: with `upgraded`, keep recording after they leave until
the "checked in (late)" toast arrives (about 5-10 s on stand-in data), then show the row marked
"(second look)"; (4) judge-style upload of someone standing there, then recognition; (5) leave
and return, still one row; (6) a stranger staying Unknown; (7) the Attendance page.

## 10. Paragraph for the write-up / interview (adapt it)

> Walk-bys were the weak spot, so before changing anything I built a replay tool that runs
> every recorded pass three ways: the live pipeline as it runs (dropping frames it can't keep
> up with), a version that decides only when the track ends using every crop, and a background
> rescan of the full-resolution frames. It also scores the single clearest aligned face of each
> pass, which separates "the detector never found them" from "the face was found but the
> quality gate rejected it" from "the face itself isn't recognizable". On stand-in data
> (synthetic clips and the public ChokePoint dataset; no real side views) more detail helped
> and waiting for more evidence barely did, so I built a background second look: recent frames
> are kept in memory as JPEGs, any stretch of activity where someone wasn't recognized is
> rescanned at full resolution off the live path, and a late check-in goes through exactly the
> same voting and confirmation rules and the same one-row-per-person record. On the stand-in
> sets it recovered 5 passes as late check-ins 4-15 s after the person left, with no wrong
> names and no visitor named; it stays switched off until the same tools say so on our own footage.

## 11. Risks for the recording, most serious first

1. **Real profiles may not be recognizable at all.** Stand-in data can't say. Mitigation: record S1 first; an angled photo per person (`angled_enrollment: true`) is the next lever.
2. **Late check-ins on camera take seconds.** Up to ~15 s on stand-in data; a busy doorway (someone every few seconds) makes it slower. Keep recording after a walk-by, or cut to Attendance.
3. **Sensor noise may open rescan windows constantly** (`motion_min_frac` 0.0015 was set on noiseless synthetic video). Check `/api/status` → `second_look.jobs_done` with an empty doorway; raise `rescan.motion_min_frac` if it climbs.
4. **CPU on a different laptop.** Measured on this 12-thread laptop; on a slower one run `scripts/realtime_check.py` first (watch "worker busy at a stretch" and photo-analysis time).
5. **Browser tab from before tonight:** fixed by `no-cache`, but if the late-check-in toast or the new buttons don't appear, press Ctrl+F5 once.
6. **The usual ones from Nov 20 still apply:** thresholds untuned on real faces, no liveness, model licence (non-commercial).

**One-line revert:** `profile: baseline` (already the default) and delete any `sideways:` overrides from `config.yaml`.
