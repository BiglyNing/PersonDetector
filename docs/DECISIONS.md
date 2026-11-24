# Decisions

One entry per decision: context, options, choice and why. Seeded from the
design's Models table (docs/DESIGN.md) and extended during the build. Entries
marked **(overnight)** were made by Claude Code during the unattended build and
should be reviewed.

## D1. Embeddings + gallery, no training
- **Context:** the judge uploads one photo and expects recognition "right then".
- **Options:** train a classifier on member photos; fine-tune; pretrained embeddings + gallery.
- **Choice:** pretrained embeddings + per-person gallery; enrollment is a matrix append.
- **Why:** a classifier needs retraining for every new person and cannot say "unknown".

## D2. Detector: SCRFD-10G (buffalo_l)
- **Options:** SCRFD-10G, SCRFD-500M, YuNet (MIT), YOLO-face (AGPL-3.0).
- **Choice:** SCRFD-10G; YuNet kept as the license-clean fallback behind the same interface.
- **Why:** strongest small-face recall of the free options (83% WIDER Hard) and 5 landmarks for alignment.

## D3. Recognizer: ArcFace R50 (w600k_r50, buffalo_l)
- **Options:** ArcFace R50, AdaFace IR-101, SFace (Apache-2.0).
- **Choice:** ArcFace R50; SFace as the fallback and as the comparison in scripts/compare_models.py.
- **Why:** installs with pip, auto-downloads, strong IJB-C numbers. License: non-commercial research only (fine for a student challenge; re-check for a permanent install).

## D4. Tracker: ByteTrack from Roboflow `trackers`
- **Options:** ByteTrack, SORT, `sv.ByteTrack` (deprecated), DeepSORT.
- **Choice:** `trackers.ByteTrackTracker`; a simple greedy IoU tracker is the fallback (`tracker.backend: iou`).
- **Why:** the low-confidence second pass keeps blurred boxes on their track.

## D5. Inference on ONNX Runtime, gallery search with NumPy, records in SQLite, UI with FastAPI + plain HTML/JS, packaging with uv
- **Why:** CPU-only demo laptop, a few hundred vectors at most, one-file database, no front-end build, one install command.

## D6. Project root = this folder (overnight)
- **Context:** the design shows a `crabcam/` folder; the work happens in `PersonDetector/`.
- **Choice:** treat `PersonDetector/` as the `crabcam/` root; the Python package is `src/crabcam/`.
- **Why:** renaming the folder is a one-second human job at publish time; nothing depends on it.

## D7. insightface 2.1 instead of 0.7.x (overnight)
- **Context:** the design cites "version 2.1" on PyPI. `uv add insightface` resolved 2.1 as a wheel.
- **Choice:** keep 2.1, but use only `FaceAnalysis` loading plus `det_model.detect` and `rec_model.get_feat`; alignment is our own code.
- **Why:** smallest surface on a fresh major version; nothing else from the package is in the hot path.

## D8. Own alignment function shared by both backends (overnight)
- **Options:** insightface's `face_align.norm_crop`; OpenCV `FaceRecognizerSF.alignCrop`; our own.
- **Choice:** `models.align_face`: similarity transform (cv2.estimateAffinePartial2D, LMEDS) onto the standard ArcFace 5-point template. SFace's `alignCrop` uses the same template.
- **Why:** one 112x112 crop works with either recognizer, so stored crops can be re-embedded when the model changes (design: "store crops, not just vectors").

## D9. Model weights in `models/`, not `~/.insightface` (overnight)
- **Choice:** `FaceAnalysis(root=<project>)` so buffalo_l lands in `models/buffalo_l/`.
- **Why:** the guardrail "weights only under data/ and models/"; a reviewer can see and delete them; `.gitignore` covers them.

## D10. Default confirmation rule R2 (overnight)
- **Context:** prompt and design: default to R2 until the eval says otherwise.
- **Choice:** `decision.rule: R2`. On the synthetic clip all three rules reach zero false check-ins; R1 also caught the fastest, blurriest walker that R2/R3 missed. Synthetic faces come from the same image as the enrollment photos, so that is **not** evidence to switch. Decide on S1.

## D11. One-person roster: the "second agreeing frame" applies to every rule (overnight)
- **Options:** apply it only to R1 (the single-frame rule); apply it to all rules.
- **Choice:** `decide.confirm()` requires at least two frame votes for the person whenever exactly one person is enrolled, whatever the rule. R2 already needs two; R1 and R3 gain one.
- **Why:** the live demo may start from an empty app, and with one person there is no runner-up to beat, so the threshold alone carries the decision.

## D12. Starting thresholds (overnight, to be tuned on S1)
- `t_abs 0.40` (inside InsightFace's 0.30-0.45 range), `lead 0.08`, `r1_t_abs 0.50` with `r1_min_sharpness 80`, `duplicate_threshold 0.45`.
- Quality gate: `min_face_px 36`, `min_sharpness 30` (Laplacian variance on the 112x112 aligned crop), `max_yaw_deg 50`, `min_det_score 0.5`. These are untuned guesses; `eval_clips.py` attributes misses to "crop" when the gate rejects every frame, which will show if they are too strict.

## D13. What an evidence reset does to a confirmed track (overnight)
- **Choice:** a reset (overlap, re-acquisition, embedding jump) clears votes and the pooled vector **and** returns the box to "scanning". The attendance row stays; a later re-confirmation only updates `last_seen` (`new_row: false`, small toast instead of the big one).
- **Why:** after two boxes overlap, the name might be on the wrong face; showing it green would be a lie, while deleting the row would punish a correct check-in.

## D14. "One track per person" (overnight)
- **Choice:** if a track confirms as person P while another visible track (seen within `reacquire_gap_s`) already holds P, the second box turns amber ("conflict"), no check-in event is emitted, and a sighting goes to Review.
- **Why:** two boxes with one name means one is wrong; the system can't tell which, so a human decides.

## D15. Re-acquisition and track loss timing (overnight)
- Seen again after more than `reacquire_gap_s 0.5 s` unseen: re-acquired, evidence reset. Unseen for more than `track_lost_s 1.5 s`: the track ends and is written as a sighting.

## D16. Embedding budget (overnight; deviation from the design noted)
- **Design:** "Embed at most about five frames per track, re-embedding only when a sharper frame arrives."
- **Choice:** keep the 5 best-quality embeddings as the pool; embed a new frame only if it passes the gate, is at least 0.12 s after the last embed, and the pool isn't full **or** the frame beats the worst one in it. After confirmation, re-check once every 2 s; a re-check that clearly votes for someone else flags the row ("disputed") for Review, never changes it.
- **Why the small deviation:** a hard cap of five embeds can leave a person standing still stuck if their first five frames were borderline; letting better frames in keeps the spirit (embedding is the expensive step) without a dead end.

## D17. Enrollment flow (overnight)
- Upload -> `POST /api/analyze` (boxes, warnings, preview) -> user picks a face and names it -> `POST /api/people`. Uploads skip the doorway crop (a photo is not a camera frame). Duplicate above 0.45 -> HTTP 409 and a dialog: "Add photo to X" / "New person anyway" / "Cancel".
- Enrollment quality warnings are stricter than the live gate (80 px, sharpness 60, yaw 25 degrees) and only warn.

## D18. Sightings and Review (overnight)
- A sighting row is written when a track ends (kind `confirmed` or `unknown`, with best crop and pooled vector) and on `conflict` / `disputed` events. Review lists the non-confirmed ones. "Add this crop to <name>" has no default person selected: the button is disabled until a human picks one.

## D19. Evaluation scoring choices (overnight)
- **Tuning:** sweep the rule's threshold from 0.20 to 0.80 in 0.01 steps and keep the **lowest** threshold with zero false check-ins on S1 (lowest = most correct check-ins), as the design says. **No safety margin is added automatically.** On ChokePoint this picked 0.28, below the best visitor score (0.355): zero false check-ins rested on R2's second vote alone. So every summary now reports the highest score any visitor frame reached, and `eval_clips.py` warns when the tuned threshold is not above it. **Recommendation:** freeze T_ABS at about (highest visitor score + 0.05), as long as that still checks in the genuine passes. With few visitor passes, zero is a count, not a rate (rule of three).
- **Assigning check-ins to passes:** a check-in belongs to the named person's own pass if one is active (1 s grace after the pass ends); otherwise to the most recently started active pass (a false check-in); otherwise it is a false check-in outside any pass.
- **Duplicate rows** are impossible by construction (UNIQUE constraint), so the report shows 0 plus the number of repeat confirmations.
- **Miss attribution:** detector (no face in any frame of the pass), crop (faces, none passed the gate), recognizer (usable faces, none voted for the right person), decision (right votes, no confirmation).

## D20. Camera on Windows (overnight)
- DirectShow first (honours MJPG), then the default backend. Exposure: `CAP_PROP_AUTO_EXPOSURE 0.25` = manual, `CAP_PROP_EXPOSURE` in log2 seconds (-8 = about 1/256 s). **Untested tonight: no camera was plugged in.**

## D21. Headless video mode processes every frame (overnight)
- `crabcam run --source clip.mp4 --headless` replays every frame in order, as fast as the CPU allows, with media-time timestamps, so runs are deterministic. `--realtime` paces it like a camera (and drops frames when behind, as live does).

## D22. Not built from the design, and why (overnight)
- `scripts/calibrate.py`: its job (pick thresholds from S1) is done by `eval_clips.py --tune`.
- "Enroll from camera" (3-5 frames with the head turned): not built tonight; uploads and Review's "Add this crop" cover adding views. Worth adding before S1 if time allows.
- Liveness, settings dashboard, editable thresholds, phone-networking extras: out of scope per the prompt and design.

## D23. Recorder output (overnight)
- `record_session.py` writes MJPG `.avi` (raw frames, nothing drawn) and times passes as frame index / measured fps, so the pass log lines up with the replayed video exactly. A scripted `--keys` mode lets it run without a person or camera.

## D24. Test data location (overnight)
- Tests write face images and video only under `data/_test/` (git-ignored), never in `tests/`, per the "faces stay in data/" rule.

## D25. What counts as "re-acquired after being lost" (overnight, found in self-review)
- **First version:** seen again more than `reacquire_gap_s` (0.5 s) after it was last seen.
- **Problem:** on a slow laptop (under 2 fps processed) every frame is more than 0.5 s after the previous one, so every track would reset every frame and nobody would ever be confirmed.
- **Choice:** re-acquired = unseen for more than 0.5 s **and** missing from at least 2 processed frames. Test: `test_slow_laptop_does_not_count_every_frame_as_reacquired`.

## D26. Camera snapshot enrollment (overnight)
- People page: "Add from the camera" enrolls the largest face in the current full-resolution frame through the same `Enroller.enroll` path (template source `camera`). No attendance is written. The multi-frame head-turn capture from the design is still not built.

# Overnight session 2 (Nov 24): sideways walk-bys

Entries marked **(night 2)** were made unattended by Claude Code and should be reviewed.

## D27. Missing files and paths (night 2)
- **Context:** the prompt names `config.yaml` and `~/.insightface/models/buffalo_l/det_10g.onnx`. Neither exists: the app has always run from `config.example.yaml`, and weights live in `models/buffalo_l/` (D9).
- **Choice:** keep it that way. New settings go into `config.example.yaml` and `config.py` defaults; Step 0 used `models/buffalo_l/det_10g.onnx`. No `config.yaml` is created, so nothing silently overrides the example file.
- **Why:** creating `config.yaml` tonight would change which file wins tomorrow; one less surprise before the recording.

## D28. Challenge due date vs. "tomorrow I record the demo" (night 2)
- **Context:** docs/CHALLENGE.pdf says "Due 11/23/2026"; tonight is Nov 24 and the prompt says the demo is recorded tomorrow.
- **Choice:** follow the prompt's schedule (the challenge text defines *what* must be true, not the calendar of this session). Logged as a conflict, nothing in the build depends on it.

## D29. How the profile and switches are wired (night 2)
- **Options:** one boolean per feature; a profile only; a profile plus per-switch overrides.
- **Choice:** `profile: baseline | upgraded` (top-level key, default baseline) plus a `sideways:` section where each switch is `null` (follow the profile), `true` or `false`. `config.UPGRADED_SWITCHES` lists what `upgraded` turns on; it is set from the stand-in measurements (docs/EVAL.md). `Config.on(name)` is the only place a switch is resolved.
- **Why:** tomorrow Alex can flip one line to compare profiles, or one switch to isolate an effect, without editing code.

## D30. Step 0 result and how extra detail is obtained (night 2)
- The SCRFD ONNX input is symbolic (`[1, 3, '?', '?']`) and InsightFace 2.1 leaves `static_input_size` unset for it, so any (w, h) multiple of 32 is honoured; verified by recording the tensor inside `SCRFD.forward`.
- **Choice:** live frame-shaped input 640x384 (switch `frame_shaped_input`); the rescan searches at native resolution (`rescan.det_long_side: 0`, 1920x1088 for 1080p), restricted to where there was motion or a detection, plus zoom crops (256x256 input) around faces. Tiles are implemented (`models.tile_regions`) and tested but not used, because a symbolic input makes them unnecessary.

## D31. Weak detections: tracker only (night 2)
- `weak_track_dets` lowers the detector threshold to `sideways.track_det_thresh` (0.25) for **tracking only**. The quality gate (`quality.min_det_score` 0.5) is unchanged, so a weak box can extend a track but is never embedded. With the rescan on, weak boxes are also requested (as activity triggers) but don't reach the tracker unless `weak_track_dets` is on.

## D32. Decide-at-end uses only the evidence since the last reset (night 2)
- **Options:** all crops of the track's lifetime; crops since the last reset.
- **Choice:** since the last reset. A reset (overlap, re-acquisition, embedding jump) is exactly the point where the track id may have moved to someone else (rule 6); pooling across it could name the wrong person.
- The final decision replays the crops in time order through the same `vote()` and `confirm()` (plus the rule-6 disagreement reset): `decide.decide_from_observations`.

## D33. Activity windows and triggers (night 2)
- A window runs from the first detection, track or doorway motion to `tail_s` (1 s) after the last, padded `pad_s` (0.5 s) on both sides. It is queued if it holds (a) a detection (any strength) not on a confirmed track segment, or (b) motion not explained by a confirmed person. (a) includes every track that ended unconfirmed.
- "Explained motion": a moving blob whose centre lies within 1.5 face widths of a confirmed face box (about a body's half-width), within 0.3 s. Someone walking right beside a recognized person can be "explained" away; at 0.5 m apart and 3 m from the camera they are outside it. Logged as a known limit.
- **Track segments, not track ids (bug found in replay):** ByteTrack gave visitor E the track id A had just used at the same spot; the engine reset the evidence correctly, but the trigger logic counted every box of "a track that was confirmed" as explained and released the window. Confirmation is now keyed by (track id, reset count).
- Never skip a window because someone was recognized; inside the rescan, faces overlapping a confirmed live segment (IoU > 0.3, same moment) are skipped per face, and a rescan track naming someone already confirmed live on a different box at the same time is dropped as a conflict.

## D34. Memory policy (night 2)
- One limit `rescan.memory_mb` (400 MB) covers the rolling history and every queued job (pinned frames, and end-of-track crops). Order when over it: (1) trim unpinned history older than the newest 1 s; (2) drop the oldest queued window job as a whole, recorded in `dropped_passes` with its time span and logged as a warning; (3) if nothing is queued, drop the open window, recorded the same way. The newest second of history is never trimmed, because the vision thread pins those frames into the open window a moment after they arrive (found while writing the memory test: trimming them would have lost frames silently).

## D35. Late check-ins (night 2)
- Written through `AttendanceBook.record_late_checkin`: the same `UNIQUE(meeting_id, person_id)` upsert, `method='second_look'`, `delay_s` = seconds from when the person was last seen to the decision. If the person already has a row, only `last_seen` changes (score, thumbnail, method and first_seen stay). Old databases get the `delay_s` column by an `ALTER TABLE` migration.
- UI: a `late_checkin` WebSocket event shows a green toast "checked in (late)" with the delay; the Attendance list marks the row "(second look)".

## D36. The quality gate stays as it is, although the diagnosis points at it (night 2)
- **Finding (stand-in only):** on the synthetic clip most small or turned passes failed at the quality gate (`small`, `blurry`), while the clearest aligned crop was still recognizable, sometimes clearly (C 0.81, margin 0.74).
- **Choice:** don't change the gate tonight. The prompt keeps the embedding gate strict, synthetic faces are pasted photos (their box-to-face ratio and blur are not a real camera's), and lowering `min_face_px` / `min_sharpness` trades directly against wrong names. Both are config values; the diagnosis tool now reports "quality gate blocks a recognizable face" per pass, so real footage can settle it.

## D37. Diagnosis tool choices (night 2)
- Version A simulates the live loop's frame dropping from the detector times measured while caching on this machine (the next processed frame is the newest one captured by the time the previous one finished).
- Version C rescans every frame (stride 1) at native resolution over each pass's padded window, with zoom crops and the usable-frame score, and no live information (no per-face skipping): it asks "could more detail find them", separately from the trigger logic.
- "Correctly aligned" = the 5 landmarks fit the ArcFace template within 8 px (RMS, 112-px crop).
- Passes that overlap in time (people walking together): rescan tracks are given to passes by elimination (a track confidently matching one of the people present goes to that pass, the rest to the remaining pass). Versions A and B are scored by name and time only.
- Measurement hygiene: heavy jobs run one at a time (scripts/_night2_chain.ps1) because the cached detector times drive A's frame dropping; a first synthetic run that overlapped the test suite was discarded.

## D38. Window length, JPEG quality and the stand-in clip's gaps (night 2)
- `rescan.max_window_s` 12 s (was 20), `rescan.jpeg_quality` 85 (was 90): a 20 s window of real 1080p camera frames would pin ~180 MB by itself; real walk-bys last 2-5 s.
- The synthetic crossing clip uses 2.5 s gaps between passes. The timing target ("a name soon after the person leaves, one person at a time") assumes separate arrivals; with 0.6 s gaps every pass merged into one window and the target could not be measured. Back-to-back arrivals are a real case too: they are slower (the window closes later) but not lost; this is a known limit, listed in the risks.

## D39. Rescan cost controls (night 2)
- `rescan.motion_min_frac` 0.0015 (was 0.004): measured on the synthetic clip, a 44-px walker's motion was 0.0022 and quiet frames 0.0000. A real camera has sensor noise; if windows open with nobody there, raise it (watch `second_look.jobs_done` in `/api/status` with an empty doorway).
- The 'auto' search skips frames with no motion blob and no live box nearby (no full-frame fallback); predicted-position zoom crops only for tracks seen in the last 0.2 s.
- **Why:** the queue must drain between arrivals; full-frame native searches of empty padding frames were most of the cost and never found anything.

## D40. Inclusion rule includes drain time; trigger-focused rescan (night 2)
- `eval_switches.py` fails a switch whose worker stays busy more than 30 s at a stretch (the prompt's "drains between arrivals", bounded like the worst-case late name).
- The rescan only processes frames within `rescan.focus_pad_s` (1 s) of a trigger. Not a window skip: frames outside the spans contain only faces confirmed live and explained motion.
- Not done: dropping jobs that wait too long. Memory pressure already drops whole jobs explicitly; a time-based drop would add a second way to lose a pass. Listed as a risk for busy doorways.

## D41. What `profile: upgraded` turns on (night 2)
- **Rule applied:** a switch is included only if it met every condition on all five stand-in sets (synthetic crossings; ChokePoint C2, C3; distant C2, C3) AND showed a measured benefit there. The prompt's conditions are necessary, not sufficient; a switch with no measured effect adds code paths and CPU before a recording for nothing.
- **In:** `frame_shaped_input` (every condition met; simulated live rate ~18 -> ~28 fps; one extra live check-in on distant C3) and `rescan` (every condition met; recovered 1 + 1 + 2 passes on synthetic / distant C2 / distant C3 as late check-ins, nothing broken, no visitor named, worker idle again within ~10 s).
- **Out:** `zoom_crops` (recovers the most on distant ChokePoint, but kept the worker busy 51 s at a stretch on plain ChokePoint C2: fails the drain rule); `usable_frame_score`, `mirror_live`, `weak_track_dets`, `decide_at_end` (identical outcomes to baseline on every set); `angled_enrollment` (not measurable without real turned-head photos; with none added it behaves exactly like baseline).
- **The default stays `baseline`** regardless (prompt). All numbers are stand-in; S1 decides.

## D42. Second-look worker: 4 ONNX threads, capture starts last (night 2)
- `rescan.threads` 4 (was 2). Measured with the real threads on the synthetic clip: live 19.4 fps either way; worker busy at most 9.6 s at a stretch with 4 vs 38.7 s with 2; photo analysis during the run up to 242 ms vs 174 ms. This laptop has 12 logical processors; a slower demo laptop should re-run `scripts/realtime_check.py`.
- `CrabCam.start()` opens the source, builds the engine and the second look (with its model copy), attaches the buffer hook, and only then starts capture. Before, the first seconds after launch went unprocessed while the model copy loaded.

## D43. UI files are revalidated on every load (night 2)
- `Cache-Control: no-cache` on `/` and `/static/*` (ETag makes it a cheap 304 locally).
- **Why:** checking the new buttons in headless Edge, a browser profile that had opened CrabCam earlier kept running the old `app.js`; on demo day a tab from Nov 20-21 would silently miss the late-check-in toast. Not behind a switch: it changes how files are served, not what the camera decides.
- Also found the same way: the People and Review pages rendered before `/api/status` arrived, so switch-dependent buttons were missing; both pages now load the status first.

## D44. Head-turn gate off in config.yaml (Nov 24, Alex)
- **Choice:** `quality.max_yaw_deg: 90` in `config.yaml` (the shipped `config.example.yaml` keeps 50). Alex's call: sideways walk-bys are one of the main scenarios, and with the 50 degree gate a real side view never reaches the recognizer.
- **What still guards against wrong names:** `t_abs` 0.40, `lead` 0.08, R2's two agreeing votes. Side views of the same person usually score lower against a frontal photo, so most will simply not vote; the risk is a poorly aligned side crop scoring near 0.40 for the wrong person. Check the highest visitor score on S1 (`eval_clips.py`) before the demo.
- **Side effect to watch:** with side views now embedded, a track that turns from frontal to side can trip the rule-6 reset (`decision.reset_disagree_cos` 0.25) and lose its frontal votes. The debug overlay shows resets per track ("embedding_jump").
