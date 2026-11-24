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
