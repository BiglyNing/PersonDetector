# CrabCam: Attendance Camera Pipeline & Architecture

As of 2026-11-20, after the Nov 20 review. Markdown copy of the design doc (https://claude.ai/artifact/3APaPdJFpX44Nfz27zzAP8), saved so later chats in this project can build from it. Diagrams and the blur chart are given here as Mermaid and a table.

## Summary

Build an open-set face recognizer from pretrained models, and decide per tracked person rather than per frame. Each track's best frames are pooled into one embedding and matched against a gallery that updates the instant a photo is uploaded.

Three lines in the brief drive that design:

- **"Upload a clear photo… recognize that person right then."** There is no time to train per person, so recognition compares face embeddings to a gallery that updates instantly.
- **"Moving, such as walking past it."** Single frames of a walker are often blurred or turned away, so the system decides per tracked person, not per frame.
- **"Polished and easy to use" plus "a GitHub repo someone else could run."** One install command, models that download themselves, a browser UI, and no GPU needed at the demo.

Recommended stack: [InsightFace](https://pypi.org/project/insightface/) buffalo_l (SCRFD-10G detector, ArcFace ResNet-50 recognizer) on ONNX Runtime, [ByteTrack](https://trackers.roboflow.com/develop) for tracking, SQLite, and FastAPI serving a browser UI. Nothing needs training; spend the GPU servers on comparing models and calibrating the match threshold with clips of your own team.

Walking past is the hardest case and the least proven. It gets its own measured test: sideways and approaching walks, every pass counted, every miss traced to the detector, the crop, the recognizer or the decision rule.

## Review decisions, Nov 20

All five review points are accepted. Three are extended, and one exposed an error of mine: the YuNet license note. Each row names the smallest test that settles it before November 23.

| Review point | Verdict | What changed in this doc | Smallest test before 11/23 |
| --- | --- | --- | --- |
| 1. The single-frame path skipped the lead over the next person, and the 2 s re-check came after the row was written | Accepted, plus a third rule to compare | Scores per person, not per photo; an absolute threshold, plus a lead when two or more are enrolled; empty and one-person rosters handled; rows written only on confirmation; evidence reset when tracks cross | Replay S1 scores through R1 (single frame), R2 (two agreeing votes) and R3 (pooled), each tuned to zero false check-ins; compare correct walk-bys and time to check-in |
| 2. Test real sideways walk-bys; a 3 m face is about 23 px at the detector | Accepted | Sideways and approaching passes logged apart; every miss attributed; doorway crop before downscaling; "the camera wins walking" demoted to a hypothesis | On the same S1 sideways frames, full frame vs doorway crop: count passes with a detected face. Exposure A/B in the room with 4–5 volunteers |
| 3. Measure attendance outcomes, not scores | Accepted, plus a full roster and look-alike visitors | Tune on S1, freeze, test S2 once; a pass log counts every pass; raw counts with roster size | None needed: this is the protocol |
| 4. Compare models before training; fix the license notes | Accepted; my YuNet note was wrong | [YuNet is MIT](https://huggingface.co/opencv/face_detection_yunet/blob/main/README.md) and [SFace Apache 2.0](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/README.md); YuNet + SFace vs SCRFD + ArcFace at matched false check-ins; no training before 11/23 | The S1 miss attribution: if detector misses dominate, no recognizer change can help |
| 5. Judge's workflow first; UNIQUE rows; no automatic gallery updates | Accepted, except the debug overlay stays | Upload only enrolls; UNIQUE(meeting_id, person_id) and meetings keyed by date; human-confirmed "add this crop" in Review; settings page cut | Scripted run: upload while running, check in, leave, return, restart; expect exactly one row |

Where I push back, narrowly: a read-only debug overlay stays. It is how misses get attributed and how the rule is shown live in the interview; editable thresholds stay out, since they would break the freeze.

Re-matching people already in view after an upload also stays. It is camera evidence passing the same confirmation rule, and the scripted run in row 5 proves the upload alone writes nothing.

## What the brief forces

Each requirement in the challenge maps to one design decision, so every part of the pipeline can be defended by pointing at a line in the brief.

| The brief says | Design consequence |
| --- | --- |
| Track who showed up each week | One attendance row per person per meeting, enforced by UNIQUE(meeting_id, person_id), with first-seen time, score and a thumbnail as evidence |
| Recognize someone standing still, facing the camera | Checked in only when their score clears an absolute threshold and, with two or more enrolled, leads the next person |
| Recognize someone walking past | Track each face and pool its best frames' embeddings before deciding |
| Upload a clear photo, recognize that person right then | Upload only enrolls: the gallery swaps in memory with no retraining, and the live camera checks them in |
| Polished and easy to use | Browser UI, drag-and-drop enrollment, live name overlay, check-in toast, one-click fixes |
| A GitHub repo someone else could run | One install command, pinned versions, auto-downloaded models, a video-file mode for reviewers without a webcam |
| One-page write-up and an interview about your choices | A decision log, dev log and eval report kept from day one |

"Recognize that person" has two readings: enroll the photo and spot the person on camera, or identify who is in the photo. Build both buttons, **Add person** and **Who is this?**; they share every step except the last.

## Pipeline at a glance

Every decision is made per track, against a gallery that updates instantly.

```mermaid
flowchart TD
  subgraph Live["Live path - every frame"]
    A[Camera at the door<br/>1080p, short exposure, faces walk toward it] --> B[Capture thread<br/>keeps only the newest frame]
    B --> C[Detect faces - SCRFD-10G<br/>boxes + 5 landmarks on a 640-px copy]
    C --> D[Track - ByteTrack<br/>one ID per person across frames]
    D --> E[Quality gate<br/>size, sharpness, pose, skip bad frames]
    E --> F[Align + embed - ArcFace R50<br/>112x112 crop to 512-d vector, best frames]
    F --> G[Pool per track<br/>quality-weighted average of best embeddings]
    G --> H{Match + decide<br/>per-person score, threshold, lead, confirm}
    H -- confirmed --> I[Attendance record - SQLite<br/>one row per person per meeting, UNIQUE]
    I --> J[Live UI<br/>name on the box, check-in toast, CSV export]
  end
  subgraph Enroll["Enrollment - on upload"]
    U[Upload photo<br/>drag-drop, phone browser, or camera snap] --> N[Normalize<br/>fix EXIF rotation, decode HEIC, resize]
    N --> P[Detect + pick face<br/>warn on blur or pose, pick one if many]
    P --> Q[Align + embed<br/>same models as the live path]
    Q --> R[Duplicate check<br/>already enrolled? offer to add a photo]
    R --> GAL[(Gallery - NumPy + SQLite<br/>swapped instantly, people in view re-matched)]
  end
  GAL -- lookup --> H
  H -- no match --> REV[Review list<br/>unknown faces: assign or enroll]
  REV -- assign or enroll --> GAL
```

Detection runs on every frame, while embedding runs only on each track's best few frames. A new upload re-matches people already in view, so nobody waits for training.

## Live path: from walking past to a name in the record

Detection runs on every frame; embedding, the expensive step, runs only on each track's few best frames.

1. **Camera at the door.** A 1080p webcam near head height, where people walk toward it, with exposure locked short. Most walk-by failures are blur and pose, which no model can undo.
2. **Capture thread.** Reads frames nonstop and keeps only the newest. If processing falls behind, stale frames are dropped instead of piling up as lag.
3. **Detect faces (SCRFD-10G).** Runs on a 640-px copy of the frame and returns boxes, a confidence and 5 landmarks. The landmarks make alignment possible; the small copy keeps detection fast.
4. **Track (ByteTrack).** Links detections across frames by box overlap and a motion model, so each person keeps one track ID. Its second matching pass keeps low-confidence, often blurred, boxes attached to their track ([trackers docs](https://trackers.roboflow.com/develop)).
5. **Quality gate.** Scores each face on size, sharpness (variance of the Laplacian), yaw estimated from the landmarks, and detector confidence. A blurry side-on face gives a misleading embedding, so it is skipped rather than averaged in.
6. **Align and embed (ArcFace ResNet-50).** Warps the face to the standard 112×112 crop, cut from the full-resolution frame, then maps it to a 512-number vector. Embed at most about five frames per track, re-embedding only when a sharper frame arrives.
7. **Pool per track.** Keep a quality-weighted average of the track's best embeddings, re-normalized to unit length. Several imperfect views together beat any single one.
8. **Match and decide.** Score each person by their best-matching photo, so two photos of Alex never compete. Accept only above an absolute threshold and, with two or more people enrolled, with a lead over the next person. Otherwise the track stays "Scanning…" and ends as Unknown.
9. **Record attendance.** A confirmed match writes one row (person, meeting, first-seen time, score, thumbnail), guarded by UNIQUE(meeting_id, person_id). Re-entry and restarts only update last-seen.
10. **Notify the UI.** A WebSocket event shows a provisional name in amber, then green with a check-in toast once confirmed. Unknown tracks go to a review list with their best crop.

## Enrollment: upload a photo, recognized right then

Enrollment reuses the live pipeline's detector and recognizer, so a new person becomes matchable the moment their vector lands in memory: no restart, no training.

1. **Upload.** Drag-and-drop, file picker, a phone's browser on the same network, or a snapshot from the live camera.
2. **Normalize.** Apply the EXIF orientation, decode iPhone HEIC with [pillow-heif](https://pillow-heif.readthedocs.io/en/latest/pillow-plugin.html), convert to BGR and shrink huge images. Phone photos often store rotation only in EXIF, and a sideways face is easily missed: a classic live-demo failure.
3. **Detect and pick.** No face: say so plainly. Several faces: draw boxes and let the user click one, defaulting to the largest.
4. **Check quality.** Warn, don't block, when the face is small, blurry or turned, and show the aligned crop so the user sees what the model sees.
5. **Embed.** Align, embed the crop and its mirror image, and average the two vectors.
6. **Check for duplicates.** If the new vector matches someone already enrolled, ask "Same person as Alex (0.71)? Add as another photo?"
7. **Save and swap.** Write the person, vector and aligned crop to SQLite, then swap the in-memory gallery.
8. **Re-match people in view.** Re-score every active track's recent embeddings against the new gallery at once. The upload writes no attendance; a row appears only when live frames pass the same confirmation rule.

**Who is this?** runs steps 1–5, then matches against the gallery instead of saving, and never writes attendance. **Enroll from camera** captures 3–5 frames with the head turned slightly left and right; extra views help the walking case most, because uploads are frontal and walk-bys are not.

## Making walking-past work

Walking past fails for physical reasons first (blur, small faces, side-on poses), so fix the camera before tuning the software.

**Exposure is the biggest lever.** Someone crossing the view 3 m away moves about 640 px/s across a 1080p frame. Indoor auto-exposure often runs near 1/30 s, long enough to smear the face across a third of its width.

Exposure of 1/250 s cuts walk-by blur from 21 px to under 3 px (face crossing at 1.4 m/s, 3 m from a 1920-px-wide webcam with a 70° lens; face about 69 px wide):

| Exposure | Blur | Share of face width |
| --- | --- | --- |
| 1/30 s | 21.3 px | 31% |
| 1/60 s | 10.7 px | 16% |
| 1/125 s | 5.1 px | 7% |
| 1/250 s (recommended start) | 2.6 px | 4% |
| 1/500 s | 1.3 px | 2% |

Lock exposure near 1/250 s and raise gain to compensate; sensor noise costs far less accuracy than blur. FRC teams already do this for AprilTags: [PhotonVision's tuning guide](https://docs.photonvision.org/en/latest/docs/pipelines/input.html) says to keep exposure low and raise gain or brightness to cut motion blur. The chart is arithmetic, not a measurement, so confirm it with an exposure A/B in the real room.

**Distance sets face size.** With a 1080p webcam and a lens of about 70°, a face is about 103 px wide at 2 m, 69 px at 3 m and 41 px at 5 m. Aim for people to pass 1.5–3 m from the camera. At a 640-px detector input the 3 m face shrinks to about 23 px, so crop to the doorway before downscaling.

**Placement fixes pose.** A camera beside a hallway sees profiles; a camera facing the doorway, angled along the path, sees faces as people approach. Mount it near head height, tilted slightly down, with light on faces and no bright window behind them.

**Ask the webcam for MJPG.** Over USB 2.0, uncompressed 1080p manages only about 5 fps ([OpenCV forum](https://forum.opencv.org/t/writing-the-webcam-feed-to-a-lossless-1080p-30fps-video/12406)). Request MJPG and log the measured fps at startup.

**Trust a match only when it clearly wins.** Scores are per person, the best of that person's photos, so two photos of Alex never compete. The roster size decides which checks apply, and the confirmation rule is chosen by test:

```python
def person_scores(q, gallery):
    # best photo per person, so two photos of Alex never compete
    return {p: max(q @ t for t in photos) for p, photos in gallery.items()}

def vote(q, gallery):
    if not gallery:
        return None                    # empty roster: no decisions
    ranked = sorted(person_scores(q, gallery).items(), key=lambda kv: -kv[1])
    p1, s1 = ranked[0]
    if s1 < T_ABS:
        return None
    if len(ranked) > 1 and s1 - ranked[1][1] < LEAD:
        return None                    # near-tie with another teammate
    return p1                          # one-person roster: threshold only

# Confirmation rules under test; a row is written only when one fires:
#   R1  one vote from a sharp frame, at a stricter threshold
#   R2  two votes for the same person >= 0.3 s apart, none for anyone else
#   R3  one vote from the pooled vector of >= 3 good frames
# Clear votes and the pooled vector when boxes overlap, a track is
# re-acquired, or a new embedding disagrees with the track's running mean.
```

Start T_ABS inside the 0.30–0.45 cosine range [InsightFace reports](https://www.insightface.ai/guides/choose-face-recognition-model-and-evaluate) for its packs, and set LEAD from the gap between genuine and runner-up scores in S1. A one-person roster has no runner-up, as in the live demo if the judge enrolls into an empty app, so it leans on the threshold and a second vote.

**Attendance waits for confirmation.** The live box shows a provisional name in amber until a rule fires, and only then is a row written. A later re-check that disagrees flags the row in Review rather than silently keeping it.

**Not building: automatic gallery updates.** One mistaken update would attach the wrong face to a name for every future meeting. Review offers "Add this crop to Alex" instead, which a person confirms.

## Models and tools

Start from InsightFace's buffalo_l pack. InsightFace calls it the strongest open-source recognition pack it ships, it installs with plain pip, and it downloads its models on first use ([guide](https://www.insightface.ai/guides/choose-face-recognition-model-and-evaluate), [PyPI](https://pypi.org/project/insightface/)).

| Layer | Pick | Why | Alternatives weighed |
| --- | --- | --- | --- |
| Face detector | [SCRFD-10G](https://yakhyo.github.io/uniface/models/), in buffalo_l | 83.05% on WIDER Face Hard; 5 landmarks for alignment | SCRFD-500M (68.51% Hard) for slow laptops; [YuNet](https://huggingface.co/opencv/face_detection_yunet/blob/main/README.md) (MIT; runs at the image's own size, faces about 10–300 px); YOLO-face (AGPL-3.0) |
| Recognizer | [ArcFace ResNet-50](https://yakhyo.github.io/uniface/models/) trained on WebFace600K (w600k_r50) | 512-d vectors; 97.25% TAR at 1e-4 FAR on IJB-C | [AdaFace IR-101](https://github.com/mk-minchul/AdaFace) (97.66%, built for low-quality faces); [SFace](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/README.md) (Apache-2.0), benchmarked with YuNet as a pair |
| Tracker | [ByteTrack](https://trackers.roboflow.com/develop) from Roboflow's trackers package (Apache-2.0) | Keeps blurred, low-confidence boxes on their tracks | SORT (drops them); `sv.ByteTrack` ([deprecated](https://supervision.roboflow.com/latest/trackers/) since supervision 0.28.0); DeepSORT (appearance features unneeded) |
| Inference | ONNX Runtime | Same code on CPU, CUDA or Apple CoreML | PyTorch (bigger install) |
| Gallery search | NumPy matrix multiply | A team gallery is a few hundred vectors; one multiply covers it | FAISS or a vector database, built for millions |
| Records | SQLite, one file | No server, transactional, easy CSV export | Postgres (a server to run); Google Sheets (network in the hot path) |
| Server and UI | FastAPI plus static HTML and JS; MJPEG video, WebSocket events | No frontend build; works in any browser, including the judge's phone | Streamlit or Gradio (awkward for live video plus push events); React (build tooling) |
| Packaging | uv with a lockfile | One command installs pinned versions and runs | Docker (webcam access is painful on Mac and Windows) |

**Two library details save a day.** Load only what you need with `FaceAnalysis(allowed_modules=['detection', 'recognition'])`; buffalo_l also ships landmark and gender-age models ([model zoo docs](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)). Then call the detector and recognizer separately, so detection runs every frame and embedding only when you choose.

**Mind the color order.** AdaFace weights expect BGR input, while InsightFace's recognizers expect RGB, which its Python API handles for you ([AdaFace README](https://github.com/mk-minchul/AdaFace)). A swapped order quietly lowers every score, so unit-test each recognizer on a known same-person pair.

**License.** InsightFace's code is MIT, but its pretrained models are for non-commercial research only ([README](https://github.com/deepinsight/insightface)). The OpenCV Zoo lists [YuNet under MIT](https://huggingface.co/opencv/face_detection_yunet/blob/main/README.md) and [SFace under Apache 2.0](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/README.md). InsightFace's terms fit a student challenge; a permanent team install should re-check them or switch to YuNet plus SFace.

**Considered and rejected:**

- **A classifier trained on member photos** (Teachable Machine, a fine-tuned CNN): it needs retraining for every new person and cannot say "unknown", so it fails the live-demo test.
- **face_recognition (dlib):** an easy API, but [weaker on pose and surveillance-style footage](https://fullstackcv.github.io/playbook/face/) than ArcFace-class models.
- **Cloud face APIs:** a network dependency during the live demo, per-call cost, and teammates' faces sent to a third party.
- **Gait recognition:** enrollment needs walking video, not one photo.
- **Body re-identification** ([InsightFace PersonAnalysis](https://github.com/deepinsight/insightface/blob/master/python-package/docs/person_analysis.md)): body references are added only after a clear face match, and clothes change weekly, so it cannot help a first check-in.

## Software architecture

Run everything in one Python process with three threads and one shared in-memory gallery. The browser is only a client, so the vision engine can also run headless on a video file.

```mermaid
flowchart LR
  subgraph PROC["Python process - uv run crabcam"]
    CAP[Capture thread<br/>keeps only the newest frame] --> VIS[Vision worker thread<br/>detect, track, embed, decide]
    VIS --> WEB[Web server - FastAPI<br/>REST, MJPEG, WebSocket]
    VIS -- writes check-ins --> DB[(SQLite file<br/>people, meetings, attendance)]
    VIS -- reads --> GAL[(Gallery<br/>NumPy matrix, copy-on-write)]
    WEB -- on enroll --> GAL
    GAL -- persisted --> DB
  end
  CAM[USB webcam<br/>MJPG at 1080p, short manual exposure] --> CAP
  WEB <-->|video, events, REST| UI[Browser UI<br/>Live, People, Attendance, Review]
```

Arrows show who writes and who reads; only the web server ever replaces the gallery.

- **Threads, not processes.** ONNX Runtime does its heavy math outside Python's global interpreter lock, so three threads can share memory without the cost of multiprocessing.
- **Copy-on-write gallery.** Enrollment builds a new matrix and swaps one reference under a lock, so the vision worker never reads a half-written gallery.
- **Store crops, not just vectors.** Each template keeps its aligned 112×112 crop and the model's name. Vectors from different models are not comparable, so switching models means re-embedding stored crops, not re-collecting photos.

| SQLite table | Holds |
| --- | --- |
| people | id, name, role, active flag, created time |
| templates | person, 512-d vector, aligned crop, model name, source (upload, camera, or added in Review), quality |
| meetings | id, date (UNIQUE, so a restart reopens today's meeting), start and end time |
| attendance | meeting, person, first seen, last seen, best score, thumbnail, method (auto or manual); UNIQUE(meeting_id, person_id), written by upsert |
| sightings | every committed or unknown track with time, score and crop; feeds the Review page and evaluation |

**API and pages.** REST routes enroll (`POST /people`), identify (`POST /identify`), list and delete people, mark attendance by hand and export CSV. `GET /video` streams annotated MJPEG and `/events` is the WebSocket. Pages: Live (kiosk view), People, Attendance (with Mark present), Review (unknowns, undo, reassign, add a crop to a person). Live carries a read-only debug overlay (best score, runner-up, lead, track state); thresholds stay in config, frozen after tuning.

```text
crabcam/
├── README.md            three-command quick start, demo GIF, license notes
├── pyproject.toml       dependencies; uv.lock pins exact versions
├── config.example.yaml  camera, exposure, thresholds, model pack
├── CLAUDE.md            standing instructions for AI assistants
├── docs/                DECISIONS.md  DEVLOG.md  PROMPTS.md  EVAL.md
├── src/crabcam/
│   ├── capture.py  detect.py  track.py  quality.py  embed.py
│   ├── gallery.py  decide.py  enroll.py  attendance.py  db.py
│   ├── server.py   events.py
│   └── web/        index.html  app.js  style.css   (no CDN, no build step)
├── scripts/             eval_clips.py  calibrate.py  bench.py
└── tests/               decision rules, EXIF and HEIC enrollment, gallery swap
```

**Runs on someone else's machine.** `uv run crabcam` installs the pinned dependencies, downloads models on first run and opens the browser. `--source clip.mp4` replays a video instead of a camera, so a reviewer without a webcam still sees it work. Keep `data/` in `.gitignore` so no face or database reaches GitHub.

## Measure attendance; compare models, don't train

No training is needed, and fine-tuning would likely hurt. The brief rules out per-person training, and tuning a web-scale model on a few dozen teammates invites overfitting, so spend GPU hours on measurement. On the server, swap onnxruntime for onnxruntime-gpu and keep only one of the two installed.

1. **Enroll like the demo.** One phone photo per volunteer. Enroll every consenting teammate, walkers or not, so the roster matches a real meeting, and note its size.
2. **Record two sessions.** S1 tunes and S2 tests, on different days if possible, otherwise at different times and lighting. Each volunteer stands, walks past sideways and walks toward the camera; never-enrolled visitors do the same, a sibling if possible.
3. **Log every pass.** A pass log (who, type, start, end) is the denominator, so passes with no detected face still count. Save the raw 1080p video, so every software variant replays the same frames.
4. **Attribute every miss.** Detector (no face found), crop (faces found, none usable), recognizer (usable crop, wrong or weak top match) or decision rule (right top match, never confirmed).
5. **Change one thing at a time on S1, then freeze.** Re-run the same S1 frames after each change, and run S2 once per frozen configuration.

| Count, per session (with roster size) | Reported as | Target |
| --- | --- | --- |
| Correct check-ins, standing | x of n passes | All |
| Correct check-ins, sideways walk-by | x of n passes | Report it |
| Correct check-ins, approaching walk | x of n passes | Report it |
| Wrong names: an enrolled person checked in as someone else | Count | 0 |
| Visitor false check-ins | x of n visitor passes | 0 |
| Duplicate attendance rows | Count | 0 |
| Time to check-in, from pass start | Median and worst, seconds | Under 1 s standing |
| Demo-laptop latency | ms per frame (detector), ms per face (recognizer) | Report it |

Tune toward misses: a missed check-in costs one tap on Mark present, while a wrong name silently corrupts the record. Zero is a count, not a rate: 0 false check-ins in 20 visitor passes still allows a true rate near 15% (the rule of three, 3/n). Visitor passes are what [NIST](https://pages.nist.gov/frvt/html/frvt1N.html) calls non-mated searches, and FPIR counts those with any candidate above threshold.

**Compare models on the same frames.** Tune YuNet + SFace and SCRFD + ArcFace on S1 to zero false check-ins, score both on S2, and time both on the demo laptop. Start SFace at the [OpenCV tutorial's](https://docs.opencv.org/5.0/tutorials/dnn/dnn_face/dnn_face.html) 0.363 cosine threshold, and lower YuNet's 0.85 default score threshold for blurred faces. YuNet runs at the image's own size, so feed it the doorway crop at full resolution; only someone within about a metre exceeds its 300 px limit.

[ChokePoint](https://arma.sourceforge.net/chokepoint/) can stand in before S1 exists, but score each camera separately: its three cameras were placed so one would likely catch a near-frontal face, and CrabCam has one. Run the live demo on the laptop itself, so venue Wi-Fi cannot break it.

## Failure modes and mitigations

Most demo-day failures come from inputs and setup, not model accuracy, so test each of these paths on purpose before Monday.

| Failure | What you'd see | Mitigation |
| --- | --- | --- |
| Phone photo rotated only in EXIF | "No face found" on a good photo | Apply the EXIF orientation before detecting |
| iPhone HEIC upload | Decode error | Register pillow-heif with Pillow |
| Webcam stuck near 5 fps | Choppy video, missed walkers | Request MJPG; log measured fps at startup |
| Small faces at the detector | Sideways walkers never detected | Crop to the doorway before downscaling |
| Motion blur | Walkers never check in | Short manual exposure, more gain, more light |
| Window or doorway behind people | Dark faces, low scores | Move the camera or light the faces |
| Two teammates score almost the same | A wrong name | Per-person scores and a lead over the next person |
| Two people cross and swap IDs | Evidence mixes two people | Reset evidence on overlap or an embedding jump; one track per person |
| App restarts mid-meeting | Duplicate rows | UNIQUE(meeting_id, person_id); meetings keyed by date |
| Model or color-order mismatch | Every score oddly low | Store the model name per template; unit-test a known pair |
| A photo held up to the camera | A no-show gets checked in | InsightFace's optional RGB liveness add-on ([README](https://github.com/deepinsight/insightface)) |
| Venue Wi-Fi down | UI or models fail to load | Models cached, JS and CSS vendored, nothing remote |
| Laptop too slow | Lag builds up | Newest-frame capture, smaller detector, fewer embeddings |

Liveness waits until after the 23rd. If asked about spoofing, say plainly that a held-up photo can check someone in, and that InsightFace's RGB liveness add-on is the next step.

**Privacy is part of the design.** The system stores biometric data about teammates, most of them minors. Make enrollment opt-in with mentor sign-off, keep everything on the laptop, store vectors and check-in thumbnails rather than video, and give each person a delete button.

## Build order to November 23, and interview prep

Build the judge's workflow first, then measure, then polish. The order matters more than the days; skip any step already done.

**Fri 11/20: the judge's workflow, end to end**

- [ ] Upload a new person while the app runs; the upload only enrolls
- [ ] The live camera confirms them under the new rule, and one attendance row appears
- [ ] They leave and return, then the app restarts: still exactly one row
- [ ] Who is this? writes nothing; empty and one-person rosters behave
- [ ] Manual correction: Mark present, remove, reassign
- [ ] Pass-log script and raw 1080p recording ready for S1

**Sat 11/21: measure on S1**

- [ ] Record S1 (standing, sideways, approaching, visitors) and the exposure A/B in the real room
- [ ] Baseline replay; attribute every miss
- [ ] One change at a time on the same S1 frames: doorway crop, then R1 vs R2 vs R3
- [ ] A teammate installs from the README alone on a clean machine

**Sun 11/22: freeze, test, write**

- [ ] Freeze settings; record S2 and run it once
- [ ] YuNet + SFace vs SCRFD + ArcFace on S2, each tuned to zero false check-ins on S1; laptop latency
- [ ] One-page write-up with the before/after table; backup demo video; rehearse

**Mon 11/23: due.** Fixes only, then submit.

**After the 23rd:** settings dashboard, automatic gallery updates, liveness.

If volunteers are free on only one day, record S1 and S2 hours apart under different lighting, and say so in the write-up.

### Notes to keep around the build

The interview asks what you set up to steer the work; these five files are that answer.

| File | What goes in it |
| --- | --- |
| CLAUDE.md | Instructions for AI assistants: architecture map, commands, rules such as "thresholds live in config" and "never commit faces" |
| docs/DECISIONS.md | One entry per decision: context, options, choice and why; seed it from the Models table |
| docs/DEVLOG.md | Dated notes on what you tried, what broke and how you fixed it: your "what failed" answer |
| docs/PROMPTS.md | Notable prompts, the model you used, and what you kept or rejected |
| docs/EVAL.md | Pass log, miss attribution, before/after counts on the same S1 frames, frozen S2 counts with roster size |

With AI tools, hand over this design and CLAUDE.md, ask for one module at a time with its interface and a test, and read every diff. The rules require you to explain everything you submit, so never merge code you can't explain.

### One-page write-up outline

1. The problem and its three constraints, in two sentences
2. The pipeline diagram, with one line per stage
3. Three decisions and their trade-offs: embeddings over training, per-track pooling, exposure and placement
4. One measured failure and fix: the same S1 walks before and after the change, then the frozen S2 counts with roster size
5. Limitations and next steps

## Sources

- [InsightFace on PyPI](https://pypi.org/project/insightface/): version 2.1, install notes, code and model licenses
- [InsightFace: choosing a recognition model](https://www.insightface.ai/guides/choose-face-recognition-model-and-evaluate): packs, threshold range, 1:N metrics
- [InsightFace 1.0 tutorial](https://www.insightface.ai/guides/insightface-1-0-tutorial): base install needs no compiler
- [InsightFace README](https://github.com/deepinsight/insightface): license, 2026 releases, liveness add-on
- [InsightFace model zoo docs](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md): `allowed_modules`, loading models directly
- [InsightFace PersonAnalysis docs](https://github.com/deepinsight/insightface/blob/master/python-package/docs/person_analysis.md): when body references are added
- [UniFace model table](https://yakhyo.github.io/uniface/models/): SCRFD, ArcFace and AdaFace benchmarks
- [AdaFace README](https://github.com/mk-minchul/AdaFace): low-quality focus, BGR input
- [YuNet README, OpenCV Zoo](https://huggingface.co/opencv/face_detection_yunet/blob/main/README.md): MIT license, faces of about 10–300 px, runs at the image's own size
- [SFace README, OpenCV Zoo](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/README.md): Apache 2.0 license
- [OpenCV DNN face tutorial](https://docs.opencv.org/5.0/tutorials/dnn/dnn_face/dnn_face.html): default YuNet and SFace files and thresholds
- [OpenVINO face recognition demo](https://docs.openvino.ai/2023.3/omz_demos_face_recognition_demo_python.html): the same gallery-of-embeddings approach
- [NIST FRVT 1:N](https://pages.nist.gov/frvt/html/frvt1N.html): FPIR and FNIR definitions
- [Roboflow trackers](https://trackers.roboflow.com/develop): ByteTrack, Apache-2.0
- [supervision ByteTrack deprecation](https://supervision.roboflow.com/latest/trackers/)
- [ChokePoint dataset](https://arma.sourceforge.net/chokepoint/): contents, camera rig and licence
- [PhotonVision camera tuning](https://docs.photonvision.org/en/latest/docs/pipelines/input.html): exposure and motion blur
- [OpenCV forum: 1080p over USB 2.0](https://forum.opencv.org/t/writing-the-webcam-feed-to-a-lossless-1080p-30fps-video/12406)
- [Face recognition playbook](https://fullstackcv.github.io/playbook/face/): alignment, dlib trade-offs
- [pillow-heif Pillow plugin](https://pillow-heif.readthedocs.io/en/latest/pillow-plugin.html)

Face sizes and blur figures are computed from stated assumptions: a 1920-px-wide frame, a 70° horizontal field of view, a 15 cm face and a 1.4 m/s walk.

## Sideways upgrade, Nov 24

Added by the second unattended night (Claude Code, Opus 5.5). Goal: more correct check-ins
for people walking past sideways, with no wrong names. **Everything below is behind a
switch, and `profile: baseline` (the Nov 20 pipeline exactly) stays the default** until real
footage from the CrabBots room has been run through the same tools. Measurements and the
per-pass differences are in docs/EVAL.md; every judgment call is in docs/DECISIONS.md (D27-D43).

### Step 0: what detail can the detector use?

SCRFD-10G's ONNX input is `[1, 3, ?, ?]`: symbolic. InsightFace 2.1 only forces a size for
fixed-shape models, so any width and height that are multiples of 32 are honoured. Checked
on the loaded model by recording the tensor inside `SCRFD.forward`, and through the running
app (`/api/status` → `detector_input`). On this laptop, for a 1080p frame: 640x640 74 ms,
640x384 39 ms (same face scale, no padding), 1280x736 155 ms, 1920x1088 (native) 334 ms.
So the live path can use a frame-shaped input, and the rescan can search at native
resolution directly; tiles are implemented and tested but not needed.

### Diagnosis first: versions A, B, C

`scripts/diagnose_passes.py` runs every pass in a pass log three ways:

| Version | What it is | If only this one names the person |
| --- | --- | --- |
| A, live | today's pipeline, dropping the frames it can't keep up with on this machine (simulated from measured detector times) | (baseline) |
| B, decide at the end | every frame at the live detector size, all gated crops kept, one more decision when the track ends | waiting for more evidence is enough |
| C, rescan | the pass's frames searched again at native resolution with zoom crops, then decided | detail or detection is the problem |

Plus the **clearest-crop check**: the most usable correctly aligned crop of the pass (from
either detector, gated or not), embedded like an enrollment photo. If it fails, it's a
recognition limit (angled enrollment helps, a longer buffer doesn't); if it is recognizable
but the quality gate rejects it, the gate is the blocker. It also compares frame choice:
the single most usable frame vs five spread in time vs the five most usable. Pass types:
standing, approaching, crossing with a glance, crossing in sustained profile; crossing
passes are reported per walking direction.

### The switches

```mermaid
flowchart TD
  CAP[Capture thread<br/>every frame] -->|newest frame| VIS[Vision thread<br/>live path]
  CAP -->|every frame, never blocks| BUF[(Frame buffer<br/>JPEG bytes in memory<br/>one memory limit)]
  VIS -->|results| WIN[Activity windows<br/>triggers]
  WIN -->|pin frames, queue job| Q[(Job queue)]
  VIS -->|track ended unconfirmed| Q
  Q --> WRK[Second-look worker<br/>own ONNX sessions, 4 threads<br/>yields to the live path]
  BUF --> WRK
  WRK -->|same vote + confirmation| LATE[Late check-in<br/>same UNIQUE upsert<br/>method second_look + delay]
```

| Switch | Where | What it does |
| --- | --- | --- |
| `frame_shaped_input` | live | detector input 640x384 for a 16:9 frame instead of 640x640: same face sizes, ~half the detector time, so more frames processed |
| `usable_frame_score` | live + rescan | one score per frame: size x sharpness x sqrt(cos yaw) x landmark fit x detector confidence. The landmark fit (RMS misfit of the 5 points to the ArcFace template after the best similarity transform) catches profiles and bad landmarks; the gentler turn factor lets a sharp three-quarter view beat a blurry frontal one |
| `mirror_live` | live + rescan | each crop's embedding averaged with its mirror image's, as enrollment already does |
| `weak_track_dets` | live | boxes down to 0.25 confidence reach the tracker (ByteTrack's second pass keeps blurred profiles on their track); the embedding gate (`min_det_score` 0.5) is unchanged |
| `decide_at_end` | worker | a track keeps its gated crops (since its last reset, max 40); if it ends unconfirmed, the worker embeds the unembedded ones (max 16, most usable first) and replays all of them through the same vote and confirmation rule |
| `rescan` | capture + worker | the background second look (below) |
| `zoom_crops` | worker | inside the rescan, re-detect on a full-resolution crop (2.2x the face, 256x256 input) around each face for better landmarks, and around each track's predicted position on in-between frames |
| `angled_enrollment` | UI + API | "Add turned-head photo" per person (refused if it looks more like someone else); Review offers rescan walk-by crops with "Add this walk-by crop to <name>", only on a click |

### How rescans are triggered

An **activity window** runs from the first sign of activity (a detection of any strength, a
track, or motion in the doorway region by frame differencing on a 160-px grey copy) to 1 s
after the last, padded 0.5 s on both sides. Its frames are pinned as it grows. When it
closes it is queued if anything in it was not recognized live:

- a detection, even a weak one, that never belonged to a confirmed track *segment* (a
  segment ends at an evidence reset; this covers every track that ended unconfirmed), or
- motion that no confirmed person explains (a blob more than 1.5 face widths from every
  confirmed face: someone the live path never detected).

A window is never skipped because someone in it was recognized. Inside the rescan, faces on
a live-confirmed segment are skipped **per face**, and a rescan track that names someone the
live path confirmed on a different box at the same moment is dropped as a conflict.

The rescan: full-resolution search every 2nd frame, limited to where there was motion or a
live detection; zoom crops; a centre-distance tracker that tolerates gaps (a small fast face
moves more than its own width between search frames, so IoU can't link it); the same quality
gate; up to 12 embeddings per track (most usable, at least 0.1 s apart); vote and confirm
with `rescan.t_abs / lead / rule` (default: the live values).

### Memory and drops

Frames are JPEG bytes in memory, never on disk. **One limit** (`rescan.memory_mb`, 400 MB)
covers the rolling history (6 s) and every queued job. A queued window pins its frames, so
they survive however long it waits. Over the limit: unpinned history older than the newest
second is trimmed first; then the oldest queued job is dropped **as a whole**, logged as a
warning and listed in `/api/status` → `second_look.dropped_passes` with its time span
(nothing disappears silently). The worker uses its own ONNX sessions with 4 threads, pauses
while the live path has unconfirmed tracks (never more than 2 s at a time, so the queue
drains between arrivals), and writes late check-ins through the same
`UNIQUE(meeting_id, person_id)` upsert with `method = 'second_look'` and the delay. Someone
already present only gets `last_seen` updated. The UI shows a green "checked in (late)" toast.

### Why baseline stays the default

Every number tonight comes from stand-in data: synthetic clips made from sample photos
(which cannot show a real side view) and ChokePoint (real faces, but people walking towards
the cameras, enrolled from the same session). None of it shows how this camera, in this
room, recognizes CrabBots teammates walking past in profile. The switches only become the
default after `diagnose_passes.py` and `eval_switches.py` run on real clips and show
recovered misses, no broken passes and no visitor named.
