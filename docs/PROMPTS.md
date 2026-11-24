# Prompts

Notable prompts used to build CrabCam, the model that ran them, and what was
kept or rejected.

| When | Model / tool | Prompt | Outcome |
| --- | --- | --- | --- |
| Before 11/20 | Claude (claude.ai) | Design conversation and the Nov 20 review (five review points) | docs/DESIGN.md |
| 2026-11-20 02:39, overnight | Claude Code, Opus 5.5 (`claude-opus-5-5`), unattended, Windows 11 | "Overnight build: CrabCam attendance camera" (below) | This repo; see MORNING_REPORT.md for what was kept, what is partial |

Strategy behind the overnight prompt: hand over the challenge PDF and the
design as the only sources of truth with an explicit conflict order
(challenge > design > prompt); forbid questions and waiting; give milestones in
priority order with a check per milestone; require a decision log, a dev log
and a morning report so the night's choices can be reviewed and defended.

---

## Overnight build prompt (verbatim copy)

Overnight build: CrabCam attendance camera

You are building CrabCam overnight, alone. I am asleep and cannot answer anything until morning. Your job is to leave me a working, tested project folder plus a clear morning report. This prompt, the attached challenge instructions and docs/DESIGN.md are everything you get; nobody will clarify.

1. The goal

CrabCam is a face-recognition attendance app for an FRC team (the CrabBots). It is my entry for a software-lead challenge due Monday, November 23, 2026. The challenge requires:

recognizing a person standing still, facing the camera and walking past it;
a live demo in which a judge uploads one clear photo of a new person while the app runs, and the camera recognizes that person right away, with no retraining;
a project someone else can download and run, polished and easy to use;
a one-page write-up and an interview about my decisions. I must be able to explain every line, so write clear, commented, conventional code. Avoid clever tricks.

2. Sources of truth

You have two documents. Read both in full before writing any code.

The original challenge instructions, attached to this session as CrabBots_Software_Lead_Challenge.pdf. They define what must be true: the brief, the deliverables, the interview topics and the ground rules. Section 1 is my summary; when you need the exact wording, go back to the PDF.
docs/DESIGN.md, the pipeline design. It defines how CrabCam meets the challenge. It is binding, especially the "Review decisions, Nov 20" table and the decision-rule code in "Making walking-past work".

Copy the challenge PDF to docs/CHALLENGE.pdf so it stays with the project. If you can't see it attached, search the project folder and home folder for it. If it's still missing, work from Section 1 and say so in the morning report.

If docs/DESIGN.md is missing, search the project folder and home folder for crabcam-pipeline-design.md, copy it there, and continue. If you can't find it, rebuild from Section 5 and say so in the morning report.

How conflicts are settled:

The challenge wins over the design. If the design would miss a challenge requirement, meet the requirement and log the conflict in docs/DECISIONS.md.
The design wins over this prompt. Note any such conflict in docs/DECISIONS.md too.
When you're unsure whether a choice serves the challenge, reread the relevant line of the PDF and decide from that.

3. Operating rules for an unattended night

Never ask me anything, and never wait for confirmation, review or input. There is no one to answer. When something is ambiguous, pick the most reasonable option that fits the design, log it in docs/DECISIONS.md (decision, options, why), and keep going.
No step may stop the night. If something fails, try up to three different approaches or about 30 minutes, whichever comes first. Then use the fallback in this prompt, or stub it behind a clear interface. Log it under "Blocked / worked around" in the morning report and move to the next task. Come back to it at the end if time allows.
Never block on things that need a human: a person in front of the camera, recording volunteers, a password prompt, a GUI dialog, an OS permission popup, or an interactive command. Use non-interactive flags (-y, --yes, --no-input). Prepare scripts and checklists for the human steps instead.
Skip source control and publishing entirely. I'll handle that in the morning. Don't spend time on it, and don't let it hold anything up.
Keep the project runnable after every milestone. A half-finished feature goes behind a config flag, not into a broken main path.
Keep a running log in docs/DEVLOG.md: timestamped entries for what you tried, what broke, how you fixed it or worked around it, and any measured numbers. This becomes my "what failed and how I got past it" story for the interview, so be honest and specific.
Verify, don't assume. A task is done only when a test or a command you ran shows it working. Record the command and its key output in the devlog.
Manage time by priority (Section 6). If the night runs short, a solid judge workflow with tests beats a half-built eval suite.

4. Permissions and guardrails

You have my permission to install packages (uv, pip, npm), download models and datasets, and create, edit, move or delete any file inside the project folder. You may create the project folder and a Python environment.

Stay inside these guardrails; they protect me while I'm away:

Don't modify or delete anything outside the project folder, apart from normal package and model caches (for example ~/.insightface, ~/.cache).
Don't run commands that need sudo or a password. If a system library seems necessary, find a pip-installable alternative and log it.
Keep face images, video, the database and model weights only under data/ and models/, never in src/, tests/ or docs/. Faces are teammates' biometric data, mostly minors.
Don't upload or publish anything anywhere.
Don't use cloud face APIs, and don't send images anywhere.
Don't scrape random people's photos from the web. For test faces, use only what Section 7 allows.

5. Non-negotiable design rules

These come from the design review. Each needs a test.

Embeddings, not training. Use a pretrained detector and recognizer and a per-person gallery. No training or fine-tuning of any kind.
Per-person scores. A person's score is the best match across that person's photos, so two photos of one person never compete.
Voting rule. Accept only if the score is at or above T_ABS. When two or more people are enrolled, the top person must also lead the next person by LEAD. An empty roster makes no decisions and must not crash. A one-person roster uses the threshold only, plus a second agreeing frame.
Confirmation rules are configurable and comparable:
R1: one vote from a sharp frame at a stricter threshold.
R2: two votes for the same person at least 0.3 s apart, with none for anyone else in between.
R3: a vote from the pooled vector of at least 3 good frames.
Default to R2 until the eval says otherwise, and log that choice.
Attendance is written only on confirmation. The UI shows a provisional name (amber) before that, then green with a check-in toast.
Evidence reset. Clear a track's votes and pooled vector when its box overlaps another track's, when the track is re-acquired after being lost, or when a new embedding disagrees sharply with the track's running mean.
One row per person per meeting. Enforce UNIQUE(meeting_id, person_id) and write with an upsert. Meetings are unique per date, so a restart reopens today's meeting.
The upload only enrolls. No code path in enrollment or "Who is this?" writes attendance. After an upload, re-match the active tracks' recent embeddings against the new gallery. Any check-in still goes through rules 3–5.
No automatic gallery updates. The Review page may offer "Add this crop to <name>", applied only when a person clicks it.
Not building: settings dashboard, editable thresholds in the UI, liveness, phone networking extras. Thresholds live in config.yaml. The Live page gets a read-only debug overlay showing best score, runner-up, lead and track state.

6. Work plan, in priority order

Finish each milestone and run its checks before moving on.

M0. Project layout and notes

Create the crabcam/ layout from the design: pyproject.toml managed by uv, src/crabcam/, tests/, scripts/, docs/, config.example.yaml.
Add CLAUDE.md (architecture map, commands, the rules in Section 5, "faces stay in data/").
Add docs/DECISIONS.md, docs/DEVLOG.md, docs/EVAL.md.
Add docs/PROMPTS.md, and save a copy of this prompt into it.
Copy the challenge PDF to docs/CHALLENGE.pdf.

M1. Models working

Install insightface and onnxruntime. Load buffalo_l with only the detection and recognition modules. Embed the sample images InsightFace ships (for example insightface.data.get_image('t1')).
Check that every embedding is unit length, and that a face scores higher against itself (or its mirror image) than against a different face.
Mind color order: InsightFace's Python API takes BGR from OpenCV.
Fallback: if InsightFace won't install or load, use OpenCV's YuNet + SFace (the OpenCV Zoo ONNX files) behind the same Detector and Embedder interfaces, and log it.

M2. Camera smoke test (non-blocking)

Open camera 0 at 1920×1080 with MJPG requested. Measure real fps for 10 seconds, save one frame to data/, and log the results.
Try setting manual exposure. Log which controls worked on this OS.
If there's no camera, permission is denied, or it hangs, give up after a timeout and continue with video files. The whole app must also run with --source <video>.

M3. Core engine

Capture thread keeping only the newest frame, with a video-file source as well.
Detector wrapper with an optional doorway crop (region of interest in config) applied before downscaling.
ByteTrack via Roboflow's trackers package; fall back to a simple IoU tracker if it fails.
Quality score (size, Laplacian sharpness, yaw from landmarks), alignment and embedding on selected frames only.
Per-track pooled vector, the vote() function, confirmation rules R1–R3, evidence reset, one track per person.
Headless CLI: crabcam run --source X --headless prints check-ins as JSON lines.

M4. Storage

SQLite schema from the design: people, templates (vector, aligned crop path, model name, source), meetings (UNIQUE date), attendance (UNIQUE meeting and person; upsert), sightings.
Store the aligned crops so the gallery can be re-embedded if the model changes.

M5. Enrollment

Decode JPEG, PNG and HEIC (pillow-heif), apply EXIF orientation, convert to BGR, and shrink huge images.
No face: a clear error. Several faces: return the boxes so the UI can let the user pick (default: largest).
Quality warnings, embedding with mirror averaging, duplicate check, copy-on-write gallery swap, then re-match active tracks.
"Who is this?" endpoint that never writes attendance.

M6. Server and UI (the judge's workflow)

FastAPI app: MJPEG /video, WebSocket /events, REST routes for enroll, identify, people, attendance (manual mark present, remove, reassign) and CSV export.
Plain HTML, CSS and JS with no CDN and no build step.
Pages: Live (kiosk view with amber/green boxes, toasts, read-only debug overlay), People (drag-and-drop upload), Attendance, Review.
uv run crabcam starts everything and prints the URL.

M7. Tests, all runnable with uv run pytest:

Unit tests for every rule in Section 5: empty roster, one-person roster, near-tie with two people, two photos of the same person, threshold edges, evidence reset, R1/R2/R3 behavior.
Integration tests:
Upload writes no attendance.
Upload while a track is "in view" leads to exactly one row after confirmation.
Leaving, returning and restarting the app leaves still one row.
"Who is this?" writes nothing.
EXIF-rotated and HEIC uploads enroll correctly.
Build synthetic test video from allowed images: pan, scale and blur a face crop across frames so tests exercise detection, tracking and confirmation without a camera.

M8. Evaluation tooling (the human records the data later)

scripts/record_session.py: records raw 1080p video and writes a pass log (who, pass type standing/sideways/approaching/visitor, start, end) from simple keypresses. It must also accept a pass log written by hand afterward.
scripts/eval_clips.py:
Replays clips once per detector configuration and caches per-frame detections, quality scores and embeddings to disk.
Runs R1/R2/R3 on the cached data and tunes each to zero false check-ins on session S1.
Reports raw counts per pass type: correct check-ins, wrong names, visitor false check-ins, duplicate rows, time to check-in. Always include roster size.
Sorts every miss into one category: detector, crop, recognizer or decision rule.
scripts/compare_models.py: YuNet + SFace vs SCRFD + ArcFace on the same cached clips, at matched false check-ins.
scripts/bench.py: milliseconds per frame (detector) and per face (recognizer) on this machine.
Prove all of these run end to end on the synthetic video. If time allows, also download one ChokePoint sequence (Section 7), score each camera separately, and put the numbers in docs/EVAL.md, clearly labelled as a proxy.

M9. README and morning report

README:
Three-command quick start and how to run with --source.
Model license notes: InsightFace weights are for non-commercial research; YuNet is MIT and SFace is Apache 2.0.
The privacy note.
Fill in docs/DECISIONS.md.
Write MORNING_REPORT.md (Section 8).

7. Allowed test data

Sample images shipped with InsightFace or OpenCV, and frames from the synthetic videos you generate from them.
The ChokePoint dataset (https://arma.sourceforge.net/chokepoint/; files on Zenodo, record 815657). It is licensed for non-commercial research and personal experimentation. Download one sequence plus the ground truth only, keep it under data/, and cite it in docs/EVAL.md.
Nothing else. Real teammate data comes from my recording sessions later.

8. MORNING_REPORT.md

Put this at the project root. Write it last and update it as you go, so a crash still leaves a useful report.

Challenge checklist: every requirement and deliverable in the challenge PDF, each marked met, partly met or not met, with the evidence (a test, a command, a file).
Status by milestone M0–M9: done, partial or not started, each with the command that proves it.
How to run it now: exact commands.
Test results: pass/fail counts and anything skipped.
Blocked / worked around: each issue, what you tried, the fallback you chose, and what I should check.
Decisions I made for you: a short list pointing into docs/DECISIONS.md.
Measured numbers: camera fps, latency, synthetic and ChokePoint eval counts, each labelled with what it is.
What needs a human next, in order:
judge-workflow test with a real person;
recording sessions S1 and S2;
exposure A/B test in the real room;
README test on a teammate's machine;
anything else you couldn't verify.
Risks for Monday, most serious first.

Begin with M0 now. Don't stop until every milestone is done or the session ends. If everything is done early, harden: more tests, cleaner code and docs, and the "come back later" items from rule 2.

---

## How the overnight session ran (notes for the interview)

- **Model / tool:** Claude Code with Opus 5.5 (`claude-opus-5-5`), in VS Code on this
  Windows 11 laptop, unattended, with PowerShell, file edit and search tools. No
  subagents were used; one session did the whole build in milestone order.
- **What steered it:** this prompt; `docs/DESIGN.md` (binding, conflicts logged in
  DECISIONS.md); `CLAUDE.md`, written first as the standing rules (faces only in `data/`,
  thresholds only in config, the ten design rules, each with a test).
- **Verification habits it was told to follow ("verify, don't assume"):** every
  milestone closed with a command whose output went into DEVLOG.md; the UI was checked
  with headless Edge screenshots, not just HTTP 200s; evaluation numbers were
  sanity-checked against ground truth before being reported. That check caught a
  scoring bug (DEVLOG 03:30).
- **What it got wrong and fixed overnight** (details in DEVLOG.md): float rounding in R2's
  0.3 s gap; a test whose boxes never overlapped; a scoring window that let one pass's
  late check-in count against the next; no lead-in grace for check-ins just before an
  annotated pass; re-acquisition defined by time only (would never confirm anyone below
  2 fps); OpenCV models shared across threads without a lock; Review pre-selecting a
  person for "Add this crop".
- **What you (Alex) should still do with any AI tool:** ask for one module at a time with
  its interface and a test, and read every diff before keeping it (DESIGN.md, "Notes to
  keep around the build").
