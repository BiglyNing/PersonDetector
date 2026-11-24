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

## Night 2 (Nov 24): sideways walk-bys, prompt (verbatim copy)

Model: Claude Opus 5.5 in Claude Code (VS Code extension), unattended. The prompt was
pasted as the whole first message; CLAUDE.md was loaded automatically as standing
instructions. Line breaks as pasted (the original's bullet markers were lost in pasting).

````text
Overnight session 2: better sideways walk-bys for CrabCam

You are improving CrabCam overnight, alone. I am asleep and cannot answer anything until morning. CrabCam already exists in this project folder. Tonight's goal: more correct check-ins for people walking past the camera sideways, with no wrong names, and the evidence to choose the demo settings. Tomorrow I record the demo video on this same machine.

Work in this order: first find out why sideways passes fail, then build the fixes that evidence supports, behind switches I can flip after testing on real footage tomorrow.

1. Read before you change anything
The challenge PDF, docs/CHALLENGE.pdf (also attached as CrabBots_Software_Lead_Challenge.pdf). It defines what must be true and wins any conflict.
docs/DESIGN.md, the pipeline design. It wins over this prompt, except where this prompt explicitly adds something new.
What exists now: MORNING_REPORT.md, docs/DEVLOG.md, docs/DECISIONS.md, config.yaml and the code. Build on what's there. Don't rewrite working parts.

Log every conflict or assumption in docs/DECISIONS.md. If a file is missing, search the project folder, work from what you have, and say so in the morning report.

2. Operating rules for an unattended night
Nobody can answer you tonight.
Never use AskUserQuestion or any other tool, prompt or menu that waits for a reply.
Never stop a turn to ask a question, offer choices, or request confirmation, approval or review.
Don't enter plan mode or wait for a plan to be approved.
When something is ambiguous, pick the most reasonable option, log it in docs/DECISIONS.md (decision, options, why), and keep working.
No step may stop the night. On a failure, try up to three different approaches or about 30 minutes, then fall back, stub it behind a switch, or skip it. Log it under "Blocked / worked around" and move on. Come back at the end if time allows.
Never block on anything that needs a human: a person in front of the camera, a password, a GUI dialog, an OS permission popup, an interactive command. Use non-interactive flags.
Skip source control and publishing entirely. I'll handle that.
The judge workflow must keep working at every step: upload a photo while the app runs, the camera recognizes the person, exactly one attendance row, re-entry and restart still one row, "Who is this?" writes nothing. Run those tests after every change.
Every new behavior goes behind a config switch. Add one setting, profile: baseline | upgraded, that turns all of tonight's changes on or off at once. Leave baseline as the default. I'll choose the demo settings after testing on real footage tomorrow.
Keep a running log in docs/DEVLOG.md: timestamped, with what you tried, what broke, how you got past it, and measured numbers. This becomes my interview story, so be honest and specific.
Verify, don't assume. Done means a test or command you ran shows it working; record the command and its key output.
No physical changes are possible. Don't plan around moving the camera or changing the lighting.

3. Permissions and guardrails
You may install packages, download models and datasets, and create, edit or delete files inside the project folder.
Nothing outside the project folder except normal package and model caches.
No sudo or password-requiring commands.
No video or face images written to disk, except under data/ for test clips you generate or download. The live frame buffer lives in memory only.
Don't upload or publish anything. No cloud face APIs.
Test faces only from: sample images shipped with InsightFace or OpenCV, synthetic clips you generate from them, and ChokePoint (Section 7).

4. What counts as better
Correct check-ins are the main target. Slower recognition is acceptable for hard walk-bys, as long as all of these hold:
Capture never falls behind: the camera's frames are still captured at its full rate for anything that needs a second look.
The live preview and photo upload stay responsive.
Clear standing check-ins stay quick: median no slower than baseline plus 0.5 s.
Difficult walk-bys get a name soon after the person leaves: median under 10 s, worst under 30 s, with one person at a time.
The background queue drains between arrivals.
Zero wrong names and zero visitor false check-ins, always.

5. Step 0: what detail can the detector really use?
Print the detector ONNX file's input shape:
    import os, onnxruntime as ort
    path = os.path.expanduser("~/.insightface/models/buffalo_l/det_10g.onnx")
    print(ort.InferenceSession(path).get_inputs()[0].shape)
If height and width are symbolic (names or ?): larger and non-square inputs work. Keep both sides multiples of 32.
If they're fixed numbers, for example 640×640: InsightFace silently ignores a larger requested size, so "use 1280" gives no extra detail. Get detail instead by feeding the fixed-size input crops of the original full-resolution frame: a doorway region, overlapping tiles, or zoom crops around faces.
Either way, confirm through the running app, not just the config:
the size actually used;
that face boxes and landmarks from crops and tiles map back to the right places in the full frame.
Add tests for both.

6. Phase 1: diagnose before building
Build an offline replay tool, scripts/diagnose_passes.py. It takes a clip and a pass log, and runs the same passes through three versions:
A. Live: the current pipeline as it runs today, dropping frames it can't keep up with.
B. Decide at the end: process every frame at the live detector size, keep every face crop the live path would have found, and make the decision when the track ends, using all of them.
C. Rescan: search the original full-resolution frames at the highest useful detail (larger input if Step 0 allows, otherwise doorway crops or tiles), including frames where no face was found, then decide.
Also run one check per pass: take the clearest correctly aligned face crop from the pass, wherever it came from, and score it against the gallery.
Per pass, report:
found by A, B or C;
best score;
top match;
the margin over the runner-up.
How to read the results:
B succeeds where A fails: waiting for more evidence may be enough.
Only C succeeds: detail or detection is the problem; build the background rescan.
The clearest aligned crop still fails: it's a recognition limit, which angled enrollment addresses. A longer buffer won't help.
Separate pass types in the pass log and in every report:
standing;
approaching;
crossing while glancing at the camera;
crossing in sustained profile.
Report crossing passes for walking left and walking right separately.
Run the diagnosis on the stand-in data from Section 7 and write the results to docs/EVAL.md, labelled as stand-in. The stand-in data probably can't settle the sustained-profile question. So build Phase 2 completely regardless, and make the same tool the first thing I run on real clips tomorrow.

7. Stand-in data (there are no real clips yet)
Synthetic clips from sample faces: pan, scale and blur a face across frames, including faces 20–40 px wide. They test detection range, tracking, triggers and coordinate mapping. They cannot create real side views; say so.
ChokePoint (https://arma.sourceforge.net/chokepoint/, files on Zenodo record 815657). It's licensed for non-commercial research and personal experimentation. If it isn't already under data/, download one sequence plus ground truth. It is real doorway footage. Score each camera separately, never best-of-three: CrabCam has one camera. Cite it in docs/EVAL.md.
Neither one shows how well my camera recognizes my teammates in sustained profile. Every number from them is a stand-in.

8. Phase 2: build, each behind its own switch
8.1 Fast path (live)
Frame-shaped detector input, if Step 0 allows: 640×384 instead of 640×640. Same face sizes, no wasted padding, less work.
Better frame choice. Don't simply pick the least-turned frame: a sharp three-quarter view can beat a blurry frontal one. Combine into one usable-frame score:
sharpness;
face size;
head turn;
alignment quality (landmark consistency);
detector confidence.
Then compare the best usable frame against several frames spread out in time across the track, and record which wins in the diagnosis.
Mirror-averaged live embeddings: average each crop's embedding with its mirror image's, as enrollment does.
Keep weak detections in tracking: lower the detector confidence used for tracking only, so blurred profiles extend tracks. The quality gate for embedding stays as strict as before.
Decide at the end (version B): when a track ends unconfirmed, make one more decision using all of its collected crops, under the same voting and confirmation rules.
8.2 Background rescan (version C)
Frame buffer:
keep recent captured frames in memory with timestamps, as compressed JPEG bytes;
never write them to disk;
one shared memory limit covers the live buffer and every queued job together.
What triggers a rescan, as activity windows (from the first sign of activity to 1 s after it ends, padded 0.5 s):
a track that ended unconfirmed;
any detection, even low-confidence, that never became a confirmed track;
motion in a configurable doorway region (frame differencing on a small grayscale copy), for faces the live path never detected.
Never skip a window because one person in it was recognized. If Alex is confirmed while an unknown teammate walks beside him, the window is still rescanned. Skip work per face, not per window: inside the rescan, faces whose tracks are already confirmed can be skipped, but everything else is processed.
Queued frames must survive the wait. When a window is queued, its frames are pinned to the job, so they can't expire from the rolling buffer while the job waits. If the shared memory limit forces a drop, drop a whole job explicitly. Record it as a dropped pass, with its time window, in the log and the morning report. Nothing may disappear silently.
Processing a window:
detect at the highest useful detail from Step 0;
zoom crops: re-run the detector on full-resolution crops around found faces;
track within the window and apply the quality gate;
embed the usable frames, capped per track;
pool, vote and confirm with the rescan's own thresholds in config (start equal to the live path's).
Late check-ins:
written through the same UNIQUE(meeting_id, person_id) upsert, with method = 'second_look' and the delay in seconds;
sent to the UI as a "late check-in" event;
a person already present only updates last-seen.
CPU sharing:
the rescan's ONNX sessions use fewer threads (configurable);
it yields while the live path has active tracks;
it must still drain the queue between arrivals. Report the queue's peak length and drain time.
8.3 Optional, after everything above: angled enrollment
People can upload extra photos (for example, head turned about 45°) at enrollment.
Review gets "Add this walk-by crop to <name>", applied only when a person clicks it.
People with only a frontal photo must behave exactly as before. Per-person scoring takes each person's best-matching photo.
8.4 Not tonight
Swapping the recognizer model.
Automatic gallery updates.
Liveness.
A settings dashboard.
Anything physical.

9. Measure, pass by pass
Baseline first: with profile: baseline, record on this machine:
live fps;
milliseconds per stage;
standing check-in time;
every pass's outcome on the stand-in clips.
Then each switch alone, then all together, on the same passes. Report raw counts per pass type and direction:
correct check-ins as "x of n";
wrong names;
visitor false check-ins;
duplicate rows;
median and worst time to a name;
live fps;
queue peak and drain time;
dropped passes.
A per-pass difference list against baseline, not just totals:
which misses were recovered;
which previously correct passes broke;
whether any visitor received a name.
Include a switch in profile: upgraded only if, on the stand-in data:
it meets every condition in Section 4;
it breaks no previously correct pass;
it gives no visitor a name;
all tests pass.
The default stays baseline regardless.

10. Tests to add
All runnable with uv run pytest:
Detector input: the size actually used, plus correct mapping of boxes and landmarks from crops and tiles back to the full frame.
Frame choice: a sharp three-quarter view outranks a blurry frontal one under the usable-frame score.
Mirror averaging gives a unit-length embedding.
Decide at the end: an unconfirmed track that has enough evidence across all its crops gets confirmed once, with exactly one row.
Recognized neighbour: a window where one person is confirmed and another is never detected live still gets rescanned, and the second person can be found.
Late job: a job that waits longer than the rolling buffer still has its frames. A forced drop is recorded as a dropped pass, never lost silently.
Memory: the shared limit holds; nothing is written to disk.
Late check-ins: a late check-in for someone already present leaves exactly one row; after a restart, exactly one row.
Angled enrollment: a frontal-only person scores the same with it on or off.
Judge workflow passes under both profiles.

11. Priority if time runs short
Step 0, including the coordinate-mapping check.
The diagnosis tool with versions A, B and C, run on the stand-in data.
The profile switch, frame-shaped input and decide-at-the-end (version B), with tests.
The background rescan (version C), including the neighbour and late-job fixes, with tests.
Better frame choice, mirror averaging, weak detections in tracking, zoom crops.
Pass-by-pass measurement and the morning report.
Angled enrollment.

12. Documentation
Append a section "Sideways upgrade, Nov 24" to docs/DESIGN.md. Cover the diagnosis method, what each switch does, how rescans are triggered, how memory and drops work, and why baseline stays the default until real footage is tested.
Put all numbers and the per-pass differences in docs/EVAL.md.
Update the README's run instructions and config notes, including the profile setting and the diagnosis tool.

13. MORNING_REPORT.md
Rewrite it at the project root. Update it as you go, so a crash still leaves a useful report.
What changed tonight, and confirmation that baseline is still the default.
Step 0 result: the detector's real input shape, and how extra detail is obtained.
Diagnosis: what A, B, C and the clearest-crop check showed on the stand-in data, and what that suggests. Say plainly what stand-in data can't tell us.
Per-pass difference list: recovered misses, broken passes, visitor names.
Measured numbers on this machine: live fps, standing check-in time, time to a name for walk-bys, queue peak and drain time, dropped passes.
Test results: pass/fail counts and anything skipped.
Blocked / worked around, and decisions made for me, pointing into docs/DECISIONS.md.
Tomorrow's real-footage test:
exact commands to record passes with a pass log: standing; approaching; crossing with a glance and in sustained profile, each walking left and right; visitors;
the commands to run the diagnosis tool and compare baseline against upgraded on them;
the rule for choosing: switch to upgraded only if it recovers misses, breaks no correct pass and names no visitor.
Recording script for the demo video, for either profile. Takes:
standing check-in;
approaching walk;
sideways walk, showing a late check-in arriving if upgraded is used;
judge-style upload, then recognition;
leave and return, still one row;
a stranger staying Unknown;
the Attendance page at the end.
A short paragraph I can adapt for my write-up and interview: how the failure was diagnosed, what was built, and what the evidence showed, with stand-in numbers labelled as such.
Risks for the recording, most serious first, and the one-line revert.

Begin with Section 1 now. Don't stop until everything in Section 11 is done or the session ends. If everything is done early, add tests and tighten the code and docs.
````
