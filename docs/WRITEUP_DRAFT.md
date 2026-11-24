# CrabCam: an attendance camera that learns a face from one photo

_DRAFT written overnight by Claude Code from the design and the build logs. Rewrite it
in your own words, and replace every [bracketed] placeholder with real S1/S2 numbers._

**The problem.** CrabBots needs a camera that records who came to each meeting, for
people standing in front of it and people walking past, where a new person can be
added from one photo during a live demo. That rules out training per person, forces
decisions about blurry, turned-away faces of people in motion, and means it must
install and run on someone else's laptop.

**The pipeline.**

```
camera (1080p, MJPG, short exposure)
 -> capture thread: keep only the newest frame, so lag never builds up
 -> SCRFD-10G: face boxes + 5 landmarks (optional doorway crop before downscaling)
 -> ByteTrack: one ID per person across frames, even through blurry frames
 -> quality gate: size, sharpness (Laplacian variance), head turn from landmarks
 -> align to 112x112 -> ArcFace R50: a 512-number vector, only for the best frames
 -> per person: best score over their photos; vote if >= T_ABS and it leads the runner-up
 -> confirm (R2: two agreeing votes >= 0.3 s apart) -> one attendance row per meeting
```

**Three decisions and their trade-offs.**

1. *Embeddings, not training.* A pretrained recognizer turns any face into a vector;
   enrolling is appending one vector to a gallery in memory, so a photo uploaded
   mid-demo works at once and the system can say "unknown". The cost: accuracy is
   whatever the pretrained model gives, and its weights are licensed for
   non-commercial research only (the MIT/Apache YuNet + SFace pair is a drop-in
   fallback).
2. *Decide per tracked person, not per frame.* A walker's single frames are often
   blurred or turned, so each track collects votes and an attendance row is written
   only when a confirmation rule fires. Votes need an absolute threshold *and* a lead
   over the next person, so two similar-looking teammates can't swap names. The cost
   is a fraction of a second of delay ([median time to check-in on S1]).
3. *Fix the camera before the software.* A walker 3 m away smears ~21 px at a typical
   1/30 s indoor exposure and ~3 px at 1/250 s; no model undoes blur. [Exposure A/B
   result: sharpness / check-ins at auto vs locked exposure.]

**One measured failure and its fix.** [Fill from S1: e.g. "On S1, x of n sideways
passes were missed; miss attribution put y of them on the detector (faces too small at
640 px). Cropping to the doorway before downscaling raised sideways check-ins from x to
x' on the same frames, with zero false check-ins." Then: "Frozen settings on S2: ...,
roster size N, 0 wrong names, 0 of M visitor passes checked in."]

Already measured: on synthetic test video (a plumbing check, not accuracy) the fastest,
blurriest walk-by was missed by R2 because only one frame was sharp enough to vote;
the evaluation tool attributed it to the decision rule, which is what the R1/R2/R3
comparison on S1 is for. On the public ChokePoint dataset (a proxy, not our room; 16
enrolled, 9 visitors, three cameras, untuned starting thresholds) R2 checked in 16 of 16
on every camera with 0 wrong names and 0 of 9 visitors; visitors never scored above 0.36
against a threshold of 0.40. It also exposed a flaw in my own tuning rule: "lowest
threshold with zero false check-ins" chose 0.28, below that visitor score, so I now
freeze with a margin above the highest visitor score.

**Guarantees, tested.** Uploading a photo never writes attendance; re-matching people
already in view still goes through the confirmation rule. One row per person per
meeting (`UNIQUE(meeting, person)`), surviving leave/return and restarts. "Who is
this?" writes nothing. Phone photos rotated by EXIF and iPhone HEIC files enroll.
76 automated tests cover these, most with the real models.

**Limitations and next steps.** No liveness check: a held-up photo can check
someone in (InsightFace's liveness add-on is the next step). Zero false check-ins in
[M] visitor passes still allows a true rate up to about 3/[M]. Thresholds are tuned on
one room; a new room needs a new S1. Faces of minors are stored on one laptop only,
opt-in, with a delete button that really deletes.
