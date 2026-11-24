# Evaluation

Protocol (docs/DESIGN.md, "Measure attendance; compare models, don't train"):
tune on session S1, freeze, test S2 once. Count attendance outcomes per pass,
not scores, always with roster size. Attribute every miss to detector, crop,
recognizer or decision rule.

**Status (2026-11-20 night):** S1 and S2 have not been recorded yet. Everything
below is either a plumbing check on synthetic video or a proxy on a public
dataset, and is labelled as such. None of it is the real accuracy of CrabCam in
the CrabBots room.

## How to reproduce

```powershell
uv run python scripts/make_synthetic.py                       # synthetic clip + pass log
uv run python scripts/eval_clips.py --tune data/synthetic --enroll data/synthetic/enroll_roster
uv run python scripts/compare_models.py --tune data/synthetic --enroll data/synthetic/enroll_roster
uv run python scripts/bench.py
uv run python scripts/chokepoint_prep.py --sequence P1E_S1    # after downloading (see below)
uv run python scripts/eval_clips.py --tune data/chokepoint/P1E_S1
```

(`data/synthetic/enroll_roster/` holds A-D only: copy them from `data/synthetic/enroll/`.
E and F are the visitors.)

## 1. Synthetic clip: plumbing check, NOT accuracy

`data/synthetic/standard.mp4`: 21 s, 1280x720, 30 fps. Six faces cut from
InsightFace's sample photo `t1`, animated over a plain background. Roster A-D
(4 people), visitors E and F. Passes: A standing; B sideways (5 px blur); C
approaching; E sideways (visitor); D sideways, faster (9 px blur, 90 px face);
F standing (visitor); A and C crossing sideways.

The enrollment photos are cut from the same source image as the video, so
scores are far higher than real life (0.87-0.96 for the right person). This only
shows that detection, tracking, quality gating, confirmation, scoring and miss
attribution work end to end.

Each rule tuned to zero false check-ins on this clip (lowest threshold that gets
there; SCRFD-10G + ArcFace R50, roster size 4):

| Count | R1 (r1_t_abs 0.20) | R2 (t_abs 0.25) | R3 (t_abs 0.24) |
| --- | --- | --- | --- |
| Correct check-ins, standing | 1 of 1 | 1 of 1 | 1 of 1 |
| Correct check-ins, sideways | 4 of 4 | 3 of 4 | 3 of 4 |
| Correct check-ins, approaching | 1 of 1 | 1 of 1 | 1 of 1 |
| Wrong names | 0 | 0 | 0 |
| Visitor false check-ins | 0 of 2 | 0 of 2 | 0 of 2 |
| Duplicate attendance rows | 0 (2 repeat confirmations) | 0 (2) | 0 (2) |
| Time to check-in, median / worst | 0.27 s / 1.77 s | 0.67 s / 0.67 s | 0.53 s / 0.53 s |
| Misses: detector / crop / recognizer / decision | 0/0/0/0 | 0/0/0/1 | 0/0/0/1 |

The one R2/R3 miss is D, the fastest and blurriest walk-by: one frame voted for
D, then every later frame failed the sharpness gate, so a second vote never came
("decision"). R1 caught D from its single sharp frame. On synthetic data that is
not a reason to switch rules (D10 in DECISIONS.md); it is exactly the comparison
S1 has to make with real people.

Model pairs on the same clip, R2, each tuned to zero false check-ins:

| Pair | Threshold | Roster | Standing | Sideways | Approaching | Wrong names | Visitor false | Median / worst time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SCRFD-10G + ArcFace R50 | 0.25 | 4 | 1/1 | 3/4 | 1/1 | 0 | 0/2 | 0.67 / 0.67 s |
| YuNet + SFace | 0.29 | 4 | 1/1 | 4/4 | 1/1 | 0 | 0/2 | 0.67 / 1.77 s |

## 2. Latency on the build laptop

`uv run python scripts/bench.py`, CPU only (AMD Ryzen, family 25 model 97, Windows 11,
onnxruntime 1.32.0), one 1920x1080 frame with six faces, median of 40 runs:

| Model | ms | per |
| --- | --- | --- |
| SCRFD-10G, 1080p frame -> 640 px input | 57.3 | frame |
| SCRFD-10G, 1080p frame -> 320 px input | 17.0 | frame |
| ArcFace R50 (w600k_r50) | 23.3 | face |
| YuNet, full 1080p frame | 27.9 | frame |
| YuNet, 1080p downscaled to 640 px | 3.4 | frame |
| SFace | 3.5 | face |

In the running app on a looping 1280x720 clip: 30 fps captured, about 13 fps
processed (detection ~60-75 ms dominates). Embedding runs only on selected frames
(at most one every 0.12 s per track while unconfirmed), so it adds little.

## 3. ChokePoint: public-dataset proxy (NOT our room, NOT S1)

**Data.** ChokePoint, sequence P1E_S1 only (portal 1, people entering, session 1), with
its ground truth. Y. Wong, S. Chen, S. Mau, C. Sanderson, B.C. Lovell, "Patch-based
Probabilistic Image Quality Assessment for Face Selection and Improved Video-based Face
Recognition", IEEE CVPR Workshops 2011, pp. 81-88. <https://arma.sourceforge.net/chokepoint/>,
files from Zenodo record 815657, licence CC BY-NC 4.0 (non-commercial research). Kept
under `data/chokepoint/`, never committed.

**Protocol (and why it flatters us).** Three cameras over one doorway, 800x600, 30 fps,
2292 frames each (76 s); 25 people walk through one at a time, toward the cameras. The
first 16 person ids are enrolled, the other 9 are visitors. ChokePoint has no separate
"clear photo", so each enrolled person's photo is cut from camera **C1** (the README's
most frontal view) at the frame where their eyes are furthest apart. Therefore:
C1 is optimistic (its own frame is in the gallery); C2 and C3 are fairer, but the
enrollment still comes from the same day, clothes and lighting, unlike a phone photo.
A pass = the person's first to last ground-truth frame on that camera (type
"approaching"). `uv run python scripts/chokepoint_prep.py`, then
`uv run python scripts/eval_clips.py --tune data/chokepoint/P1E_S1 --only _C2. --no-tune`.

**Results with the frozen starting config** (T_ABS 0.40, LEAD 0.08, R1 at 0.50; nothing
tuned on this data), SCRFD-10G + ArcFace R50, roster size 16, scored per camera:

| Camera | Rule | Correct check-ins (approaching) | Wrong names | Visitor false check-ins | Time to check-in, median / worst | Misses (det / crop / rec / decision) |
| --- | --- | --- | --- | --- | --- | --- |
| C1 (optimistic) | R1 | 16 of 16 | 0 | 0 of 9 | 0.57 / 1.30 s | 0/0/0/0 |
| C1 (optimistic) | R2 | 16 of 16 | 0 | 0 of 9 | 0.44 / 0.93 s | 0/0/0/0 |
| C1 (optimistic) | R3 | 16 of 16 | 0 | 0 of 9 | 0.25 / 0.84 s | 0/0/0/0 |
| C2 | R1 | 16 of 16 | 0 | 0 of 9 | 0.44 / 0.90 s | 0/0/0/0 |
| C2 | R2 | 16 of 16 | 0 | 0 of 9 | 0.40 / 0.67 s | 0/0/0/0 |
| C2 | R3 | 16 of 16 | 0 | 0 of 9 | 0.26 / 0.40 s | 0/0/0/0 |
| C3 | R1 | 15 of 16 | 0 | 0 of 9 | 0.00 / 0.33 s | 0/0/0/1 |
| C3 | R2 | 16 of 16 | 0 | 0 of 9 | 0.38 / 0.40 s | 0/0/0/0 |
| C3 | R3 | 16 of 16 | 0 | 0 of 9 | 0.27 / 0.43 s | 0/0/0/0 |

Times are from the first ground-truth frame; a check-in up to 1 s before it counts (the
detector often sees a face a frame or two before the annotation starts, so 0.00 s means
"at or before the annotated start"). The one miss (C3, R1, person 0007) had a ground-truth
pass of only 0.43 s; it got a vote but no frame met R1's stricter bar.

**Score margins** (quality-gated faces; best score per pass):

| Camera | Genuine: min / median | Visitors: max / median | Frames where the right person led by < 0.08 |
| --- | --- | --- | --- |
| C1 (optimistic) | 0.923 / 0.964 | 0.359 / 0.217 | 0 of 821 |
| C2 | 0.707 / 0.811 | 0.357 / 0.200 | 0 of 672 |
| C3 | 0.609 / 0.725 | 0.338 / 0.165 | 0 of 259 |

T_ABS 0.40 sits inside the gap on every camera (highest visitor 0.36, lowest genuine
0.61), and no genuine frame was a near-tie. **This dataset is easy for CrabCam**:
cooperative people walking straight at the cameras, enrolled from the same session.
It does not test sideways walk-bys, phone-photo enrollment, motion blur at our exposure,
or look-alike siblings. S1 does.

**Model pairs, tuned on one camera and tested on another** (R2; `compare_models.py
--tune data/chokepoint/P1E_S1 --tune-only _C2. --test-only _C3.`):

| Pair | Threshold tuned on C2 | Roster | Approaching (C3) | Wrong names | Visitor false | Median / worst time | Detector ms/frame | Recognizer ms/face |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SCRFD-10G + ArcFace R50 | 0.28 | 16 | 16/16 | 0 | 0/9 | 0.38 / 0.40 s | 67.8 | 31.0 |
| YuNet + SFace | 0.36 | 16 | 16/16 | 0 | 0/9 | 0.40 / 0.57 s | 5.9 | 3.8 |

Both pairs are perfect on this proxy, so it cannot separate them on accuracy; it does
separate them on speed (YuNet + SFace is ~10x cheaper on this CPU at 800x600).

**A warning about the tuning rule, found here.** "Lowest threshold with zero false
check-ins" picked 0.28 for ArcFace, *below* the best visitor score (0.36). It still had
zero false check-ins only because R2 also needs a second agreeing vote 0.3 s later and
the visitor never produced two. That is a margin of one frame. When freezing after S1,
put T_ABS above the highest visitor score with some room (e.g. +0.05), not at the
lowest zero-false value (DECISIONS.md D19).

## Real sessions

| Session | Date | Roster size | Passes | Notes |
| --- | --- | --- | --- | --- |
| S1 | not recorded | | | |
| S2 | not recorded | | | |
