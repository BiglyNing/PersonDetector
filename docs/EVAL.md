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

## 4. Sideways upgrade, Nov 24: diagnosis and switches (ALL STAND-IN)

**Every number in this section is a stand-in.** No real clip of CrabBots teammates exists
yet. The synthetic clip is made from InsightFace's sample photo: its "turned" faces are
perspective warps of frontal photos, not real side views, and enrollment and video share a
source image. ChokePoint is real doorway footage, but people walk towards the cameras
(there is no sideways pass in it) and the enrollment photos come from the same session. The
"distant" ChokePoint variant shrinks each frame to half size inside a 1080p canvas: real
faces, artificial distance. None of this shows how this camera recognizes teammates walking
past in sustained profile. Run the same commands on S1 before believing any of it.

**Data.** (1) `data/synthetic/sideways/sideways.mp4`: 1920x1080, 30 fps, 83 s, 17 passes
(standing, approaching, crossing with a glance and in "profile" in both directions, faces
26-160 px, a 9-px-blur walker, three visitor passes, a neighbour walking beside someone),
2.5 s between passes. Roster A-D, visitors E, F. Built by `uv run python scripts/make_synthetic.py --only sideways`.
(2) ChokePoint P1E_S1, cameras C2 and C3 scored separately (C1 is optimistic because its
frames gave the enrollment photos): 16 enrolled people, 9 visitors, all "approaching".
Y. Wong, S. Chen, S. Mau, C. Sanderson, B.C. Lovell, "Patch-based Probabilistic Image
Quality Assessment for Face Selection and Improved Video-based Face Recognition", IEEE CVPR
Workshops 2011, pp. 81-88; <https://arma.sourceforge.net/chokepoint/>, Zenodo record 815657,
CC BY-NC 4.0. (3) Distant ChokePoint: `uv run python scripts/chokepoint_far.py` (C2, C3; each
frame x0.5 in a 1920x1080 grey canvas, faces ~15-73 px, ~5-24 px at the 640-px live detector).

**Machine.** This laptop (AMD Ryzen, family 25 model 97, CPU only, Windows 11, onnxruntime 1.32).
Heavy jobs ran one at a time (`scripts/_night2_chain.ps1`), because the cached detector
times drive the simulated frame dropping.

### 4.1 Step 0

| Requested SCRFD input for a 1080p frame | Tensor actually received | Faces (t1 sample) | ms (median of 8) |
| --- | --- | --- | --- |
| 640x640 (baseline) | 640x640 | 6 | 73.6 |
| 640x384 (`frame_shaped_input`) | 640x384 | 6 | 39.3 |
| 1280x736 | 1280x736 | 6 | 154.9 |
| 1920x1088 (rescan, native) | 1920x1088 | 6 | 334.4 |

ONNX input `[1, 3, '?', '?']`; InsightFace 2.1 `static_input_size` = None. Checked in the
running app by `tests/test_live.py` (`/api/status` → `detector_input`) and
`tests/test_sideways.py::test_detector_input_size_actually_used`; crop/tile/zoom mapping
within 3 px of full-frame detection: `test_boxes_and_landmarks_from_tiles_and_zoom_crops_map_back`.

### 4.2 Diagnosis: versions A, B, C and the clearest crop

`uv run python scripts/diagnose_passes.py --clip ... | --session ... --only _C2.` A = live
(baseline) with frame dropping simulated on this laptop; B = every frame + decide at the end;
C = native-resolution rescan of every frame of the pass with zoom crops. "Clearest crop" =
the most usable crop with a landmark fit under 8 px from any detector, gated or not.

| Stand-in clip | Pass type | n | A live | B end | C rescan | clearest crop recognizable | ...but the gate rejects it | wrong names / visitor names |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| synthetic crossings | standing | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| synthetic crossings | approaching | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| synthetic crossings | crossing_glance/right | 5 | 2 | 2 | 3 | 4 | 2 | 0 |
| synthetic crossings | crossing_glance/left | 3 | 1 | 1 | 1 | 2 | 2 | 0 |
| synthetic crossings | crossing_profile/right | 2 | 0 | 0 | 0 | 2 | 2 | 0 |
| synthetic crossings | crossing_profile/left | 2 | 0 | 0 | 0 | 2 | 2 | 0 |
| synthetic crossings | visitor | 3 | 3 | 3 | 3 | 3 | 1 | 0 |
| ChokePoint C2 | approaching | 16 | 16 | 16 | 16 | 16 | 0 | 0 |
| ChokePoint C2 | visitor | 9 | 9 | 9 | 9 | 9 | 0 | 0 |
| ChokePoint C3 | approaching | 16 | 16 | 16 | 16 | 16 | 0 | 0 |
| ChokePoint C3 | visitor | 9 | 9 | 9 | 9 | 9 | 0 | 0 |
| distant ChokePoint C2 | approaching | 16 | 11 | 11 | 13 | 16 | 0 | 0 |
| distant ChokePoint C2 | visitor | 9 | 9 | 9 | 9 | 9 | 1 | 0 |
| distant ChokePoint C3 | approaching | 16 | 3 | 4 | 7 | 15 | 7 | 0 |
| distant ChokePoint C3 | visitor | 9 | 9 | 9 | 9 | 9 | 6 | 0 |

(Visitor rows: "clearest crop recognizable" means it voted for nobody.)

**Frame choice** (which of: the single most usable frame, five frames spread in time, the five most usable frames, gave the right person the highest pooled score, per enrolled pass):

- synthetic crossings: best_5 1, spread_5 6
- ChokePoint C2: best_5 13, spread_5 3
- ChokePoint C3: best_5 9, spread_5 7
- distant ChokePoint C2: best_5 4, best_single 1, spread_5 10
- distant ChokePoint C3: spread_5 11

Per-pass tables (A / B / C outcome with miss cause, best top-1 score with its name and margin, the clearest aligned crop and whether the quality gate would accept it). On plain ChokePoint C2 and C3 every enrolled pass reads "live already works" and every visitor "stayed unknown", so only the informative clips are listed.

**synthetic crossings**

| Pass | Who | Type | Dir | A live | B end | C rescan | Best score (top, margin) A / B / C | Clearest aligned crop: source, top, score, margin, passes gate? | Frame choice winner | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | standing | - | named | named | named | 0.96 (A, 0.876) / 0.96 (A, 0.877) / 0.96 (A, 0.894) | live, A, 0.97, 0.867, yes | spread_5 | live already works |
| 2 | C | approaching | - | named | named | named | 0.98 (C, 0.909) / 0.98 (C, 0.895) / 0.97 (C, 0.894) | live, C, 0.98, 0.903, yes | best_5 | live already works |
| 3 | B | crossing_glance | right | named | named | named | 0.86 (B, 0.741) / 0.85 (B, 0.724) / 0.86 (B, 0.76) | rescan, B, 0.64, 0.549, yes | spread_5 | live already works |
| 4 | B | crossing_glance | left | named | named | named | 0.85 (B, 0.755) / 0.62 (B, 0.48) / 0.83 (B, 0.732) | rescan, B, 0.38, 0.252, yes | spread_5 | live already works |
| 5 | D | crossing_profile | right | miss (crop) | miss (crop) | miss (crop) | - / - / - | rescan, D, 0.40, 0.332, no: small | - | quality gate blocks a recognizable face (small) |
| 6 | D | crossing_profile | left | miss (crop) | miss (crop) | miss (crop) | - / - / - | rescan, D, 0.47, 0.396, no: small | - | quality gate blocks a recognizable face (small) |
| 7 | A | crossing_glance | right | miss (detector) | miss (detector) | named | - / - / 0.77 (A, 0.715) | rescan, A, 0.63, 0.552, no: small | spread_5 | only C recovers: detail/detection is the problem (rescan) |
| 8 | C | crossing_glance | left | miss (crop) | miss (crop) | miss (crop) | - / - / - | live, C, 0.81, 0.738, no: small | - | quality gate blocks a recognizable face (small) |
| 9 | B | crossing_profile | right | miss (detector) | miss (detector) | miss (crop) | - / - / - | rescan, B, 0.45, 0.327, no: small | - | quality gate blocks a recognizable face (small) |
| 10 | D | crossing_profile | left | miss (crop) | miss (crop) | miss (crop) | - / - / - | rescan, D, 0.49, 0.397, no: small | - | quality gate blocks a recognizable face (small) |
| 11 | B | crossing_glance | left | miss (detector) | miss (detector) | miss (crop) | - / - / - | rescan, B, 0.53, 0.417, no: small/blurry | - | quality gate blocks a recognizable face (small,blurry) |
| 12 | D | crossing_glance | right | miss (recognizer) | miss (recognizer) | miss (recognizer) | - / 0.29 (D, 0.202) / 0.29 (D, 0.205) | rescan, D, 0.25, 0.221, yes | spread_5 | recognition limit: the clearest crop fails (angled enrollment, not a longer buffer) |
| 13 | E | visitor | right | unknown | unknown | unknown | 0.20 (D, 0.144) / 0.20 (D, 0.142) / 0.21 (D, 0.146) | live, D, 0.15, 0.1, yes | best_single | visitor stayed unknown |
| 14 | F | visitor | left | unknown | unknown | unknown | - / - / - | rescan, B, 0.09, 0.034, no: small | - | visitor stayed unknown |
| 15 | F | visitor | - | unknown | unknown | unknown | 0.17 (B, 0.084) / 0.16 (B, 0.106) / 0.17 (B, 0.084) | live, B, 0.15, 0.084, yes | spread_5 | visitor stayed unknown |
| 16 | A | crossing_glance | right | named | named | named | 0.89 (A, 0.826) / 0.88 (A, 0.809) / 0.91 (A, 0.846) | rescan, A, 0.88, 0.753, yes | spread_5 | live already works |
| 17 | C | crossing_glance | right | miss (recognizer) | miss (recognizer) | miss (crop) | 0.89 (A, 0.826) / 0.88 (A, 0.809) / - | rescan, C, 0.43, 0.414, no: small | - | quality gate blocks a recognizable face (small) |

**distant ChokePoint C2**

| Pass | Who | Type | Dir | A live | B end | C rescan | Best score (top, margin) A / B / C | Clearest aligned crop: source, top, score, margin, passes gate? | Frame choice winner | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0001 | approaching | - | named | named | named | 0.73 (0001, 0.649) / 0.73 (0001, 0.649) / 0.78 (0001, 0.714) | live, 0001, 0.72, 0.648, yes | spread_5 | live already works |
| 2 | 0003 | approaching | - | named | named | named | 0.80 (0003, 0.702) / 0.79 (0003, 0.695) / 0.74 (0003, 0.649) | live, 0003, 0.78, 0.687, yes | spread_5 | live already works |
| 3 | 0004 | approaching | - | miss (decision) | miss (decision) | named | 0.73 (0004, 0.582) / 0.71 (0004, 0.605) / 0.72 (0004, 0.646) | live, 0004, 0.71, 0.618, yes | spread_5 | only C recovers: detail/detection is the problem (rescan) |
| 4 | 0005 | approaching | - | named | named | named | 0.79 (0005, 0.694) / 0.79 (0005, 0.694) / 0.82 (0005, 0.72) | live, 0005, 0.80, 0.734, yes | spread_5 | live already works |
| 5 | 0006 | approaching | - | named | named | named | 0.83 (0006, 0.719) / 0.81 (0006, 0.679) / 0.83 (0006, 0.676) | live, 0006, 0.82, 0.654, yes | best_5 | live already works |
| 6 | 0007 | approaching | - | named | named | named | 0.75 (0007, 0.616) / 0.74 (0007, 0.593) / 0.72 (0007, 0.572) | live, 0007, 0.73, 0.6, yes | spread_5 | live already works |
| 7 | 0009 | approaching | - | miss (decision) | miss (decision) | miss (crop) | 0.71 (0009, 0.501) / 0.71 (0009, 0.501) / - | live, 0009, 0.72, 0.505, yes | - | all miss, but the clearest crop is recognizable: decision/evidence problem |
| 8 | 0010 | approaching | - | named | named | named | 0.73 (0010, 0.612) / 0.73 (0010, 0.63) / 0.71 (0010, 0.618) | live, 0010, 0.75, 0.582, yes | best_5 | live already works |
| 9 | 0011 | approaching | - | named | named | named | 0.71 (0011, 0.626) / 0.71 (0011, 0.626) / 0.73 (0011, 0.635) | live, 0011, 0.72, 0.626, yes | spread_5 | live already works |
| 10 | 0012 | approaching | - | miss (decision) | miss (decision) | named | 0.84 (0012, 0.719) / 0.84 (0012, 0.739) / 0.84 (0012, 0.676) | live, 0012, 0.85, 0.736, yes | spread_5 | only C recovers: detail/detection is the problem (rescan) |
| 11 | 0013 | approaching | - | named | named | named | 0.77 (0013, 0.637) / 0.74 (0013, 0.627) / 0.76 (0013, 0.651) | live, 0013, 0.70, 0.599, yes | spread_5 | live already works |
| 12 | 0014 | approaching | - | named | named | named | 0.66 (0014, 0.533) / 0.67 (0014, 0.519) / 0.67 (0014, 0.513) | live, 0014, 0.67, 0.518, yes | best_5 | live already works |
| 13 | 0015 | approaching | - | named | named | named | 0.61 (0015, 0.501) / 0.63 (0015, 0.539) / 0.65 (0015, 0.528) | live, 0015, 0.65, 0.497, yes | spread_5 | live already works |
| 14 | 0016 | approaching | - | miss (decision) | miss (decision) | miss (decision) | 0.74 (0016, 0.609) / 0.74 (0016, 0.609) / 0.78 (0016, 0.579) | live, 0016, 0.75, 0.6, yes | spread_5 | all miss, but the clearest crop is recognizable: decision/evidence problem |
| 15 | 0017 | approaching | - | miss (decision) | miss (decision) | miss (decision) | 0.83 (0017, 0.775) / 0.83 (0017, 0.775) / 0.81 (0017, 0.768) | live, 0017, 0.81, 0.775, yes | best_single | all miss, but the clearest crop is recognizable: decision/evidence problem |
| 16 | 0018 | approaching | - | named | named | named | 0.72 (0018, 0.56) / 0.75 (0018, 0.594) / 0.73 (0018, 0.624) | rescan, 0018, 0.79, 0.649, yes | best_5 | live already works |
| 17 | 0019 | visitor | - | unknown | unknown | unknown | 0.21 (0010, 0.12) / 0.21 (0010, 0.12) / 0.22 (0010, 0.114) | live, 0010, 0.16, 0.053, yes | best_5 | visitor stayed unknown |
| 18 | 0020 | visitor | - | unknown | unknown | unknown | 0.15 (0014, 0.05) / 0.17 (0014, 0.088) / 0.17 (0014, 0.071) | live, 0014, 0.12, 0.006, yes | best_single | visitor stayed unknown |
| 19 | 0021 | visitor | - | unknown | unknown | unknown | 0.12 (0001, 0.013) / 0.10 (0011, 0.007) / 0.11 (0001, 0.027) | live, 0009, 0.09, 0.0, yes | best_single | visitor stayed unknown |
| 20 | 0022 | visitor | - | unknown | unknown | unknown | 0.21 (0011, 0.084) / 0.21 (0011, 0.084) / 0.20 (0011, 0.053) | live, 0011, 0.19, 0.042, yes | best_single | visitor stayed unknown |
| 21 | 0023 | visitor | - | unknown | unknown | unknown | - / - / 0.15 (0014, 0.035) | rescan, 0014, 0.15, 0.046, yes | spread_5 | visitor stayed unknown |
| 22 | 0024 | visitor | - | unknown | unknown | unknown | 0.16 (0011, 0.051) / 0.16 (0011, 0.051) / 0.15 (0011, 0.02) | live, 0011, 0.13, 0.023, yes | best_5 | visitor stayed unknown |
| 23 | 0025 | visitor | - | unknown | unknown | unknown | 0.15 (0003, 0.071) / 0.17 (0003, 0.044) / 0.18 (0016, 0.044) | live, 0016, 0.13, 0.007, yes | spread_5 | visitor stayed unknown |
| 24 | 0026 | visitor | - | unknown | unknown | unknown | - / - / - | rescan, 0012, 0.34, 0.208, no: blurry | - | visitor stayed unknown |
| 25 | 0027 | visitor | - | unknown | unknown | unknown | 0.29 (0003, 0.109) / 0.29 (0003, 0.109) / 0.28 (0003, 0.138) | rescan, 0003, 0.23, 0.075, yes | best_single | visitor stayed unknown |

**distant ChokePoint C3**

| Pass | Who | Type | Dir | A live | B end | C rescan | Best score (top, margin) A / B / C | Clearest aligned crop: source, top, score, margin, passes gate? | Frame choice winner | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0001 | approaching | - | miss (recognizer) | miss (recognizer) | named | - / - / 0.63 (0001, 0.505) | rescan, 0001, 0.63, 0.573, yes | spread_5 | only C recovers: detail/detection is the problem (rescan) |
| 2 | 0003 | approaching | - | named | named | named | 0.66 (0003, 0.535) / 0.69 (0003, 0.615) / 0.66 (0003, 0.586) | live, 0003, 0.71, 0.637, yes | spread_5 | live already works |
| 3 | 0004 | approaching | - | miss (crop) | miss (crop) | miss (crop) | - / - / - | rescan, 0004, 0.49, 0.342, no: small | - | quality gate blocks a recognizable face (small) |
| 4 | 0005 | approaching | - | miss (decision) | named | named | 0.69 (0005, 0.615) / 0.69 (0005, 0.615) / 0.69 (0005, 0.603) | live, 0005, 0.59, 0.47, yes | spread_5 | B recovers: waiting for more evidence is enough |
| 5 | 0006 | approaching | - | miss (crop) | miss (crop) | miss (decision) | - / - / 0.63 (0006, 0.545) | live, 0006, 0.54, 0.361, no: small/blurry | spread_5 | quality gate blocks a recognizable face (small,blurry) |
| 6 | 0007 | approaching | - | miss (crop) | miss (crop) | miss (crop) | - / - / - | live, 0007, 0.51, 0.379, no: blurry | - | quality gate blocks a recognizable face (blurry) |
| 7 | 0009 | approaching | - | miss (crop) | miss (crop) | miss (crop) | - / - / - | live, 0009, 0.62, 0.553, no: blurry | - | quality gate blocks a recognizable face (blurry) |
| 8 | 0010 | approaching | - | named | named | named | 0.69 (0010, 0.577) / 0.69 (0010, 0.577) / 0.67 (0010, 0.531) | rescan, 0010, 0.67, 0.546, yes | spread_5 | live already works |
| 9 | 0011 | approaching | - | miss (decision) | miss (decision) | miss (decision) | 0.68 (0011, 0.528) / 0.68 (0011, 0.528) / 0.68 (0011, 0.551) | live, 0011, 0.68, 0.542, yes | spread_5 | all miss, but the clearest crop is recognizable: decision/evidence problem |
| 10 | 0012 | approaching | - | miss (crop) | miss (crop) | miss (crop) | - / - / - | rescan, 0012, 0.68, 0.583, no: blurry | - | quality gate blocks a recognizable face (blurry) |
| 11 | 0013 | approaching | - | miss (decision) | miss (decision) | miss (decision) | 0.63 (0013, 0.534) / 0.63 (0013, 0.534) / 0.63 (0013, 0.498) | live, 0013, 0.65, 0.545, yes | spread_5 | all miss, but the clearest crop is recognizable: decision/evidence problem |
| 12 | 0014 | approaching | - | named | named | named | 0.56 (0014, 0.425) / 0.56 (0014, 0.425) / 0.56 (0014, 0.451) | live, 0014, 0.57, 0.436, yes | spread_5 | live already works |
| 13 | 0015 | approaching | - | miss (decision) | miss (decision) | named | 0.57 (0015, 0.43) / 0.55 (0015, 0.407) / 0.55 (0015, 0.44) | live, 0015, 0.37, 0.213, no: small | spread_5 | only C recovers: detail/detection is the problem (rescan) |
| 14 | 0016 | approaching | - | miss (crop) | miss (crop) | miss (crop) | - / - / - | rescan, 0016, 0.57, 0.422, no: small | - | quality gate blocks a recognizable face (small) |
| 15 | 0017 | approaching | - | miss (crop) | miss (crop) | miss (decision) | - / - / 0.76 (0017, 0.683) | rescan, 0017, 0.56, 0.486, no: small | spread_5 | quality gate blocks a recognizable face (small) |
| 16 | 0018 | approaching | - | miss (crop) | miss (decision) | named | - / 0.61 (0018, 0.497) / 0.71 (0018, 0.65) | rescan, 0018, 0.56, 0.469, yes | spread_5 | only C recovers: detail/detection is the problem (rescan) |
| 17 | 0019 | visitor | - | unknown | unknown | unknown | 0.14 (0010, 0.054) / 0.14 (0010, 0.054) / 0.13 (0010, 0.053) | rescan, 0010, 0.17, 0.059, no: small | spread_5 | visitor stayed unknown |
| 18 | 0020 | visitor | - | unknown | unknown | unknown | - / - / - | rescan, 0001, 0.07, 0.009, no: small/blurry | - | visitor stayed unknown |
| 19 | 0021 | visitor | - | unknown | unknown | unknown | - / - / 0.13 (0001, 0.02) | live, 0001, 0.15, 0.059, no: small/blurry | best_single | visitor stayed unknown |
| 20 | 0022 | visitor | - | unknown | unknown | unknown | - / - / - | live, 0007, 0.12, 0.012, no: small | - | visitor stayed unknown |
| 21 | 0023 | visitor | - | unknown | unknown | unknown | - / - / 0.13 (0014, 0.028) | rescan, 0014, 0.14, 0.029, yes | best_single | visitor stayed unknown |
| 22 | 0024 | visitor | - | unknown | unknown | unknown | 0.15 (0003, 0.037) / 0.12 (0003, 0.003) / 0.23 (0011, 0.135) | live, 0011, 0.18, 0.035, yes | best_5 | visitor stayed unknown |
| 23 | 0025 | visitor | - | unknown | unknown | unknown | - / - / 0.12 (0003, 0.05) | rescan, 0003, 0.14, 0.064, no: small | spread_5 | visitor stayed unknown |
| 24 | 0026 | visitor | - | unknown | unknown | unknown | - / - / - | rescan, 0012, 0.30, 0.188, no: blurry | - | visitor stayed unknown |
| 25 | 0027 | visitor | - | unknown | unknown | unknown | 0.25 (0003, 0.071) / 0.24 (0003, 0.079) / 0.23 (0003, 0.048) | live, 0003, 0.19, 0.077, yes | best_single | visitor stayed unknown |

### 4.3 Each switch alone, then together (live timing simulated)

`uv run python scripts/eval_switches.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll --name synthetic` (and `--session data/chokepoint/P1E_S1 --only _C2.` etc.). Same frames for every configuration; the live loop's frame dropping is simulated from this laptop's detector times; second-look jobs are timed by a one-worker queue fed with the CPU time each job took here. Columns: correct check-ins x of n per pass type and direction ("late" = named by the second look), wrong names, visitor names, duplicate rows (0 by construction: UNIQUE upsert), time to a name (pass start to decision), late names' delay after the person left, simulated live fps, queue peak / longest busy stretch, dropped passes. These per-switch runs used the version of the tool with the upper-middle median (fixed before the final round, 4.4); only the "Late" medians with an even count are affected.

**synthetic** (live timing simulated; roster sizes 4)

| Config | standing | approaching | crossing_glance/left | crossing_glance/right | crossing_profile/left | crossing_profile/right | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 1 of 1 | 1 of 1 | 1 of 3 | 2 of 5 | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.73 / 1.37 | 0, None / None | 18.2 | 0 / 0 | 0 |
| frame_shaped_input | 1 of 1 | 1 of 1 | 1 of 3 | 2 of 5 | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.7 / 1.4 | 0, None / None | 29.5 | 0 / 0 | 0 |
| usable_frame_score | 1 of 1 | 1 of 1 | 1 of 3 | 2 of 5 | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.73 / 1.37 | 0, None / None | 18.2 | 0 / 0 | 0 |
| mirror_live | 1 of 1 | 1 of 1 | 1 of 3 | 2 of 5 | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.77 / 1.3 | 0, None / None | 18.0 | 0 / 0 | 0 |
| weak_track_dets | 1 of 1 | 1 of 1 | 1 of 3 | 2 of 5 | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.73 / 1.37 | 0, None / None | 18.2 | 0 / 0 | 0 |
| decide_at_end | 1 of 1 | 1 of 1 | 1 of 3 | 2 of 5 | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.73 / 1.37 | 0, None / None | 18.2 | 0 / 0.82 | 0 |
| rescan | 1 of 1 | 1 of 1 | 1 of 3 | 3 of 5 (1 late) | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 1.3 / 6.69 | 1, 3.69 / 3.69 | 18.2 | 0 / 6.49 | 0 |
| rescan+zoom_crops | 1 of 1 | 1 of 1 | 1 of 3 | 3 of 5 (1 late) | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 1.3 / 7.66 | 1, 4.66 / 4.66 | 18.2 | 1 / 7.72 | 0 |
| all | 1 of 1 | 1 of 1 | 1 of 3 | 3 of 5 (1 late) | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.97 / 7.83 | 1, 4.83 / 4.83 | 29.0 | 1 / 7.83 | 0 |

- **frame_shaped_input**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **usable_frame_score**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **mirror_live**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **weak_track_dets**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **decide_at_end**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 1 (A crossing_glance/right 30.5-33.5s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 1 (A crossing_glance/right 30.5-33.5s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **all**: recovered 1 (A crossing_glance/right 30.5-33.5s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**

**chokepoint_C2** (live timing simulated; roster sizes 16)

| Config | approaching | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 0 / 0 | 0 |
| frame_shaped_input | 16 of 16 | 0 | 0 of 9 | 0 | 0.4 / 0.67 | 0, None / None | 27.8 | 0 / 0 | 0 |
| usable_frame_score | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 0 / 0 | 0 |
| mirror_live | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.44 | 0, None / None | 16.7 | 0 / 0 | 0 |
| weak_track_dets | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 0 / 0 | 0 |
| decide_at_end | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 0 / 0.73 | 0 |
| rescan | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 1 / 9.76 | 0 |
| rescan+zoom_crops | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 1 / 50.84 | 0 |
| all | 16 of 16 | 0 | 0 of 9 | 0 | 0.37 / 0.5 | 0, None / None | 26.1 | 5 / 79.24 | 0 |

- **frame_shaped_input**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **usable_frame_score**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **mirror_live**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **weak_track_dets**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **decide_at_end**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **no** (queue busy for 50.84 s at a stretch (> 30.0 s))
- **all**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **no** (queue busy for 79.24 s at a stretch (> 30.0 s))

**chokepoint_C3** (live timing simulated; roster sizes 16)

| Config | approaching | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 0 | 0 |
| frame_shaped_input | 16 of 16 | 0 | 0 of 9 | 0 | 0.4 / 0.4 | 0, None / None | 28.4 | 0 / 0 | 0 |
| usable_frame_score | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 0 | 0 |
| mirror_live | 16 of 16 | 0 | 0 of 9 | 0 | 0.4 / 0.6 | 0, None / None | 18.0 | 0 / 0 | 0 |
| weak_track_dets | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 0 | 0 |
| decide_at_end | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 0.52 | 0 |
| rescan | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 6.14 | 0 |
| rescan+zoom_crops | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 8.84 | 0 |
| all | 16 of 16 | 0 | 0 of 9 | 0 | 0.4 / 0.4 | 0, None / None | 27.1 | 2 / 9.87 | 0 |

- **frame_shaped_input**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **usable_frame_score**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **mirror_live**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **weak_track_dets**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **decide_at_end**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **all**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**

**chokepoint_far_C2** (live timing simulated; roster sizes 16)

| Config | approaching | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 11 of 16 | 0 | 0 of 9 | 0 | 1.1 / 1.43 | 0, None / None | 18.0 | 0 / 0 | 0 |
| frame_shaped_input | 11 of 16 | 0 | 0 of 9 | 0 | 1.1 / 1.5 | 0, None / None | 28.9 | 0 / 0 | 0 |
| usable_frame_score | 11 of 16 | 0 | 0 of 9 | 0 | 1.1 / 1.43 | 0, None / None | 18.0 | 0 / 0 | 0 |
| mirror_live | 11 of 16 | 0 | 0 of 9 | 0 | 1.1 / 1.54 | 0, None / None | 17.5 | 0 / 0 | 0 |
| weak_track_dets | 11 of 16 | 0 | 0 of 9 | 0 | 1.1 / 1.43 | 0, None / None | 18.0 | 0 / 0 | 0 |
| decide_at_end | 11 of 16 | 0 | 0 of 9 | 0 | 1.1 / 1.43 | 0, None / None | 18.0 | 0 / 0.46 | 0 |
| rescan | 12 of 16 (1 late) | 0 | 0 of 9 | 0 | 1.14 / 5.62 | 1, 4.26 / 4.26 | 18.0 | 0 / 7.07 | 0 |
| rescan+zoom_crops | 13 of 16 (2 late) | 0 | 0 of 9 | 0 | 1.14 / 18.55 | 2, 17.21 / 17.21 | 18.0 | 1 / 11.06 | 0 |
| all | 13 of 16 (2 late) | 0 | 0 of 9 | 0 | 1.1 / 18.76 | 2, 17.42 / 17.42 | 27.9 | 2 / 21.64 | 0 |

- **frame_shaped_input**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **usable_frame_score**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **mirror_live**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **weak_track_dets**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **decide_at_end**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 1 (0004 approaching 74.7-76.0s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 2 (0004 approaching 74.7-76.0s (late); 0012 approaching 48.2-49.6s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **no** (late names too slow (17.21 / 17.21 s))
- **all**: recovered 2 (0004 approaching 74.7-76.0s (late); 0012 approaching 48.2-49.6s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **no** (late names too slow (17.42 / 17.42 s))

**chokepoint_far_C3** (live timing simulated; roster sizes 16)

| Config | approaching | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 3 of 16 | 0 | 0 of 9 | 0 | 0.8 / 1.07 | 0, None / None | 19.2 | 0 / 0 | 0 |
| frame_shaped_input | 4 of 16 | 0 | 0 of 9 | 0 | 0.8 / 0.84 | 0, None / None | 29.7 | 0 / 0 | 0 |
| usable_frame_score | 3 of 16 | 0 | 0 of 9 | 0 | 0.8 / 1.07 | 0, None / None | 19.2 | 0 / 0 | 0 |
| mirror_live | 3 of 16 | 0 | 0 of 9 | 0 | 0.84 / 1.07 | 0, None / None | 19.1 | 0 / 0 | 0 |
| weak_track_dets | 3 of 16 | 0 | 0 of 9 | 0 | 0.8 / 1.07 | 0, None / None | 19.2 | 0 / 0 | 0 |
| decide_at_end | 3 of 16 | 0 | 0 of 9 | 0 | 0.8 / 1.07 | 0, None / None | 19.2 | 0 / 0.18 | 0 |
| rescan | 5 of 16 (2 late) | 0 | 0 of 9 | 0 | 1.07 / 9.07 | 2, 8.53 / 8.53 | 19.2 | 1 / 6.03 | 0 |
| rescan+zoom_crops | 7 of 16 (4 late) | 0 | 0 of 9 | 0 | 8.9 / 20.39 | 4, 10.5 / 19.83 | 19.2 | 1 / 9.95 | 0 |
| all | 7 of 16 (3 late) | 0 | 0 of 9 | 0 | 0.84 / 11.14 | 3, 8.25 / 10.64 | 29.3 | 2 / 10.17 | 0 |

- **frame_shaped_input**: recovered 1 (0005 approaching 12.4-13.0s); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **usable_frame_score**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **mirror_live**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **weak_track_dets**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **decide_at_end**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 2 (0005 approaching 12.4-13.0s (late); 0015 approaching 18.5-19.2s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 4 (0001 approaching 46.3-46.8s (late); 0005 approaching 12.4-13.0s (late); 0006 approaching 54.7-55.2s (late); 0015 approaching 18.5-19.2s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **no** (late names too slow (10.5 / 19.83 s))
- **all**: recovered 4 (0001 approaching 46.3-46.8s (late); 0005 approaching 12.4-13.0s; 0015 approaching 18.5-19.2s (late); 0018 approaching 43.0-43.6s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**

### 4.4 Final round: baseline vs the shipped `upgraded` profile

`upgraded` = `frame_shaped_input` + `rescan` (DECISIONS D41). Rerun with the fixed median.

**synthetic**

| Config | standing | approaching | crossing_glance/left | crossing_glance/right | crossing_profile/left | crossing_profile/right | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 1 of 1 | 1 of 1 | 1 of 3 | 2 of 5 | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.73 / 1.37 | 0, None / None | 18.2 | 0 / 0 | 0 |
| upgraded | 1 of 1 | 1 of 1 | 1 of 3 | 3 of 5 (1 late) | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 0.83 / 6.67 | 1, 3.67 / 3.67 | 29.5 | 0 / 6.3 | 0 |
| rescan | 1 of 1 | 1 of 1 | 1 of 3 | 3 of 5 (1 late) | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 1.02 / 6.4 | 1, 3.4 / 3.4 | 18.2 | 0 / 5.04 | 0 |
| rescan+zoom_crops | 1 of 1 | 1 of 1 | 1 of 3 | 3 of 5 (1 late) | 0 of 2 | 0 of 2 | 0 | 0 of 3 | 0 | 1.02 / 7.7 | 1, 4.7 / 4.7 | 18.2 | 1 / 7.64 | 0 |

- **upgraded**: recovered 1 (A crossing_glance/right 30.5-33.5s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 1 (A crossing_glance/right 30.5-33.5s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 1 (A crossing_glance/right 30.5-33.5s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**

**chokepoint_C2**

| Config | approaching | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 0 / 0 | 0 |
| upgraded | 16 of 16 | 0 | 0 of 9 | 0 | 0.4 / 0.67 | 0, None / None | 27.8 | 1 / 10.16 | 0 |
| rescan | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 1 / 9.86 | 0 |
| rescan+zoom_crops | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.54 | 0, None / None | 17.6 | 1 / 63.06 | 0 |

- **upgraded**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **no** (queue busy for 63.06 s at a stretch (> 30.0 s))

**chokepoint_C3**

| Config | approaching | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 0 | 0 |
| upgraded | 16 of 16 | 0 | 0 of 9 | 0 | 0.38 / 0.4 | 0, None / None | 28.4 | 0 / 5.34 | 0 |
| rescan | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 5.66 | 0 |
| rescan+zoom_crops | 16 of 16 | 0 | 0 of 9 | 0 | 0.34 / 0.57 | 0, None / None | 18.9 | 0 / 8.76 | 0 |

- **upgraded**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 0 (none); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**

**chokepoint_far_C2**

| Config | approaching | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 11 of 16 | 0 | 0 of 9 | 0 | 1.1 / 1.43 | 0, None / None | 18.0 | 0 / 0 | 0 |
| upgraded | 13 of 16 (2 late) | 0 | 0 of 9 | 0 | 1.1 / 15.91 | 2, 9.41 / 14.57 | 28.9 | 0 / 6.95 | 0 |
| rescan | 12 of 16 (1 late) | 0 | 0 of 9 | 0 | 1.12 / 5.63 | 1, 4.27 / 4.27 | 18.0 | 0 / 6.92 | 0 |
| rescan+zoom_crops | 13 of 16 (2 late) | 0 | 0 of 9 | 0 | 1.14 / 18.67 | 2, 12.64 / 17.33 | 18.0 | 1 / 10.89 | 0 |

- **upgraded**: recovered 2 (0004 approaching 74.7-76.0s (late); 0012 approaching 48.2-49.6s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 1 (0004 approaching 74.7-76.0s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 2 (0004 approaching 74.7-76.0s (late); 0012 approaching 48.2-49.6s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **no** (late names too slow (12.64 / 17.33 s))

**chokepoint_far_C3**

| Config | approaching | Wrong names | Visitor names | Dup rows | Time to name median / worst (s) | Late: n, delay after leaving median / worst (s) | Sim. live fps | Queue peak / longest drain (s) | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 3 of 16 | 0 | 0 of 9 | 0 | 0.8 / 1.07 | 0, None / None | 19.2 | 0 / 0 | 0 |
| upgraded | 5 of 16 (1 late) | 0 | 0 of 9 | 0 | 0.8 / 7.75 | 1, 7.05 / 7.05 | 29.7 | 1 / 6.16 | 0 |
| rescan | 5 of 16 (2 late) | 0 | 0 of 9 | 0 | 1.07 / 8.58 | 2, 7.46 / 8.04 | 19.2 | 1 / 6.01 | 0 |
| rescan+zoom_crops | 7 of 16 (4 late) | 0 | 0 of 9 | 0 | 8.91 / 20.41 | 4, 10.09 / 19.85 | 19.2 | 1 / 9.98 | 0 |

- **upgraded**: recovered 2 (0005 approaching 12.4-13.0s; 0015 approaching 18.5-19.2s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan**: recovered 2 (0005 approaching 12.4-13.0s (late); 0015 approaching 18.5-19.2s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **yes**
- **rescan+zoom_crops**: recovered 4 (0001 approaching 46.3-46.8s (late); 0005 approaching 12.4-13.0s (late); 0006 approaching 54.7-55.2s (late); 0015 approaching 18.5-19.2s (late)); broken 0 (none); visitor names: none. Meets the inclusion rule on this data: **no** (late names too slow (10.09 / 19.85 s))

### 4.5 Real threads on this laptop

`uv run python scripts/realtime_check.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll --profile baseline|upgraded [--rescan-threads N]`: capture, vision and second-look threads running for real on the clip paced at 30 fps, a photo analyzed every 5 s meanwhile. The 2-thread run was after the startup-order fix (DEVLOG 03:42-04:02); 4 threads is the default (D42).

| | baseline | upgraded, 2 worker threads | upgraded, 4 worker threads (default) |
| --- | --- | --- | --- |
| capture fps (paced like a camera) | 30.0 | 30.0 | 30.0 |
| frames that reached the second-look buffer | - | 2493 | 2493 |
| encoder drops | - | 0 | 0 |
| live (processed) fps, median | 14.0 | 19.4 | 19.4 |
| detector ms per frame / recognizer ms per face (median) | 68.7 / 31.0 | 49.1 / 34.2 | 47.5 / 32.0 |
| preview fps (new annotated JPEGs per second) | 14.0 | 20.0 | 20.0 |
| photo analysis while running, ms (min-max) | 94-111 | 74-174 | 58-242 |
| enrolled passes named (of 14) | 4 | 6 | 6 |
| by type | standing 1 of 1; approaching 1 of 1; crossing_glance/left 1 of 3; crossing_glance/right 1 of 5; crossing_profile/left 0 of 2; crossing_profile/right 0 of 2 | standing 1 of 1; approaching 1 of 1; crossing_glance/left 1 of 3; crossing_glance/right 3 of 5 (1 late); crossing_profile/left 0 of 2; crossing_profile/right 0 of 2 | standing 1 of 1; approaching 1 of 1; crossing_glance/left 1 of 3; crossing_glance/right 3 of 5 (1 late); crossing_profile/left 0 of 2; crossing_profile/right 0 of 2 |
| wrong names / visitors named (of 3) | 0 / 0 | 0 / 0 | 0 / 0 |
| standing check-in (s) | [0.4] | [0.33] | [0.4] |
| time to a name, median / worst (s) | 0.58 / 1.37 | 0.97 / 12.6 | 0.97 / 7.9 |
| late names: n, delay after leaving median / worst (s) | 0, None / None | 1, 9.6 / 9.6 | 1, 4.9 / 4.9 |
| worker busy at a stretch, max (s) / queue peak / dropped passes | - | 38.66 / 1 / 0 | 9.58 / 1 / 0 |
| peak buffer memory (MB, limit 400) | - | 26.3 | 19.9 |
| queue empty after the clip ended (s) | 0.0 | 10.0 | 4.5 |

### 4.6 What the stand-in evidence suggests, and what it cannot say

- **Detail matters where faces are small; waiting for evidence barely does.** Version C
  (native-resolution rescan) named passes that A and B missed on three of five sets (synthetic
  1, distant C2 2, distant C3 4); B (decide at the end on the live crops) added one pass on one
  set. In the live system, the rescan recovered 5 passes over the five sets as late check-ins,
  with no wrong name and no visitor named.
- **The quality gate is the biggest remaining blocker on these clips.** On the synthetic clip 8
  of 12 crossing passes, and on distant C3 7 of 16, ended with a recognizable clearest crop that
  the gate rejected (`small`, `blurry`). The gate was kept strict on purpose (D36); real
  footage must show whether `quality.min_face_px` 36 / `min_sharpness` 30 cost real walk-bys.
- **Frame choice is not settled:** five frames spread in time won on the synthetic and distant
  sets; the five most usable frames won on plain ChokePoint.
- **Cost is the rescan's limit.** With continuous traffic (ChokePoint: someone every ~3 s, 9 of
  25 never enrolled) the zoom-crop variant could not keep up (worker busy 51-63 s at a stretch);
  the plain rescan could (<= 10 s). With 2 worker threads even the plain rescan stayed busy
  39 s on the synthetic clip in real time; 4 threads fixed it on this 12-thread laptop.
- **What none of this shows:** how ArcFace scores CrabBots teammates in real sustained profile
  (no stand-in has a real side view), how the C200's blur and noise at the doorway behave, or
  how often real motion opens windows with nobody there. Every count above is from sample
  photos or from cooperative people walking towards ChokePoint's cameras.

**Reproduce:**

```powershell
uv run python scripts/make_synthetic.py --only sideways
uv run python scripts/chokepoint_far.py                     # after chokepoint_prep.py
uv run python scripts/diagnose_passes.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll
uv run python scripts/diagnose_passes.py --session data/chokepoint/P1E_S1 --only _C2.
uv run python scripts/eval_switches.py --session data/chokepoint/P1E_S1_far --only _C3. --name far_C3
uv run python scripts/realtime_check.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll --profile upgraded
```

(Or `scripts/_night2_chain.ps1` for the final round, one job at a time.)

