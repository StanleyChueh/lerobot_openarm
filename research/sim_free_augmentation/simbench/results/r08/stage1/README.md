# Stage 1 failed the OpenArm clearance gate

The pipeline rejected all **516 variations from 10 Pringles demonstrations** before IK. The N=100 selector returned **0 episodes**. Rear-left coverage was **0.0 episodes within 4 cm per evaluation start**; the required mean was 7.76. The three counts were 0, 0 and 0, compared with 8, 8 and 13 for v04. There is no new trajectory on which to claim clearance or policy performance.

## Why every candidate failed

The preregistered uniform margin was **177 mm** (20 mm base + 27.81 mm held-out image-plane discrepancy + 129 mm omitted mount allowance, rounded upward). The mesh distance between the body column and the first left arm link can never exceed **88.93 mm**. One vertex of each mesh lies within 65.74 mm and 23.19 mm of the same fixed shoulder pivot. The moving vertex stays on that sphere at every joint angle. The triangle inequality bounds their separation, and the minimum between the meshes can only be smaller. This makes the uniform margin infeasible even with perfect IK.

## Calibration and mount checks

| Check | Original | Candidate | Decision |
|---|---:|---:|---|
| Modeled contact in all 2,575 real state frames | 14 frames in demos 5 and 8 | 1 frame in demo 8 | Real-demo invariant failed |
| Right-arm contour distance, 5 held-out demos / 60 frames | 17.395 px | 16.504 px | Gain 0.891 px, required >1 px |
| Left-arm control, same frames | 15.333 px | 15.336 px | Offsets fixed at zero |
| Visible mount-interior recall, 46 labelled arm-frames | 79.0% | 76.0% | Mount gate failed |
| Full-arm IoU, 48 arm-frames | 75.8% | 57.2% | Mount gate failed |

The mount experiment used 24 paired RGB frames from two demos. Its model-assisted reference outlines await user review. FK matched exactly for 52 original model frames at 50 recorded poses. Adding 14 visual meshes left all 23 collision geometries unchanged. The 129 mm allowance covers the omitted authored mount, including its rigid cable. The single-camera residual is a transverse proxy. Physical depth error and the real cable's shape are unknown.

The mixed export stores the ten real episodes first. Their state and action hashes match source demos 0–9 in order. Joining the archived distance measurements by mixed episode index corrects the previously reported identities from 0 and 1 to **5 and 8**. The archived synthetic count remains **34/100** at 0.0 mm to the recorded precision. The independent review reproduced all 110 archived rounded distances at their numeric mixed indices. That v04 series samples every third state and omits right link 1. The Stage 1 invariant uses every frame of the original source arrays and the current nonadjacent pair rules.

## Checks and next dependency

All **76 tests passed**, including the 69 existing tests. The flags-off guard matched **28/28 candidate files** and **4/4 body arrays** for source demo 5. The initial ten-source run took 31.1 minutes, including 31.0 minutes of fresh reconstruction.

The independent read-only Astra review reproduced the **NO-GO** and found two implementation defects. The repair direction reversed for negative signed distances, and timing edits could change commanded actions before the corresponding state edit window. Both were corrected and covered by regression tests. A third regression checks that the margin survives float32 serialization. The final replay reused identical reconstruction inputs and reproduced all **516 rejection records byte for byte**, including all 20 timing variations. The signed-distance and timing corrections were exercised in fixtures. Every OpenArm variation was rejected before IK, leaving no repaired OpenArm trajectory for evaluation.

Stage 2 needs a model that clears all ten recorded demos and a physically justified margin that is feasible for the pairs it covers. A follow-up could measure right-wrist alignment independently and represent the mount in collision geometry so its allowance applies where it protrudes. Any revised pair or margin rule needs a new protocol and another Stage 1 evaluation. **v04 near-body trajectories remain unsuitable for hardware replay.**

## Visual evidence

![Original and candidate geometry at the remaining real-demo contact](same_frame.png)

![Archived v04 clearance by table region](clearance_histogram.png)

![Rear-left v04 trajectory](rear_left_paths.png)

![Wrist-mount mask comparison](mount/paired_masks.jpg)

[Protocol](../stage1_protocol.md) · [Metrics](stage1_metrics.json) · [Exact commands](reproduce.md) · [Geometric bound](upper_bound.json) · [Model check](model_after/model_check.json) · [Selector](selection.json) · [Regression guard](guard_result.json) · [Independent review of the initial run](independent_review.md)
