# R12 protocol (pre-registered 2026-11-26, before the full run)

Goal: even object-position coverage of each RoboTwin task's own spawn area with the v04 generation method, under the user's
rule "the robot moves at the same speed as the source episode; episodes may last longer when the object is farther".

Fixed before running (configs `configs/robotwin/r12/*.yaml`, made by `tools/r12_configs.py`; code: `sfagen` checks.py
`speed_ratios`, workspace_plan.py `clocks`/`speed_band`, swept.py `object_pairs`/`_source_min_m`):
1. Duration: `fixed_duration` off. Only the moved segments are stretched (local clock; scales 1.0-3.0 step 0.1). The
   planner takes the smallest stretch that passes the existing joint speed/accel limits (1.25x / 1.5x the max over the
   source demos) and the existing moved-arm TCP speed band [0.8, 1.25] x the source (peak, and mean over edited frames
   against the source speed at the same source moment).
2. Targets: 2 per 3 cm cell of the task's spawn area (`configs/robotwin/arenas.yaml`), each tried from its 4 nearest
   source demos. No move cap (`max_shift_m` 1.0): reach is limited by IK, joint limits and the checks only.
3. Collision: R08 swept certificate on robot pairs only (all non-adjacent link pairs incl. same-arm, other arm, body;
   between frames), each pair's margin = min(R08 margin, closest the source demos come - 1 mm). Object pairs off (proxy
   boxes 2-3x too large, `results/r12/cert_failures`). No clearance repair. All other v04 checks unchanged.
4. Selection: Q=2 per 3 cm spawn-area cell, source demos counted first, nothing outside the spawn area
   (`balanced_select.py --arena`).

Smoke (handover_block, 26 targets, 72 candidates, before the run): 0-6 cm 20/31 pass, 6-12 cm 5/20 (12 IK failures),
12-18 cm 0/1; passing length ratio 1.0-1.15, mean speed ratio 0.81-1.02; no self-collision rejections.

Reported for every task, whatever the outcome (no gate is changed after seeing results):
- spawn-area cells with >= 2 episodes, empty cells, episodes outside the area (must be 0), spawn -> nearest training
  position (median / p95 / max), all vs R11;
- episode length ratio and speed ratios of the selected episodes; rejection reasons by distance, as dots on the camera;
- remaining holes are reported as robot-workspace / check limits.
Out of scope: training, benchmark, Hub upload (separate go).
