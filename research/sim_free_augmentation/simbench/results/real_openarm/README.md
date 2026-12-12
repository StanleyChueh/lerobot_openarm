# Real OpenArm tasks with sfagen v1.3-rc (2026-12-12)

First run of the frozen RoboTwin pipeline (`sfagen-v1.3-rc`, ce21a69 + R67, no retuning) on two real OpenArm tasks.
Inputs: the robot model file (`openarm_bimanual_calibrated.urdf`, assets rev 3f7deda) plus the real demos only.
Branch `real-openarm`; nothing here is merged into `main-pipeline`.

| Dataset | Revision | Demos | Frames |
|---|---|---|---|
| `ethanCSL/openarm_pringles_lerobot_real_10_v01` | b63cdec0 | 10 | 2,491 |
| `ethanCSL/openarm_insertbattery_lerobot_real_10_v03` | 82426c71 | 10 | 7,290 |

Log with every step and correction: [evidence/PROTOCOL.md](evidence/PROTOCOL.md).

## Results

### Setup (both tasks share one camera rig)

| Step | Pringles | Battery | Standard | Result |
|---|---|---|---|---|
| Camera calibration (shared) | 1,238 s | (shared) | held-out error ≤ 2 px | **FAIL**: 2.64 px (RoboTwin: 1.25 px) |
| Table height (shared) | 599 s | (shared) | ≥ 10 usable object fits | **FAIL**: 0 (rule-based table used) |
| Per-task setup | 173 s | 418 s | quality checks G1–G4 | pass |
| Total incl. shared share | 1,092 s | 1,337 s | ≤ 900 s | **FAIL** (shared steps split over 2 tasks, not 50) |

Peak memory: 51.4 GiB host, 17–18 GiB per GPU.

### Generation, 10 episodes each (same gates as RoboTwin)

| | Pringles | Battery |
|---|---|---|
| Episodes | 10/10 | 10/10 |
| Time (≤ 900 s) | 507 s, pass | 1,074 s, **fail** (demos 2.9× longer) |
| Candidates passing all checks | 11 of 134 evaluated | 10 of 125 |
| Quality check rejected | 0/11 | 5/15 |
| Automatic ghost check | 0/10 flagged | 0/10 flagged |
| **User eye review** | **1/10 OK** | not scored (see problem 2) |

Battery insertion (geometry only): the battery's position relative to the charger hand at the end equals the real demo in
10/10 episodes (0.00 cm, [insertion_check.json](evidence/insertion_check.json)). The insertion itself is the demo's motion, replayed.

### Pringles, 100 episodes for policy training

100/100 in 2,630 s (26 s/episode), 24,779 frames; 157 of 1,068 evaluated candidates passed (lattice 1.5 cm instead of 3 cm,
because 3 cm gives too few candidates). Automatic ghost check: 0/100 flagged. Not uploaded. [gen100_pringles.json](evidence/gen100_pringles.json)

![first frames of the 100 episodes](figures/start_frames_100.jpg)

## Problems found

1. **Duplicate can in handover episodes.** All 13 episodes from demos 0 and 8 (group "RL") start with two cans. The left hand's
   grasp after the handover is treated as a second object and left at its old place. The automatic checks pass all 13.
2. **Only the first grasped object is ever moved** (`sfagen/autoconfig.py:234`, `"object": "obj0"`). Battery: the charger moves,
   the battery never does. Same rule in RoboTwin: 14 of 50 tasks have 2–3 grasped objects and only the first moved, so the
   RoboTwin claim is "first grasped object varied".
3. **Image distortion on real video** (user grade 9/10 defective on Pringles): the arm looks distorted during the first move, and the can is
   stretched or has torn edges; pale gripper leftovers appear in some episodes ([mid_frames_R.jpg](figures/mid_frames_R.jpg)).
   Battery: torn white edges on the carried charger, floating streaks ([carry_sheet.jpg](figures/carry_sheet.jpg)).
   Likely causes: camera fit 2× worse than RoboTwin, robot model vs real arm (cables, offsets), failed table height, compressed
   640×480 video. The causes are not proven yet.
4. **Automatic checks are blind on real data**: ghost check 0 flagged in 110 Pringles episodes, despite the defects above.
5. **Setup too slow on a 2-task rig** (shared camera and table steps ≈ 919 s per task).
6. **Generation too slow on long demos** (battery 107 s/episode).
7. **Wrist cameras** are copied from the real demo; they do not show the moved object (time-valid 39 % Pringles, 65 % battery).

## Next fixes (each behind a switch, off by default)

Risk to RoboTwin and order: [proposal/risk_plan.html](proposal/risk_plan.html). Design: [proposal/vary_objects.html](proposal/vary_objects.html).
Literature: [evidence/literature_which_objects_to_vary.md](evidence/literature_which_objects_to_vary.md).

| Fix | Solves | Risk to RoboTwin 49/50 |
|---|---|---|
| F1 Handover identity (object keeps one identity across hands) | problem 1 | low |
| F2 Duplicate-object check (object count in the first frame vs the real demo) | problem 4 (partly) | low–medium |
| F3 Table-height fallback (only when the table step fails) | problem 3 (partly) | none |
| F4 Move every grasped object | problem 2 | high (changes 14 tasks by design) |
| F5 Move release targets (baskets, trays) | problem 2 | high |
| F6 Lens distortion in the camera fit | problem 3 (partly) | medium (all setups rerun) |

**Merge rule:** a fix merges into `main-pipeline` only after a full RoboTwin rerun keeps generation ≥ 49/50, setup 50/50,
median time ≤ 600 s, and the user's eye review of changed tasks passes; then a new version tag. F1–F3 → v1.4-rc. F4–F5 change
RoboTwin results by design and become a separate version; the v1.3-rc numbers stay the published baseline.

## Reproduce

Drivers are in [drivers/](drivers/) (paths are this machine's; run outputs are not committed):
`run_rigA.sh` (setup S0–S7), `diag_candidates.py` (candidate rejection reasons), `e2e_task_phase2.sh` / `e2e_task_gen100.sh`
(generation), `collect_real.py`, `insertion_check.py`, `review_real.py` (review page), `monitor.sh` (memory/GPU logging).
