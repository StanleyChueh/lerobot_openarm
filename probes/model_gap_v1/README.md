# Model-gap probe v1 (OpenArm, right arm)

These 9 short episodes compare the 3D robot model with the real robot.
Each one starts at the rest pose and follows a real demo's own right-arm path at half speed. It then **holds still for 20 s**, and comes back the same way. The left arm stays at rest the whole time.

At each hold, measure two numbers. The model's predictions for the same joint angles are in `predictions.json`. Please measure before you look at them, so the readings stay unbiased.

## Before you start
- Clear the table: no can, no lid, nothing in the workspace.
- Keep a hand on the e-stop. The driver's usual protections are on: the start-pose ramp, the step limit, the safety guard, and the return to rest on exit.
- Each path is a recorded demo path that did not touch the body on the real robot. Episodes 6–8 also turn one joint 5° further *away* from the body.

## Run (from the repo root, one episode at a time)
```bash
python probes/model_gap_v1/replay_log.py \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --dataset.repo_id=local/openarm_model_gap_probe_v1 --dataset.root=probes/model_gap_v1/dataset \
  --dataset.episode=0
```
This takes the same arguments as `lerobot-replay` and drives the robot the same way. It also saves the measured joint angles to `outputs/model_gap_probe/ep<k>_<time>.csv`; please send me those files.

If `replay_log.py` fails to import, plain `lerobot-replay` with the same arguments also works. It only skips the log.

## What to measure during each hold
- **gap**: the shortest gap, in mm, from any part of the right gripper (palm/rail or fingers) to the body column (the 58 × 58 mm post). Write 0 if they touch. Also note which part is closest.
- **height**: the gap, in mm, from the lowest point of the right gripper (usually a fingertip) down to the table top.

| ep | pose | hold (s from start) | gap (mm) | closest part | height (mm) |
|---|---|---|---|---|---|
| 0 | demo 8, frame 64 | 6–26 | | | |
| 1 | demo 8, frame 70 | 7–27 | | | |
| 2 | demo 5, frame 196 | 15–35 | | | |
| 3 | demo 7, frame 202 | 16–36 | | | |
| 4 | demo 2, frame 70 | 7–27 | | | |
| 5 | demo 9, frame 192 | 15–35 | | | |
| 6 | ep 0 pose, right joint 1 turned +5° | 10–30 | | | |
| 7 | ep 0 pose, right joint 2 turned +5° | 10–30 | | | |
| 8 | ep 0 pose, right joint 3 turned +5° | 10–30 | | | |

A photo of each hold, taken from the side and from above, helps too.

## How the results are used
At every hold, the model's numbers are recomputed at the measured joint angles from the CSV. The difference between real and model is then fitted:
- the same offset at every pose points to the arm's mount position;
- an offset that changes when one joint turns points to that joint's zero;
- an offset that grows as the arm stretches out points to sag under gravity.

Built by `research/sim_free_augmentation/simbench/tools/r09_probe_build.py` (branch `r08-general-clearance`) from `ethanCSL/openarm_pringles_lerobot_real_10_v00` at revision cebdee98. The model is the unmodified OpenArm URDF.

## Live view with the body camera (added 2026-12-30)
`live_urdf_sync.py --web` shows the body camera with the URDF's outline on it, raises both arms and plays recorded datasets. Run one of these from the repository root, then open http://127.0.0.1:8765 :
```bash
URDF=/home/csl/teleop2synthetic/openarm_csl_description/openarm_bimanual_candidate_20261230.urdf
RUN="env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/live_urdf_sync.py --urdf $URDF --package-dir /home/csl/Stanley_ws --web 8765 --side both"

# 1. live view (arms limp; the page can raise them)
$RUN
# 2. recorded dataset, no robot
$RUN --replay SFAgen/openarm_pringles_lerobot_real_10_v01
# 3. recorded dataset on the REAL arms: clear the table first
$RUN --robot-replay SFAgen/openarm_pringles_lerobot_real_10_v01
```
The same model is public as `openarm_csl_description/openarm_bimanual_calibrated.urdf` in [SFAgen/openarm-bimanual-calibrated](https://huggingface.co/datasets/SFAgen/openarm-bimanual-calibrated) (provisional, revision `09a79db8`). `--compare-urdf OTHER.urdf` draws a second model in blue. `body_cam.json` names a calibration picture on the lab machine.
- **Raise / Rest:** type YES in the page. The lerobot driver ramps to the pose every episode starts from (both elbows at 90°) and holds; Rest goes back down and limp. Clear the table, keep a hand on the e-stop. Ctrl-C while raised ramps down first; Ctrl-C on the way up lets the arms drop.
- **An arm that does not answer** is drawn faint and marked, never as 0°. The logs hold `nan` for it.
- **Tune:** move the sliders until the outline sits on the real arm, export the JSON, then write a new URDF with `bake_urdf_offsets.py` (it refuses to overwrite its input).
- **Without the robot:** `--replay SFAgen/openarm_pringles_lerobot_real_10_v01` plays a recorded dataset (id, Hub link or folder) with the outline on its body-camera video: choose the episode, pause, drag the frame slider, tune the offsets. An RGB-D episode folder works too; `--replay-frame 150` starts paused there. Picture and joints belong together to about half a frame, so moving frames can be judged as well.
- **Recorded episodes on the real arms (moves the robot):** add `--robot-replay SFAgen/openarm_pringles_lerobot_real_10_v01`. Raise, choose episode and speed (0.1, 0.25 or 0.5 of the recorded one), type YES. Clear the table first: the right hand comes close to it. Stop (or the space bar) holds; "back" retraces the way at 0.3 rad/s or slower. It stops by itself when an arm joint is more than 0.12 rad from its target or the driver reports a fault. Rest and the first Ctrl-C retrace first; a second Ctrl-C cuts the motors and the arms drop. It sends the joints the arms really had, not the recorded commands (those were up to 17 mm lower near the table). The log also holds the targets. Compare the outline while stopped.
- **Camera against the URDF, once its joints are right:** `camera_vs_urdf.py --lens` compares the lens values with the factory's (a URDF holds none); `camera_vs_urdf.py --urdf X.urdf EPISODES...` fits the camera's place with the URDF's joints frozen and compares it with the camera drawn in the URDF. Trust it only if the left-arm and right-arm answers agree. The arms cannot separate camera pitch from both J1 zeros. Wrist cameras: lens only, their place is not measured.
- **Camera pose:** `body_cam.json`. At start-up the picture's background is compared with the calibration picture and a turned camera is corrected.
- **Checks:** `test_live_sequence.py` (also with `--mid-ramp`, `--robot-replay` and `--wrong-start`), `robot_replay.py`, `recording.py SOURCE` and `body_cam.py`; none touches the robot.

### What the mismatch is (3 recorded RGB-D episodes; provisional until checked live)
| part | URDF against the real robot | evidence |
|---|---|---|
| finger opening | 106 mm between the fully open fingers on both arms, the file says 87 (gap = 2 x travel - 0.88 mm) | set by the user (measured earlier: 98, then 100) |
| fingers forward | about 10 mm further from the palm | images only, single fits 4 to 25 mm; plate to tip should measure about 86 mm (file 76) |
| bracket, rail, sliders | the file draws a thin sheet (`hand.stl`) and leaves out the slider block and adapter plate, so the fingers float; the real black bracket starts flush at J8's face and is about 14 mm thick | user's photos, about 2 mm; checked on recorded frames that were not used to measure. Drawn by `make_gripper_mount.py` (`"gripper_mount": true`); crank and silver rods not drawn. With `"collision_is_visual": true` every collision shape is an exact copy of the visual |
| right joint zeros | RJ4 -1.9°, RJ7 -4.4°, RJ6 +1.6°, RJ3 -1.2°, RJ2 +0.9° on top of the calibrated file | right camera bracket, not fitted: 11 to 12 mm off -> 3 mm in all 3 left-out episodes |
| left joint zero | LJ6 -4.6° | inferred from images; the joint stops swept by hand later the same day independently give -4.1° (LJ7: +0.3°, so its zero is fine) |
| not measurable here | J1 of both arms | the body camera cannot tell it from its own pitch |

- **Conflict:** RJ4 and RJ7 disagree with the stop calibration of 2026-12-04. To settle it: raise the arms, put a phone level on the upper arm, forearm and hand plate, and compare the angles between them with both URDFs.
- **Blue outline (`--compare-urdf`):** the camera pose was found together with the candidate, so the old URDF looks worse than it is. Fair comparison: `outputs/model_gap_probe/urdf_before_after_final_20261230.jpg` (each URDF with its own camera pose).
- **Other tools** still map a fully open gripper to 44 mm (`GRIPPER_SIM_OPEN`, `robot.yaml`), so they under-open the candidate's 53.44 mm finger travel.

Values: `results/candidate_offsets_20261230.json`.
