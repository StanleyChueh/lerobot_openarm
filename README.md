# OpenArm live URDF demo: does the 3D model match the real robot?

This branch (`probe/model-gap-v1`) holds an interactive web page that draws the OpenArm URDF at the robot's own joint readings and lays its outline over the body camera. Use it to see where the model and the real arms differ, tune the joint zeros, and save a corrected URDF.

Setup, teleoperation, recording, training and evaluation are on the default branch, [`official-lerobot-quest`](https://github.com/StanleyChueh/lerobot_openarm/tree/official-lerobot-quest).

![The page replaying a recorded dataset: joint readings and zero-offset sliders, the 3D model, and the body camera with the model's outline](probes/model_gap_v1/media/live_page.jpg)

*Replay of [SFAgen/openarm_pringles_lerobot_real_10_v01](https://huggingface.co/datasets/SFAgen/openarm_pringles_lerobot_real_10_v01), episode 0, frame 24. Yellow: arms. Pink: fingers.*

## Features

| Feature | Robot needed? | Moves the robot? |
|---|---|---|
| [Replay a dataset](#1-replay-a-dataset-no-robot) with the outline on its video | no | no |
| [Live view](#2-live-view): move the limp arms by hand and the model follows | yes | only with **Raise** or **Rest** |
| [Replay on the real arms](#3-replay-on-the-real-arms), slowly, with the live outline | yes | **yes** |
| [Tune the URDF](#tune-the-urdf-and-save-it): sliders for joint zeros and fingers, export, write a new URDF | no | no |
| [Compare two URDFs](#other-tools): the second one is drawn in blue | no | no |
| [Compare the camera with the URDF](#other-tools): lens and position | lens only | no |

## Quick start

Install the environment (`.venv`) as described on the default branch, then run everything from the repository root:

```bash
# the robot model (public, still provisional)
.venv/bin/hf download SFAgen/openarm-bimanual-calibrated --repo-type dataset --local-dir ~/openarm-bimanual-calibrated

URDF=~/openarm-bimanual-calibrated/openarm_csl_description/openarm_bimanual_calibrated.urdf
RUN="env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/live_urdf_sync.py --urdf $URDF --package-dir $HOME/openarm-bimanual-calibrated --web 8765 --side both"
```

Start one of the three modes below and open http://127.0.0.1:8765. The page is in Traditional Chinese; the button names are given here.

### 1. Replay a dataset (no robot)

```bash
$RUN --replay SFAgen/openarm_pringles_lerobot_real_10_v01
```

Choose an episode, pause (暫停), and drag the frame slider. `--replay` takes a LeRobot v3 dataset id, Hub link or local folder with a `body_cam` video, or an RGB-D episode folder. `--replay-frame 150` starts paused at that frame.

### 2. Live view

```bash
$RUN
```

Both arms are limp (right on `can0`, left on `can1`). Move them by hand and the model follows.

- **Raise** (抬起雙臂) asks you to type `YES`, then moves both arms to the pose every episode starts from and holds them there.
- **Rest** (回到垂放) moves them down again and lets them go limp.

### 3. Replay on the real arms

> **This moves the robot.** Clear the table completely first, because the hands come down close to it. Keep a hand on the e-stop.

```bash
$RUN --robot-replay SFAgen/openarm_pringles_lerobot_real_10_v01
```

1. Press **Raise** and type `YES`.
2. Choose an episode and a speed (0.1, 0.25 or 0.5 of the recorded one), press 真機重播 and type `YES`.
3. **Stop** (停, or the space bar) holds the arms so you can compare the outline.
4. **Back** (原路退回) returns the way the arms came.

The replay stops by itself when an arm joint is more than 0.12 rad (7°) from its target or the driver reports a fault.

**Ctrl-C while the arms are up:** the first one brings them down first; a second one cuts the motors and the arms drop. Ctrl-C while they are still being raised also lets them drop.

Readings from the live modes are saved in `outputs/model_gap_probe/live_*.csv`.

## Tune the URDF and save it

1. In any mode, move the sliders until the outline sits on the real arm.
2. Export the offsets (匯出偏移 JSON).
3. Write a new URDF. The input file is never overwritten:

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/bake_urdf_offsets.py \
  --urdf $URDF --offsets offsets.json --out ${URDF%.urdf}_tuned.urdf
```

The body camera cannot tell J1 from its own up-down tilt, so do not trust a J1 correction made this way.

## Other tools

All in [`probes/model_gap_v1/`](probes/model_gap_v1):

| File | What it does |
|---|---|
| `live_urdf_sync.py --compare-urdf OTHER.urdf` | draws a second model in blue at the same joints |
| `camera_vs_urdf.py` | compares the camera's lens values with the factory's, and its position with the one drawn in the URDF |
| `make_gripper_mount.py` | makes the meshes for the gripper bracket, rail and sliders |
| `replay_model_rerun.py` | the model next to the recorded video, as a Rerun file |
| `replay_log.py` | `lerobot-replay` that also logs the measured joints |
| `body_cam.json` | lens and position of the lab's body camera; replace it for another robot |

This branch also fixes the episode counter when a recording is resumed: it now shows the full target instead of only the episodes still to add.

## Checks without a robot

```bash
PY="env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python"
$PY probes/model_gap_v1/test_live_sequence.py                  # also --mid-ramp, --robot-replay, --wrong-start
$PY probes/model_gap_v1/robot_replay.py
$PY probes/model_gap_v1/recording.py SFAgen/openarm_pringles_lerobot_real_10_v01
```

## More detail

- [`probes/model_gap_v1/README.md`](probes/model_gap_v1/README.md): measured differences between model and robot, their evidence and limits, and the original 9-episode hold test
- [`probes/model_gap_v1/results/`](probes/model_gap_v1/results): offsets, measurements and reports
