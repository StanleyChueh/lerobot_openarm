---
license: mit
task_categories: [robotics]
tags: [LeRobot, robotwin, franka, franka-panda-dual, sim-free-augmentation, sfagen]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# RoboTwin 2.0 `stack_blocks_three`, dual Franka Panda (10 source demos)

LeRobot v3.0 dataset, 10 episodes / 3032 frames at 30 fps, robot `franka-panda-dual`
(16-D joint state/action: 7 left joints, left gripper, 7 right joints, right gripper), head camera `cam_high`
+ 2 wrist cameras, 320x240 RGB (AV1).

**Source.** Episodes 0-9 of `dataset/stack_blocks_three/franka_clean_50.zip` in
[`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) at revision `3dc3b798668f` (zip sha256 `de15cd979b2da100`).
Episode lengths: 304, 300, 305, 299, 320, 307, 293, 296, 302, 306 frames.

**Conversion** (`assets/robotwin_raw_to_lerobot.py`, sha256 `f7555a3470f305e5`), same conventions as `lerobot/robotwin_unified`:
`observation.state[t]` = `joint_action/vector[t]`, `action[t]` = `vector[t+1]` (last frame repeats); head_camera -> `cam_high`,
left_camera -> `cam_left_wrist`, right_camera -> `cam_right_wrist`; task = the episode's first "seen" instruction
(10 distinct strings, see `meta/tasks.parquet`). 30 fps is the label used for RoboTwin recordings in
`lerobot/robotwin_unified`. Camera parameters are not exported. Checked: state and action of all 10 episodes are
bit-identical to the raw HDF5.

These are the Franka source demos of the sfagen (simulation-free augmentation) RoboTwin experiments; this repo
contains only original RoboTwin demos, no sfagen-generated data.

**Load** (`lerobot` >= 0.4): `LeRobotDataset("ethanCSL/robotwin_franka_stack_blocks_three_lerobot_source_10", revision="v3.0")`.

**License / citation.** RoboTwin 2.0 (MIT, https://github.com/RoboTwin-Platform/RoboTwin). Please cite RoboTwin 2.0.
