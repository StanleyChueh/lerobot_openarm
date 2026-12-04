---
license: other
license_name: robotwin-upstream
license_link: https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE
task_categories: [robotics]
tags: [LeRobot, robotwin, franka-panda, sim-free-augmentation, sfagen]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# RoboTwin 2.0 Franka `stack_blocks_two`: sfagen R17 pipeline (10 source demos + 100 synthetic)

LeRobot v3.0 dataset, 110 episodes / 22483 frames at 30 fps, dual Franka Panda
(16-D joint state/action: 7 joints + gripper per arm), head camera `cam_high` + 2 wrist cameras, 320x240.

Source demos: the 10 demos of [`ethanCSL/robotwin_franka_stack_blocks_two_lerobot_source_10`](https://huggingface.co/datasets/ethanCSL/robotwin_franka_stack_blocks_two_lerobot_source_10) (RoboTwin 2.0 `franka_clean_50`, episodes 0-9),
byte-identical. Companion of the Aloha `handover_block` `_r17` datasets made with the same pipeline.

**Pipeline (sfagen R17).** One head camera per rig solved from the demos + URDF (R16, 1.6 px vs the recorded camera);
each block is a 3D box fitted to head + wrist views (R17 v3.8; fresh Franka held-out test 97/100 boxes within 1.5 cm) with the
measured tool pose; robot texture bank in rendering; passing candidates selected before rendering; swept collision certificate
on every synthetic trajectory.

**Synthetic episodes.** No physics simulator and no simulator state: the first block to be stacked is moved, the arm
trajectory is retargeted by IK, and the head-camera image is re-rendered from the source frames. The demos use different arms
per block, so they are processed in 4 groups (L/R arm for block A, then block B): synthetic episodes per group {'LL': 7, 'LR': 42, 'RL': 21, 'RR': 30}.
100 episodes, selected from 372 passing candidates by the even-spread rule (exactly 100, round by round over
3 cm cells, emptiest cell first; real demos count as occupied). Cells with episodes: 54. Object shift from its
source demo: median 4.8 cm, max 28.9 cm. Synthetic episodes per source demo: {0: 15, 1: 7, 2: 7, 3: 7, 4: 15, 5: 21, 6: 8, 7: 6, 8: 7, 9: 7}.
Contains the 10 source demos as well; per-frame flag `is_synthetic` (0 = source, 1 = synthetic).
Per-episode provenance (group, source demo, shift, target): `meta/sfa_provenance_merged.json`.

**Known limits (read before training).**
- Wrist cameras are the *source* wrist frames (not re-rendered); `wrist_view_valid` marks frames where that copy is geometrically valid.
- Large moves can leave a faint ghost of the block at its old place; parts of the gripper can be missing on some frames.
- There is no move cap (targets cover RoboTwin's spawn area); the largest move, synthetic episode 28 of the synthetic-only set (28.9 cm, source demo 6), shows a visibly broken arm mid-episode. The next largest move is 16.1 cm.
- Video codecs: source av1 (yuv420p), synthetic h264 (yuv444p) (source and synthetic differ; a policy could tell them apart).
- Research data from a pipeline under development; inspect the videos before training.

**Load** (`lerobot` >= 0.4): `LeRobotDataset("ethanCSL/robotwin_franka_stack_blocks_two_lerobot_source_and_sim_aug_10_r17", revision="v3.0")`.

**Provenance.** sfagen code commit `0df3fae2f9` + 19 uncommitted file changes (local). Upstream data: RoboTwin 2.0
(https://github.com/RoboTwin-Platform/RoboTwin); please cite RoboTwin 2.0 when using these data.
