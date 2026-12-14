---
license: other
license_name: robotwin-upstream
license_link: https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE
task_categories: [robotics]
tags: [LeRobot, robotwin, aloha-agilex, sim-free-augmentation, sfagen]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# RoboTwin 2.0 `pick_dual_bottles`: 10 source demos (P0-4)

LeRobot v3.0 dataset, 10 episodes / 1233 frames at 30 fps, robot `aloha-agilex`
(14-D joint state/action; head camera `cam_high` + wrist cameras `cam_left_wrist`, `cam_right_wrist`, 640x480).
Part of the P0-4 matched policy study: train on `ethanCSL/robotwin_pick_dual_bottles_lerobot_source_10_p04` vs `ethanCSL/robotwin_pick_dual_bottles_lerobot_source_and_sim_aug_100_p04`.

**Source demos.** `demo_clean` episodes 10-19 of `pick_dual_bottles` in [`lerobot/robotwin_unified`](https://huggingface.co/datasets/lerobot/robotwin_unified)
at revision `1287871839fa` (global episode indices 10460-10469); fixed rule, not a random draw.
These 10 demos are the only real input of the synthetic episodes.

This repo contains only those 10 source demos (no synthetic data).

**Load** (`lerobot` >= 0.4): `LeRobotDataset("ethanCSL/robotwin_pick_dual_bottles_lerobot_source_10_p04", revision="v3.0")`. Task string: "Hold the bottle with ridges on bottom and the medium green bottle using both arms separately.".

**Provenance.** sfagen code commit [`9bb768fd0a`](https://github.com/StanleyChueh/lerobot_openarm/commit/9bb768fd0a95d4a93b05e6b145adbdead657f7fe) (tag `sfagen-v1.4-rc`, branch `main-pipeline`). Upstream data:
RoboTwin 2.0 (https://github.com/RoboTwin-Platform/RoboTwin); the upstream LeRobot dataset declares no license, so the RoboTwin
terms apply. Please cite RoboTwin 2.0 when using these data.
