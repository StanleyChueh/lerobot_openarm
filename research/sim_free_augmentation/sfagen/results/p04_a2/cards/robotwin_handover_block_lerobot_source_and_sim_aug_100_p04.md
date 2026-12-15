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
# RoboTwin 2.0 `handover_block`: 10 source demos + 100 sfagen synthetic episodes (P0-4)

LeRobot v3.0 dataset, 110 episodes / 31303 frames at 30 fps, robot `aloha-agilex`
(14-D joint state/action; head camera `cam_high` + wrist cameras `cam_left_wrist`, `cam_right_wrist`, 640x480).
Part of the P0-4 matched policy study: train on `ethanCSL/robotwin_handover_block_lerobot_source_10_p04` vs `ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_100_p04`.

**Source demos.** `demo_clean` episodes 10-19 of `handover_block` in [`lerobot/robotwin_unified`](https://huggingface.co/datasets/lerobot/robotwin_unified)
at revision `1287871839fa` (global episode indices 4410-4419); fixed rule, not a random draw.
These 10 demos are the only real input of the synthetic episodes.

**Synthetic episodes.** Made by *sfagen* (simulation-free augmentation: no physics simulator and no simulator state) from the
10 source demos and the robot URDF only. The object is moved to a new table position, the arm trajectory is retargeted by
IK, and the head-camera image is re-rendered from the source frames. Wrist cameras are time-remapped source RGB; frames
whose wrist view no longer matches the scene are flagged by `wrist_view_valid` = 0 (not generated wrist views).
- object shift from its source demo: median 6.3 cm, max 11.0 cm (cap 11 cm); target positions on a 3 cm lattice,
  chosen evenly over 3 cm cells (emptiest cell first). Synthetic episodes per source demo: {0: 9, 1: 11, 2: 8, 3: 10, 4: 10, 5: 11, 6: 9, 7: 12, 8: 10, 9: 10}.
- candidates: 341 planned, 241 checked, 145 passed, 100 selected. Pool top-up: not needed.
- speed rule (P0-4 Amendment 2, registered before generation): commanded joint speed <= 1.3x and acceleration <= 1.6x the
  per-joint maximum over the 10 source demos (a joint nearly idle in the demos gets at least 0.5x the largest envelope of its
  own arm); moved-hand speed 0.6-1.25x the source at the same source moment. No episode is sped up; 22 of 100 are
  slowed in the moved segments (max length 1.20x the source demo). Retiming: {'local': 90, 'matched': 10}.
- every selected episode passed IK, joint limits, swept-volume self/body/object clearance, table and placement checks,
  and the image-quality gate (ghost p95 <= 30, object-miss <= 0.126, leftover <= 400 px). Independent post-hoc ghost audit
  on the final videos: 0 / 100 episodes flagged.
- contains the 10 source demos as well; per-frame flag `is_synthetic` (0 = source, 1 = synthetic).
- per-episode provenance (source demo, shift, retiming, every check value): `meta/sfa_provenance_merged.json`.

These are research data from a pipeline under development; inspect the videos before training on them.

**Load** (`lerobot` >= 0.4): `LeRobotDataset("ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_100_p04", revision="v3.0")`. Task string: "With the left arm grab the red block, hand it to the right arm, then position it onto the blue pad.".

**Provenance.** sfagen code commit [`9bb768fd0a`](https://github.com/StanleyChueh/lerobot_openarm/commit/9bb768fd0a95d4a93b05e6b145adbdead657f7fe) (tag `sfagen-v1.4-rc`, branch `main-pipeline`). Upstream data:
RoboTwin 2.0 (https://github.com/RoboTwin-Platform/RoboTwin); the upstream LeRobot dataset declares no license, so the RoboTwin
terms apply. Please cite RoboTwin 2.0 when using these data.
