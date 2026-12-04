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
# RoboTwin 2.0 `handover_block`: sfagen R17 pipeline (10 source demos + 100 synthetic)

LeRobot v3.0 dataset, 110 episodes / 31770 frames at 30 fps, robot `aloha-agilex`
(14-D joint state/action, head camera `cam_high` + 2 wrist cameras, 640x480).

Same recipe and size as [`ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_10`](https://huggingface.co/datasets/ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_10)
(R04: 10 source + exactly 100 synthetic, chosen by the same even-spread rule), made with the newer pipeline, so the two can be
compared at equal size. Source demos: the first 10 `demo_clean` handover episodes of `lerobot/robotwin_unified`, byte-identical
to [`ethanCSL/robotwin_handover_block_lerobot_source_10`](https://huggingface.co/datasets/ethanCSL/robotwin_handover_block_lerobot_source_10).

**What changed since R04.** One head camera per rig solved from the demos + URDF (R16, 1.0 px vs the recorded camera);
robot texture bank in rendering (R16, +1.7 dB foreground PSNR in its paired benchmark); the object is a 3D box fitted to head + wrist views (R17 v3.8) instead of a fixed proxy;
passing candidates selected before rendering; swept collision certificate on every synthetic trajectory.

**Synthetic episodes.** No physics simulator and no simulator state: the block is moved, the arm trajectory is retargeted by IK,
and the head-camera image is re-rendered from the source frames. 100 episodes (`object_workspace`), selected from
323 passing candidates (all sfagen gates: speed/acceleration vs the source demos, IK, joint limits, swept collision
certificate, table, object placement; `sfagen verify` passed). Object shift from its source demo: median 5.0 cm,
max 12.2 cm. Synthetic episodes per source demo: {0: 9, 1: 9, 2: 9, 3: 9, 4: 10, 5: 12, 6: 10, 7: 10, 8: 13, 9: 9}. Cells with episodes (3 cm lattice): 56.
Contains the 10 source demos as well; per-frame flag `is_synthetic` (0 = source, 1 = synthetic).
Per-episode provenance (source demo, shift, target): `meta/sfa_provenance_merged.json`.
**Versions.** `v3.0` = same 100 episodes as the first upload, re-rendered with the R16 texture bank; the first upload (texture bank off) is kept at tag `r17-notexture`.

**Known limits (read before training).**
- Wrist cameras are the *source* wrist frames (not re-rendered); `wrist_view_valid` marks frames where that copy is geometrically valid.
  A policy that uses wrist views may see the block at its old place outside those frames.
- Large moves can leave a faint ghost of the block at its old place, and parts of the gripper can be missing on some frames.
- Source videos are AV1 (yuv420p); synthetic videos are H.264 (yuv444p). A policy could tell them apart from codec artifacts.
- Research data from a pipeline under development; inspect the videos before training.

**Load** (`lerobot` >= 0.4): `LeRobotDataset("ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_10_r17", revision="v3.0")`.

**Provenance.** sfagen code commit `0df3fae2f9` + 19 uncommitted file changes (local). Upstream data: RoboTwin 2.0
(https://github.com/RoboTwin-Platform/RoboTwin); please cite RoboTwin 2.0 when using these data.
