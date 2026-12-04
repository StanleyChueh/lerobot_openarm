# Per-rig camera calibration on all 50 RoboTwin tasks (Aloha), 2026-12-05

One head-camera calibration per rig from the demos of all tasks recorded on it (`sfagen.rig_calib`, R16), 5 pools of 10
tasks (every task in exactly one pool). Gates fixed before running (PROTOCOL.md): table-plane error <= 3 mm against the
RoboTwin truth camera, not flagged (held-out contour <= 2 px, agreement >= 0.25, converged), <= 600 s per task.
Start: guess 8 deg / 8 cm off. 2x RTX 4090.

| pool | episodes 0-9 (dev) mm / s | unseen episodes 10-19 mm / s |
|---|---|---|
| pool0 | 1.75 / 576 | 1.89 / 591 |
| pool1 | 1.21 / 612 | 0.95 / 609 |
| pool2 | 1.41 / 678 | 2.08 / 653 |
| pool3 | 0.89 / 662 | 1.55 / 671 |
| pool4 | 0.38 / 544 | 0.69 / 701 |
| hard2 (open_microwave + put_object_cabinet only, stress test) | 2.37 / 475 | 2.86 / 648 |

50/50 tasks pass on both; none flagged; 54-70 s per task (pool wall time / 10). Config per task (sfagen.autoconfig): 11-14 s.
Ablation (one camera per task from its own demos, episodes 0-9): 48/50 pass; open_microwave 5.23 mm and
put_object_cabinet 5.62 mm fail silently (failure_analysis.html, per_task_ablation_latest.json).
Limits: simulation truth only; all RoboTwin tasks share one camera; refinement uses demos of the first 6 tasks of a pool;
a real rig needs >= 2 tasks per camera placement; calibration only (reconstruction and generation timed separately).
Files: <pool>_rig_calib.json per pool, rig_results.json, run.sh / build.sh drivers, code_hashes.txt (code used).
