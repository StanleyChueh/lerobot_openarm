# Per-rig camera calibration on RoboTwin (Aloha), fixed 2026-12-04 before any run

User decision (2026-12-04): the body camera is calibrated once per rig from the demos of all tasks recorded on it (R16),
not once per task. Per-task results (calibgen_all50, calibgen_v9) stay as an ablation.

## Method (no new settings)
`sfagen.rig_calib OUT cfg_*.yaml [cfg_*.yaml of every task in the pool] --workers 4 --gpus 0,1` with the code of
calibgen_v9 v9i (`code_hashes.txt` here). rig_calib already pools: coarse candidates from every dataset (tracks on the
largest arm group per dataset, silhouettes over all datasets), demos for screen/refine taken round-robin over datasets in
command-line order (alphabetical task order), same budget as per task (6 demos, 400 frames). Configs: the autoconfig
setups in calibgen_all50/setup_<task> for all 50 tasks (handover_block, move_can_pot, place_empty_cup rebuilt with the same
autoconfig on 2026-12-04; earlier runs used older hand-made configs for these 3).

## Pools (pools.txt)
- pool0..pool4: the 50 tasks in alphabetical order, pool k = tasks[k::5] (10 tasks each, every task in exactly one pool).
- hard2: open_microwave + put_object_cabinet only (the two tasks whose own demos give 5.2-5.6 mm per task): stress test.

## Gates (same as per task, applied to each pool's camera; never loosened)
- table-plane error <= 3 mm against the RoboTwin truth camera;
- not flagged (held-out contour <= 2 px, agreement >= 0.25, converged);
- time: pool wall time <= 600 s x tasks in the pool (the per-task budget, amortized); the absolute wall time is reported.

A task PASSES when the camera of the pool it belongs to passes. All 50 pass only if pool0..pool4 all pass.
hard2 is reported separately (it shows whether pooling only the hard tasks is enough); it does not decide the 50.
Every pool result is kept, including failures.

## Unseen check (fixed 2026-12-05 before running, after the episode 0-9 pools all passed)
Same code (code_hashes.txt), pools, gates and driver; data = demo_clean episodes 10-19 of each task (never used during
development), subsets built by simbench/tools/robotwin_subset.py with SUBSET_START=10 into
simbench_data/robotwin_unseen, configs by the same autoconfig into calibgen_rig_unseen/setup_<task>. Output:
calibgen_rig_unseen/. Passes only if pool0..pool4 all pass; hard2 reported separately.
