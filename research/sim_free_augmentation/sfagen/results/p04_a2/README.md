# P0-4 Amendment 2: 9 RoboTwin tasks x 100 synthetic episodes (sfagen-v1.4-rc)

Code: tag `sfagen-v1.4-rc` = commit 9bb768f (the exact commit that generated the data). Protocol + amendment log: [PROTOCOL.md](PROTOCOL.md).

**Rule change (Amendment 2, registered before implementation):** joint speed/accel limits 1.3 / 1.6 x the source-demo envelope,
idle-joint floor 0.5, hand-speed band 0.6-1.25, matched clock only when no local-ladder scale passes, pool top-up (all eligible
source demos per 3 cm target, then a 2 cm grid) only when the pool is exhausted before N. Image gate, clearance margins, 3 cm grid
and selector unchanged.

| check | result |
|---|---|
| unit tests (`tests/test_amendment2_speed_rule.py`) | 6/6 |
| switch-off guard (old rule on new code, press_stapler) | identical selection (392 / 253 / 140 / 100) |
| RoboTwin regression, 18 R-list tasks, REP-1019 gate N=10 ([regression/gate.json](regression/gate.json)) | 18/18 PASS, median wall 392.5 s |
| regeneration ([progress.md](progress.md), [cost.md](cost.md)) | 9/9 tasks x 100 = 900 episodes (v1.3-rc: 851; lift_pot 51 -> 100 via top-up tier 1); 182 min |
| selected episodes passing the in-pipeline image gate | 900/900 |
| pre-push dataset checks ([prepush_check.json](prepush_check.json)) | 9/9 (no real episodes in synthetic-only; 3 identical camera keys; is_synthetic flag) |
| post-hoc ghost audit on final videos ([ghost/](ghost/)) | 0/900 flagged (cached audit, validated identical to the original on adjust_bottle) |

**Negative finding.** Of the 446 v1.3-rc speed-only rejects, the speed-only offline estimate predicted 276 recoverable
([estimate.json](estimate.json)); in the real run only 37 pass every check: 191 now fail swept-clearance collision (the speed
gate had been masking them; place_empty_cup 113, lift_pot 48), 159 still fail speed/timing, 13 image quality, 39 other
([speed_rejects_fate.json](speed_rejects_fate.json)). The top-up, not the looser speed rule, is what brought lift_pot to 100.

**Datasets** (Hugging Face, tag `v3.0`; cards in [cards/](cards/)): `ethanCSL/robotwin_<task>_lerobot_source_10_p04` (source demos
`demo_clean` 10-19), `..._sim_aug_100_p04` (synthetic only), `..._source_and_sim_aug_100_p04` (10 + 100, `is_synthetic` flag),
for adjust_bottle, lift_pot, dump_bin_bigbin, beat_block_hammer, handover_block, pick_dual_bottles, open_laptop, place_empty_cup,
press_stapler.

**Reproduce:** drivers in [drivers/](drivers/) (paths are this machine's): `drivers/run_all.sh` (generation, A2=1), `drivers/ghost_all.sh`,
`drivers/package_task.py TASK RUN_DIR SOURCE_ROOT OUT` + `drivers/check_hub.py`, `drivers/push_p04.py cards|push`; regression:
`regression/run_all.sh`.
