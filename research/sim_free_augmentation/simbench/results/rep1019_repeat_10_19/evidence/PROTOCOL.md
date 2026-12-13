# REP-1019: release sfagen-v1.3-rc on RoboTwin-50 source episodes 10-19 (registered 2026-12-13 01:27, before launch)

User approval 2026-12-13 ~00:45: "run source 10~19 for a full run ... see if we can safely say nearly all tasks pass completely".

## Question
Does the released pipeline pass RoboTwin-50 end to end when every task's source demos are different recordings
(RoboTwin episodes 10-19, local dataset artifacts/simbench_data/robotwin_unseen, 10 episodes x 50 tasks)?

## Data status (claim scope)
NOT untouched: the 5 Dec calibration table used episodes 10-19 (Codex review 12-12 section 7). This run tests
**repeatability on different source demos**; it must not be called "unseen". A verified-disjoint set is a separate item (TODO P2-3).

## Fixed inputs
- Code: tag sfagen-v1.3-rc = ce21a69, worktree /home/stanley/Stanley_ws/lerobot_openarm_v13rc (detached; no edits).
- Rig products reused from final_strict (camera calibration, wrist focal, rig plane, rig share 56.9 s): calibration is per rig by design (R16).
- Setup: setup_task.sh = final_strict/run_final_task.sh (release S6 settings, W=10), only data dir, output dir, code dir changed.
- Generation: gen_task.sh = published drivers/e2e_task_r67.sh (N=10, W=6, one automatic retry at W=4, same quality gate QG), only paths changed.
- Driver SHA256: see SHA256SUMS. Unit: systemd-run --user rep1019, MemoryMax=42G, MemorySwapMax=0, OOMPolicy=continue, RuntimeMaxSec=18h.

## Deviation from the release scoring
- G6 (block truth) not applied: the truth files index the development episodes 0-9. G1-G5 unchanged.

## Gates (unchanged from v1.3-rc)
- Setup pass: no G1-G4 failure and own setup time + 56.9 s rig share <= 900 s.
- Generation pass (gate.py): rc 0, 10 episodes, all 10 selected pass the quality gate, ghost fail 0, gen wall <= 900 s.
- Suite: median generation wall <= 600 s.
- End-to-end pass = setup pass and generation pass. open_microwave counts like every other task.

## Pre-declared reading
- "Nearly all tasks pass on different source demos": >= 48/50 end-to-end AND median <= 600 s.
- "Most tasks pass": 45-47/50. Below 45: report the failures with causes.
- Any failure is reported as is. No fixes, no reruns beyond the automatic W=4 retry. Exception: an infrastructure crash
  (driver upgrade, CUDA 804, power loss) may be rerun once, and is reported as such.
- "Pass completely" also needs the user's eye review (3 episodes per task, as in v1.3-rc). Automatic gates alone do not support it.
- Development result for comparison: setup 50/50, generation 49/50 (median 427 s), eye 49/49.
- 2026-12-13 01:30 FIX before results: gen copy failed on task 1 (missing run/ dir, driver bug); unit stopped, partial 2nd setup deleted, mkdir run/ added to run_all.sh; restarted. adjust_bottle setup (rc 0, 180 s) kept. Setup timings unaffected.
- 2026-12-13 02:10 AMENDMENT (infrastructure, before reading any task's quality): the 42G MemoryMax I set (the release run had none)
  OOM-killed setup reconstruction workers at W=10 on the two 5-config tasks blocks_ranking_rgb and blocks_ranking_size
  (recon rc 1, missing recon caches -> generation FileNotFoundError in both attempts). Cap raised live to 54G for the rest.
  Both tasks rerun once at the end with identical settings (rerun_infra.sh, unit rep1019b, waits for rep1019); first attempts kept in
  infra_first_attempt/. Reported both ways: primary = rerun result; first attempt listed as infrastructure failure.

## RESULT (appended 2026-12-13 15:12, after INFRA-RERUN ALLDONE)
- summary.json: setup 46/50, gen 49/50, e2e 45/50, gen median 404 s -> registered verdict **"most"** (45-47), NOT "nearly all".
- Gen fail: open_microwave (3/10 eps, 1236 s; same known limitation as release).
- Setup quality fails (gen itself passed for all four):
  - G2 click_alarmclock cfg_R ep8 obj0, grab_roller cfg_LR ep4 obj0: seg tcp_fallback, "fit too few views" -> default 5x4x8 box.
  - G3 place_can_basket cfg_LR ep9 obj1, place_object_basket cfg_LR ep7 obj1: fit ok, tcp offset ~19 cm (basket).
- blocks_ranking_rgb/size infra reruns (W=10, 54G): both pass; first attempts kept in infra_first_attempt/.
- Gates not changed after data. User eye review pending.

## USER EYE REVIEW (appended 2026-12-13, review/user_verdicts_20261213.txt)
- 47/49 shown tasks OK; DEFECT: adjust_bottle (bottle appears separated), beat_block_hammer (hammer and block blend).
- Both defects are on tasks that PASSED all automatic gates (ghost 0/10) -> automatic ghost check missed them.
- 4 setup-flagged tasks all OK by eye (flagged demos fed no delivered episode).
- "Pass completely" (auto gates + eye): 43/50. By eye only on generated output: 47/50.
- 2026-12-13 user decision: adjust_bottle, beat_block_hammer reclassified ACCEPTED MINOR DEFECT (consistent with 12-12 standard).
  Pass completely (auto + eye) = 45/50. Registered verdict unchanged: "most". Both kept as ghost-check miss cases.
