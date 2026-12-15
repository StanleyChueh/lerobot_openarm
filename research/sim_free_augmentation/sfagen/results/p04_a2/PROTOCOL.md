# P0-4 matched policy study on RoboTwin (registered 2026-12-14, before any generation or training)

User approval 2026-12-14: "Yes" to: write and register the protocol (about 9 tasks incl. open_laptop, place_empty_cup,
press_stapler, clean-vs-flawed comparison) and generate 100 episodes per task on this machine. Training and evaluation
are run by the user; nothing here authorizes training, pushes or Hub uploads.

## Questions
- H1 (main): does adding 100 sfagen synthetic episodes to 10 real demos raise policy success (pooled over tasks)?
- H2 (flaws): on tasks with many defect-flagged candidates, does synthetic data that FAILED the automatic quality gate help
  less than data that passed? Does it still help over real-only?
- H3 (dose, descriptive): 10 real + 50 synthetic vs 10 real + 100 synthetic.
- Covariate (descriptive): gain vs each task's measured image-defect level (automatic scores, no threshold).

## Data
- Real demos: RoboTwin 2.0 demo_clean episodes 10-19 of each task (local artifacts/simbench_data/robotwin_unseen; source
  repo lerobot/robotwin_unified). NOT untouched: they were used in the 5 Dec rig calibration table. That matters for the
  pipeline's calibration claim, not for policy evaluation (policy is evaluated on fresh simulator seeds).
- Pipeline: release sfagen-v1.3-rc (lerobot_openarm_v13rc, commit ce21a69, tree clean), REP-1019 setups reused unchanged
  (rep1019/setup/setup_<task>), REP-1019 generation driver (rep1019/gen_task.sh) with only N 10 -> 100 and the output dir
  changed (gen_task.sh here; diff = those two values). Production quality gate (QG) as REP-1019. Rounded-box switch NOT used.
- Held-out demos 20-29 are not used or opened.

## Tasks (9), stratified by published difficulty = RoboTwin 2.0 ACT Easy success with 50 clean demos (LITERATURE.md 12-10)
| Stratum | Task | ACT Easy | REP-1019 quality-gate rejections |
|---|---|---|---|
| easy | adjust_bottle | 97 | 6/22 |
| easy | lift_pot | 88 | 2/15 |
| medium | dump_bin_bigbin | 68 | 6/19 |
| medium | beat_block_hammer | 56 | 5/18 |
| hard | handover_block | 42 | 0/11 |
| hard | pick_dual_bottles | 31 (unverified, Appendix K summary) | 2/13 |
| flaw / articulated | open_laptop (articulated) | 56 (unverified) | 32/44 |
| flaw | place_empty_cup (clear cup) | 61 (unverified) | 20/30 |
| flaw / articulated | press_stapler (articulated) | 31 (unverified) | 0/11 |
Selection rule (fixed before data): pass REP-1019 generation gate; exclude P1-7 known-issue tasks (click_alarmclock,
grab_roller) and floor tasks (ACT Easy <= 10: hanging_mug, move_pillbottle_pad); open_microwave excluded (fails the gate).

## Training sets (arms), per task
- A  = 10 real.
- B  = 10 real + 100 synthetic (production: passed every gate).
- B50 = 10 real + the first 50 of B's synthetic episodes in selection order (no re-draw).
- F  = 10 real + 100 flawed synthetic, only open_laptop and place_empty_cup (the tasks with enough rejected candidates):
  candidates that passed every kinematic/safety check but FAILED the R65c quality gate, rendered by the same pipeline
  (render,build on a selection of those candidates). Draw rule: round-robin over source demos, variation order. If fewer
  than 100 exist, use all and report the count (no top-up from passing candidates). F data is a labelled study arm only,
  never production or published as clean data.
- REF = 50 real (RoboTwin demo_clean) is DEFERRED until after the held-out run (it would include demos 20-29).
If a task reaches fewer than 100 passing synthetic episodes, B uses all reached; the shortfall is reported, not hidden.

## Policy, training and evaluation (user runs; fixed now)
- Policy: ACT first (difficulty reference is ACT). A VLA (SmolVLA or pi0.5) only on arms/tasks chosen after the ACT
  result, under an amendment registered before that training.
- Same hyperparameters and the SAME number of optimizer steps for every arm of a task (not epochs). 1 training seed per
  arm; a second seed only if budget allows, for all arms of that task.
- Evaluation: RoboTwin 2.0 Easy (demo_clean) setting, 100 rollouts per policy, identical evaluation seeds across arms.

## Decision rules (fixed now)
- H1: pooled over the 9 tasks, B vs A, Cochran-Mantel-Haenszel test stratified by task, one-sided p < 0.05 -> "synthetic
  data improves success". Per task: success with Wilson 95% CI and Newcombe CI of the difference; per-task claims only where
  that CI excludes 0.
- H2: on the 2 F tasks pooled (CMH): "flaws hurt" iff B > F with one-sided p < 0.05; "flawed data still helps" iff F > A with
  one-sided p < 0.05. Otherwise "not shown". Any outcome is reported.
- H3 descriptive (difference with CI, no claim threshold).
- Covariate: per task, ghost p95 and renderer distortion of the B set (automatic, existing scorers); plotted vs B - A gain.
- Generation (informative): per task rc, passing N, quality checked/rejected, wall time, automatic ghost check.

## Log (append only)
- 2026-12-14 08:57 Registered; SHA256SUMS written; generation launched (unit p04gen).
- 2026-12-14 09:30 Added informative resource logging (resmon.sh -> resources.csv, 5 s; unit p04resmon, started after adjust_bottle finished) and cost_summary.py (per-task wall, CPU core-h, peak RAM, GPU mem/util). No rule changed.
- 2026-12-14 10:05 lift_pot: rc 0 but only 51/100 episodes (shortfall 49): all 246 planned candidates evaluated, 51 passed; source demo 2 gave 0. Reported as shortfall per protocol (B uses all 51). adjust_bottle ghost 0/100.
- 2026-12-14 10:38 dump_bin_bigbin 100/100 (21.9 min); lift_pot ghost 0/51. Note: unit RAM peak 46 GiB vs MemoryMax 48 GiB (informative).
- 2026-12-14 11:35 Amendment (scheduling only, user request): post-generation automatic ghost check (e2e_ghost.py, informative, does not change data) removed from the per-task driver from the next task on (old driver kept as gen_task.with_ghost.sh; file replaced atomically so the running task is not disturbed). In-pipeline R65c quality gate unchanged. Ghost checks for the remaining tasks run after generation (needed for the descriptive covariate). beat_block_hammer's check (started by the old driver instance) is stopped when it starts and rerun later.
- 2026-12-14 12:14 handover_block done (see cost.md).
- 2026-12-14 12:33 pick_dual_bottles done (see cost.md).
- 2026-12-14 13:06 open_laptop 100/100 (33.0 min; 128 passed of 372 evaluated; per source uneven: demo 5 gave 0, demo 1 gave 1).
- 2026-12-14 13:23 place_empty_cup 100/100 (16.7 min; 102 passed of 408 evaluated - near the candidate limit).
- 2026-12-14 13:37 Generation ALLDONE: 9/9 rc 0, 851 synthetic episodes (8 tasks 100/100, lift_pot 51/100), 3.06 h generation wall in total
  (cost.md / cost.json; resources.csv from 09:28). Deferred ghost checks for 6 tasks launched (ghost_rest.sh, unit p04ghost).
- 2026-12-14 14:20 Informative cost figures: figures/1-5 (make_figures.py; stage_timing.json, stage_resources.json, candidate_outcomes.json). lift_pot shortfall cause: all 246 candidates checked, 21 % passed (114 speed/IK rule, 59 same-arm collision margin at frames 3-12, 7 quality gate).

## 2026-12-14 15:14 deferred post-hoc ghost check (measurement only, unit p04ghost Result=success)
0 ghost failures in all 9 tasks: 0/851 episodes (adjust_bottle 0/100, lift_pot 0/51, dump_bin_bigbin 0/100, beat_block_hammer 0/100, handover_block 0/100, pick_dual_bottles 0/100, open_laptop 0/100, place_empty_cup 0/100, press_stapler 0/100). Supports removing it from the generation loop (11:35 amendment): the in-pipeline gate already catches what it would.

## Amendment 2 (registered 2026-12-14, before any implementation, generation or training under it)
Motivation: offline analysis of the P0-4 candidates (speed_review/, later_checks_review/): 446 speed/accel-only rejections,
caused mainly by (a) the local clock easing its slow-down to zero at the span ends while the edit ramp still moves (stretch s
lowers peaks only ~sqrt(s)), (b) per-joint demo envelopes near zero for joints idle in the demos, (c) the hand-speed band.
User decisions 2026-12-14: hand-speed eye check (0.61 OK, 0.55 too slow); keep image-quality gate unchanged; keep the
collision margin unchanged (real-robot safety; model distances are not physical distances); keep the 3 cm grid.
Rule changes (generator, all tasks, task-agnostic):
1. Retiming clock `matched`: per-frame slow-down equal to what the joint limits require, applied only inside the stretchable
   spans of the local clock (no slow-down of unedited footage), smoothed; replaces the fixed 1.0-3.0 local ladder.
2. Idle-joint floor: per-joint speed and accel envelope = max(demo envelope, 0.5 x the largest envelope of the same arm).
3. Joint limits 1.30 x speed / 1.60 x accel of the envelope (was 1.25 / 1.5); upper end supported by the literature report.
4. Hand-speed band (R12 speed_similarity) 0.6-1.25 (was 0.8-1.25).
5. Candidate top-up: if a task's candidate pool is exhausted before N passing, extend it in this fixed order:
   (i) same 3 cm target positions assigned to all eligible source demos within max_shift (was nearest 4);
   (ii) if still short, 2 cm grid over the same area. max_shift (11 cm) never changes. Still short -> report shortfall.
Unchanged: image-quality gate (R65c, ghost 30 / object 0.126 / leftover 400), swept-clearance margins (source_margins,
demo min - 1 mm, free 20 mm), 3 cm grid and even-spread selector, N = 100, all other checks.
Offline estimate on saved P0-4 candidates (kinematics + band only; later checks applied at measured per-task rates):
speed rejects recovered 319/446; passing candidates 1156 -> ~1349; lift_pot pool 246 -> 423 with top-up (i), expected ~118 passing.
Acceptance before use: unit tests for the new clock/floor/top-up; RoboTwin regression (generation + checks only); then
P0-4 regeneration of all 9 tasks under Amendment 2 (old data kept, not overwritten). No training has used either data set.
- 2026-12-14 Amendment 2 clarifications (before any implementation run; advisor review): (a) rule 1 is "existing local ladder
  first (1.0-3.0), matched clock only if no ladder scale passes", so every candidate passing today still passes (all limits only
  loosen); (b) matched slows only frames whose joint limits are exceeded (no blanket 5 % stretch as in the offline prototype);
  (c) each stretched span adds an integer number of frames so unedited frames stay bit-identical copies (unit-tested);
  (d) all new behaviour behind config keys whose defaults reproduce v1.3-rc; switch-off guard: one task re-planned with the old
  config gives an identical lazy_selection.json; (e) offline recovery estimate re-run with the production functions.
  Regression (registered now): the 18 p16 R-list tasks, REP-1019 gate (rep1019/gate.py, N=10, incl. its post-hoc ghost check),
  new code + Amendment-2 config; every task passing under v1.3-rc must pass; any new failure = FAIL (named), no switch.
- 2026-12-14 18:20 Amendment 2 switch-off guard PASS (press_stapler, v1.4 code + v1.3-rc rule: lazy_selection identical, 392/253/140/100). Regression started (18 R-list tasks, p04_a2/regr).
- 2026-12-14 18:37 Amendment 2 offline estimate with production code (p04_a2/estimate.py -> estimate.json; clarifications a-c applied): 276/446 speed-only rejects now meet joint limits + band (ladder 189, matched 87; prototype had 319). Per task recovered/rejects: lift_pot 51/62, place_empty_cup 121/153, open_laptop 41/93, press_stapler 30/37, dump_bin_bigbin 15/35, handover_block 8/30, pick_dual_bottles 8/34, adjust_bottle 2/2. Informative; no parameter changed after it. Later checks (collision, image) not run here.
- 2026-12-14 21:38 Amendment 2 regression PASS 18/18 (p04_a2/regr/gate.json): rc 0, 10 eps, 10/10 selected quality pass, ghost 0, wall <= 900 s for every R-list task; median wall 392.5 s (REP-1019 v1.3-rc run: all 18 pass).
- 2026-12-14 21:38 committed 9bb768f, tag sfagen-v1.4-rc (local). 9-task Amendment 2 regeneration started (unit p04a2gen, p04_a2/run, A2=1); per-task tables p04_a2/progress.md + cost.md.
- 2026-12-14 22:26 restarted regeneration: ghost check + tables moved to a per-task nice'd unit (post_task.sh) after adjust_bottle's in-line ghost check took 28 min; partial lift_pot moved to run_aborted_lift_pot_2226 (not used).
- 2026-12-14 22:58 user decision: post-hoc ghost audit runs for all tasks after generation (ghost_all.sh, unit p04a2ghost); per-task post step now only rebuilds tables. Data and gen times unaffected.
- 2026-12-15 01:10 Amendment 2 regeneration DONE (p04_a2): 9/9 tasks 100 episodes (900; v1.3-rc run 851), rc 0, every selected episode passed the in-pipeline quality gate; gen wall total 182.4 min (progress.md, cost.md). lift_pot 51->100 via top-up tier 1 (+177 candidates; 2 cm tier not used). Fate of the 446 v1.3-rc speed rejects (speed_rejects_fate.json): 37 now pass all checks, 159 still fail speed/timing, 191 pass speed but fail swept-clearance collision (place_empty_cup 113, lift_pot 48), 13 image quality, 39 other checks, 7 unchecked. Negative finding: the speed gate had been masking collision failures; the speed-only estimate (276) overstated the gain. Post-hoc ghost audit running (p04a2ghost).
- 2026-12-15 02:02 PUBLISHED: GitHub main-pipeline 4751038 + tag sfagen-v1.4-rc (9bb768f); 27 new public HF repos ethanCSL/robotwin_<task>_lerobot_{source_10,sim_aug_100,source_and_sim_aug_100}_p04, v3.0 tags verified, episode counts verified from the Hub, LeRobotDataset load check (press_stapler source + mixed) OK. Ghost audit still running; cards say pending until then.
- 2026-12-15 09:41 post-hoc ghost audit DONE: 0/900 flagged (0/100 per task). First run OOM-killed (3-parallel, 24G cap) after adjust_bottle; remaining 8 run with e2e_ghost_cached.py (Recon cached per source demo, v1.4 path), validated identical to the original script on adjust_bottle (100/100 values). Hub cards (18 synthetic/mixed) updated README-only; data + v3.0 tags unchanged.
