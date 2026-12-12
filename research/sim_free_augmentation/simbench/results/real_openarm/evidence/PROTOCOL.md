# OpenArm real-world tasks (append-only)

## 2026-12-12 12:30 REGISTRATION (before any OpenArm output with this code; user decisions 2026-12-12)
User decisions: real-world tasks before LIBERO; first pringles handover + battery insertion (same body-camera placement as the
URDF), zipper later (different camera placement); work on local branch real-openarm (from main-pipeline 3940f91), merge back to
main-pipeline only after a RoboTwin regression still gives 49/50.
Inputs (pinned): ethanCSL/openarm_pringles_lerobot_real_10_v01 @ b63cdec0, ethanCSL/openarm_insertbattery_lerobot_real_10_v03 @ 82426c71
(local artifacts/simbench_data/openarm_real/, linked in data_rigA/); URDF ethanCSL/openarm-isaaclab-assets @ 3f7deda3,
openarm_csl_description/openarm_bimanual_calibrated.urdf (sha256 a230c5191e7b6304, copy in artifacts/simbench_data/openarm_assets_3f7deda/).
Each: 10 demos, 30 fps, body_cam + wrist_cam + right_wrist_cam, state 16. Frame-0 difference: pringles and battery body cameras coincide;
zipper's body camera is placed differently (its own single-task rig, later).
Code: ce21a69 (= sfagen-v1.3-rc) + the committed docs (3940f91); no pipeline code change at registration.
Driver: run_rigA.sh = RoboTwin run_final.sh with only paths, URDF and dataset changed; run_final_task.sh, adopt_rig.py, set_flag.py
verbatim except paths. Same flags (H7), same gates, same quality-gate thresholds (frozen on RoboTwin sim images: if they misfire on
real frames, report, do not retune).
Registered changes for a small rig (reported as pipeline changes, RoboTwin 50-task rig unaffected):
- S2 calibration pool = all tasks of the rig (pool0 = both tasks here; identical to RoboTwin's rule when a rig has <= 10 tasks).
- S5 plane pre-pass: a rig with < 10 tasks uses every episode of every task (RoboTwin: first episode of every config of every 5th task,
  needs >= 10 free bottoms; that sampling failed on single-task Pringles 12-09).
- S3 wrist calibration deferred until before render (not needed for setup/plan; 12-09 Pringles fits were poor). How synthetic wrist
  views are produced is decided and registered before any render.
Known risk from 12-09 (older code 94de485): rig_calib own gate failed (single task), plane failed, ~12k candidates ~0 pass (unknown cause).
Phase 1 (this registration; diagnostic, no generation): S0-S2, S5, S6, S7 for both tasks in one capped unit, wall cap 90 min.
Then diag_candidates.py: per-candidate check results for 30 random candidates of 2 demos per task (seed 20261212), to see which rule
rejects. Also report: auto gripper-closed value, wrist key -> arm mapping, camera gates (R53b: held-out <= 2 px, agreement >= 0.25,
converged; no truth exists on the real rig). Full generation only after reporting phase 1 to the user.
Pass rules for the later generation (unchanged): setup G1-G4 (G6 n/a) + <= 900 s per task incl. rig share; generation E2E-65 gate.

## 2026-12-12 12:16 attempt 1 failed before any work (input copy incomplete, no method change)
S1 autoconfig crashed: "Mesh meshes/body_link0_noshell.stl could not be found" - my URDF copy came from a partial HF cache (1 of 25
meshes). Re-downloaded the full revision 3f7deda3 (URDF sha256 unchanged a230c5191e7b6304, all mesh files present). Logs moved to
attempt1/. Relaunched unchanged as unit realA2.

## 2026-12-12 12:25 MEASUREMENTS recorded for every real task (user request; same definitions as RoboTwin e2e_robotwin50)
- Setup time: per task setup_<t>/times.json (autoconfig, table, preflight, reconstruction, wall) + rig share = (S2 camera + S5 plane
  pre-pass + S3 wrist, when run) / tasks in the rig, from rig_seconds.tsv; scored by setup_score.py (G1-G4; time vs the 900 s
  Amendment-2 cap, setup_score's printed 600 s is stale). Note: the small-rig plane pre-pass runs every episode of every task, so its
  full cost is counted in the rig share. Failed attempts are listed with their wall time (attempt 1: ~1 s).
- Generation speed: fast_timing.json per stage (plan setup, plan+check, render, build, verify), e2e_times.json (gen wall), s per
  delivered episode, worker count; lazy_selection.json funnel (planned / evaluated / passed).
- Quality: in-pipeline quality gate per candidate (checks.json "quality", rejection rate), ghost check (ghost_check.json, scored vs
  not applicable), gate.py verdict, and a by-eye review page for the user (real demo next to synthetic episodes). Real-frame caveat:
  thresholds were frozen on simulated RoboTwin images and are not retuned.
- Resources: monitor.sh samples host memory (unit cgroup), load and GPU memory/utilisation every 2 s -> monitor/<unit>_{host,gpu}.log.
- One collector (collect_real.py, to be written before the first generation) builds real_results.json from these files; the paper
  table uses only that file.

## 2026-12-12 12:38 S2 camera calibration result (rig A, 2 tasks, 6 demo windows)
- rig_calib: 1238 s wall (tracks/silhouette 98 s, coarse 401 s, refine 824 s); converged; 3 attempts, all ok=false:
  held-out contour 2.64 / 2.69 / 2.71 px (gate <= 2 px: FAIL), agreement 0.29 / 0.27 / 0.28 (gate >= 0.25: pass). No truth on a real rig.
- The pipeline adopts the result and continues (same behaviour as 12-09); recorded as a camera-gate FAIL, not hidden.
- Time: 1238 s / 2 tasks = 619 s rig share per task before the plane pre-pass -> the 900 s per-task setup cap is at risk on a 2-task
  rig (RoboTwin amortised 2,844 s over 50 tasks).

## 2026-12-12 13:00 SETUP RESULT rig A (S5 plane FAIL, setup time FAIL) + diagnostic launched
- S5 plane pre-pass (all 20 demos, registered small-rig rule): 599 s, rig_table FAILED "too few free bottoms: 0". Cause read from the
  caches: every OpenArm object's free-fit bottom equals the table rule (lowest arm point - 5 mm, z 0.268 m), so none counts as free;
  on RoboTwin free bottoms sit ~3 cm above that rule. Hypothesis (unverified): the arm never comes near the table on OpenArm, so the
  rule puts the table too high and the fit is clamped at it. S6 ran with the rule table (no rig plane).
- S6 setup (W=10): pringles autoconfig 6 s + preflight/recon 167 s; battery 4 s + 414 s. setup_score: G1-G4 pass both.
  Time (rig share = (1238 S2 + 599 S5) / 2 = 918.5 s): pringles 1092 s, battery 1337 s > 900 s cap -> setup time FAIL both
  (setup_score prints its stale 600 s cap). Cause: one-time rig costs over a 2-task rig.
- Diagnostic: diag_candidates.py on copies diag/setup_<t> (same generation flags, quality gate not evaluated), 30 random candidates
  x first 2 demos per config, seed 20261212; unit realA3diag (40 min cap), monitor realA3mon.
- 13:05 diagnostic attempt 1 crashed in my script (source positions not frozen as sfagen.fast does); fixed, relaunched as realA4diag

## 2026-12-12 13:30 PHASE-1 DIAGNOSTIC RESULT (realA4diag; quality gate not evaluated)
- Pringles: 120 candidates (cfg_R ep1, ep2: 38 variations each; cfg_RL ep0: 41, ep8: 43; 30 sampled each): 27 pass (22 %).
  Fails: speed+accel above the demo envelope 48, swept clearance 19, accel 9, placement 8, joint limits 5, speed 3, IK 1. 627 s wall.
- Battery: 60 candidates (cfg_LRR ep0, ep1; 30 variations each, all evaluated): 13 pass (22 %). Fails: speed+accel 33,
  limits+speed+accel 6, accel 5, swept clearance 1, IK 2. 650 s wall.
- Compare: RoboTwin shake_bottle 20/85 evaluated passed kinematics (24 %). The 12-09 "~0 of 12k" does not reproduce with ce21a69.
  Dominant rejection = H5 same-speed rule (unchanged, intended).
- Host memory peak 5.3 GiB (single process, 1 GPU).
- Wrist views: the pipeline renders only cameras listed in wrist_render.cameras (none by default, as in the RoboTwin E2E); others are
  taken from the source demo. Same default kept for OpenArm (stated limitation: wrist frames are the source demo's).
- Open: table height = rule value (plane FAIL); effect on renders to be checked by eye in phase 2.

## 2026-12-12 13:40 PHASE 2 LAUNCH (user approved: generate 10 episodes each, then review page)
gen/e2e_task.sh = drivers/e2e_task_r67.sh with paths only (E=real_openarm/gen, SRC=real_openarm/run); same QG thresholds, N=10, W=6,
GPUs 0,1; ghost check e2e_ghost.py; verdict gen/gate.py (E2E-65 rule, unchanged). collect_real.py written before the run.
Unit realG1 (MemoryMax 54G, 60 min cap), monitor realG1mon. Then: review page (real demo next to synthetic, all 10 episodes per task).

## 2026-12-12 13:27 CORRECTIONS (append-only)
- Clock times: headers "12:30 REGISTRATION", "13:30 PHASE-1 DIAGNOSTIC RESULT" and "13:40 PHASE 2 LAUNCH" carry wrong times. Real
  times from file mtimes: registration written ~12:13 (run_rigA.sh 12:15, launched after it); diagnostic result written ~13:22
  (diag/status.txt 13:21); phase 2 launched 13:25 (gen/e2e_task.sh 13:24). Order unchanged (rules before data). log.md fixed too.
- Phase 2 attempt 1 (realG1) did no work: e2e_task.sh "copy fail" for both tasks because gen/run/ did not exist (driver needs it;
  same slip as r65solo 12-11). gate.py then failed (no run dir). Created gen/run, relaunched unchanged as realG2 (+ realG2mon).
- Setup resources (realA2, S2-S7): host memory peak 51.4 GiB (cap 54), GPU peak 17.0 / 17.8 GiB.

## 2026-12-12 14:30 PHASE 2 RESULT (realG2; gen/gate.json, real_results.json)
- Gate (E2E-65 rule, unchanged): PASS 1/2.
  - pringles_v01 PASS: rc 0, 10 eps, 507 s (50.7 s/ep), 2562 frames; planned 383, evaluated 134, passed 11; quality 11 checked /
    0 rejected; ghost 0/10 fails. Stages s: plan_setup 68, plan_check 378, render 40, build 58, verify 31.
  - insertbattery_v03 FAIL (time only): rc 0, 10 eps, 1074 s > 900 s (107.4 s/ep), 7164 frames; planned 291, evaluated 125,
    passed 10; quality 15 checked / 5 rejected; ghost 0/10. Stages s: plan_setup 277, plan_check 752, render 86, build 157, verify 79.
    Demos are ~2.9x longer than Pringles (729 vs 249 frames/demo); every stage scales with length.
- Resources realG2: host peak 36.7 GiB, GPU peak 20.1 / 14.1 GiB.
- Correction: my 13:47 chat count "22 quality checks" for Pringles double-counted the *_export copies; registered count 11.
- Insertion diagnostic (insertion_check.py, kinematic only): right TCP in the left-TCP frame vs the source demo on the same clock:
  end difference 0.00 cm in 10/10; differences only during the edited approach (26-31 % of frames, max = object shift 4-14 cm).
  The insertion phase is the source demo's relative motion, unchanged. Not evidence of physical insertion success.
- Next: review page review/index.html (all 20 eps vs source demo) for the user's by-eye verdicts.
- 14:22 correction: the header '14:30 PHASE 2 RESULT' was written at ~14:21 (realRev started 14:21:45 right after it).
- ~14:30 my by-eye spot check (3 battery eps, frames 4/6/8 s; review/my_checks/carry_sheet.png): small render defects the automatic
  checks pass: torn white edges on the carried charger (LRR0 6 s), a floating thin white streak (LRR3 4 s), white specks (LRR0, LRR6).
  End of episode matches the source. For the user's grading (cf. RoboTwin C3 pale/torn graded acceptable 12-12).
- Wrist views (copied from source): time-valid fraction pringles 39 %, battery 65 % (wrist_view_valid; both cams); the edited
  approach frames are flagged invalid. Copied wrist frames do not show the moved object.

## 2026-12-12 USER BY-EYE VERDICTS (review/user_verdicts_20261212.txt)
- pringles_v01: 1 OK / 10 DEFECT (R6 OK). Types: arm distortion (8, worse than RoboTwin; R0/R1 during the first move), can distortion
  too strong (R7, R8), ghost duplicate can at the initial position (RL0). By-eye gate: FAIL (automatic gate had passed: ghost 0/10, QG 0/11).
- insertbattery_v03: LRR0 DEFECT; rest not scored. User finding: only the charger is moved; the battery stays at its source position.

## 2026-12-12 FINDING (from the user's battery remark): only the FIRST grasped object is ever moved
- sfagen/autoconfig.py:234 writes variations.object_targets.object = "obj0" for every config. Objects = gripper-close events in
  time order; obj0 = first grasped. Later grasped objects stay at their source positions and are replayed; never-grasped objects
  (receptacles, targets) are not modelled as movable at all.
- Battery cfg_LRR: obj0 = L grasp (charger) moved; obj1/obj2 = R grasps (battery) unchanged -> user's observation confirmed.
- Same rule in RoboTwin: 40/106 configs (14 tasks: blocks_ranking_rgb/size, place_bread_basket/skillet, place_burger_fries,
  place_cans_plasticbox, place_dual_shoes, put_bottles_dustbin, put_object_cabinet, scan_object, stack_blocks_two/three,
  stack_bowls_two/three) have 2-3 distinct grasped objects; only obj0 moved. The 49/50 claim must say "first grasped object varied".
- Pringles cfg_RL: obj1 (L grasp after handover) has no same_object link -> likely cause of the user's duplicate-can ghost in RL0
  (unverified).

## 2026-12-12 15:25 GEN100: Pringles 100 synthetic episodes for the user's VLA training (user request)
- Current pipeline (ce21a69 + R67), same flags/QG/ghost check as phase 2; N=100, W=6, GPUs 0,1; out gen100/run/pringles_v01.
- One setting changed: target lattice grid_step_m 0.03 -> 0.015 (existing code option). Reason: at 3 cm the task has 383 planned
  candidates and phase 2 passed 11/134 evaluated (8 %) -> ~31 expected passes, short of 100. 1.5 cm: 699 targets (R 463, RL 236).
- Known quality: user by-eye on phase-2 Pringles 1/10 OK (arm distortion, strong can distortion, RL duplicate-can ghost); the same
  defects are expected here. Only obj0 (first grasped can) is moved. Synthetic-only; no real episodes; no Hub upload without approval.
- ETA estimate: ~2.8 s per evaluated candidate (phase 2) x ~1200 evaluated + render/build/verify x10 -> ~80-90 min (range 1-2 h).
- 15:27 launch attempt 1 ran an empty driver (my sed error; nothing generated); driver rewritten, relaunched as realG100b.

## 2026-12-12 16:40 GEN100 RESULT (realG100b)
- rc 0, 100/100 eps (R 87, RL 13), 2630 s (26.3 s/ep), 24,779 frames; planned 1537, evaluated 1068, passed 157 (15 %).
  Stages s: plan_setup 71, plan_check 1668, render 259, build 451, verify 251. Ghost check still running at 16:40.
- My by-eye first-frame sheet (review100/start_frames_100.png): all 13 RL episodes start with a duplicate can (same defect as the
  user's RL0 verdict; cause: post-handover left grasp treated as a second object). R episodes show one can.
- Recommended to the user: train on the 87 R episodes, or wait for the handover-identity fix. Nothing uploaded.
- 16:51 ghost check: 0/100 fails (finished 16:50). It misses all 13 RL duplicate cans: automatic check blind to this defect class.

## 2026-12-12 USER FINDING + few-shot proposal (not yet registered or run)
- User: SmolVLA trained on the 10 real Pringles demos (ethanCSL/openarm_pringles_lerobot_real_smolvla_10_v01) succeeded 19/20 real
  rollouts (ethanCSL/eval_openarm_pringles_real_async_rtc_smolvla_v01); source demos were placed at the test spots (4 corners + middle),
  so augmenting 10 demos hits a ceiling. Proposal: generate from 1-2 demos, then sweep the number of synthetic episodes.
- Source positions (recon, robot frame): 5 clusters of 2 = (7,6) (0,1) (4,5) (2,3) corners + (9,8) middle; arena 14.5 x 14.3 cm.
  Reach with 11 cm cap: N=1 demo 9 covers all source spots within 12.6 cm (bottom corners just outside); N=2 demos 1+4 within 11.8 cm.
  Demos 0 and 8 have the handover bug (RL group) -> avoided. Figure: fewshot/coverage_topdown.png.
- Side observation: projecting source positions into the body camera with the rig calibration lands ~5 cm off the cans
  (fewshot/coverage.png): further sign of the camera / table-height error.

## 2026-12-12 17:50 P0-1 REGISTRATION: F1 handover identity (user approved "solve P01 now")
- Root cause (measured): in Pringles demos 0 and 8 the left close and the right open fall on the SAME frame (164, 155); in the
  other 8 demos the right opens 1-4 frames after the left close. task_structure sorts events with opens before closes at equal
  frames, so the right hand no longer "holds" at the left close -> new object obj1 (group RL) -> duplicate can (13/100 gen100).
- Fix F1: at equal frames, process closes before opens (a release on the same frame as the other hand's grasp is a hand-over,
  the boundary case of the existing rule "o releases within 60 frames"). Switch: autoconfig --handover-ties (default OFF).
- Checks, decided before results:
  C1 unit test: tie case -> one object; existing non-tie cases unchanged.
  C2 RoboTwin safety: task_structure patterns + same-object candidates for all 50 RoboTwin datasets with switch ON vs OFF;
     any change is listed and inspected (expected: none or handover tasks only). No RoboTwin regeneration in this step.
  C3 Pringles: with switch ON, demos 0 and 8 parse as one object (group R); setup rerun (W=10) into run_f1/, generate N=10
     from demos 0 and 8 only, eye review page (user) for duplicate cans and distortion. Same gates/QG/flags as phase 2.
  Pass = C1 pass, C2 no unintended change, C3 0/10 duplicate cans on the user's review. Distortion is graded but not part of F1.
- correction: the header above says 17:50; it was written at 17:48 (before any F1 code).
- 17:54 F1 C1 PASS: 187 unit tests OK (new tests/test_handover_ties.py; the test exposed a second boundary: the hand-over rule
  looked for a release strictly after the grasp frame; same-frame release added under the same switch).
  C2 PASS: patterns + same-object candidates identical ON vs OFF for all 50 RoboTwin tasks (500 demos) and battery; only change
  Pringles demos 0, 8: RL -> R (f1/c2_diff.json, f1/c2_diff_dustbin.json). C3: setup with the switch gives one group R [0..9]; generation running.
- 18:16 F1 C3 result: setup with the switch 3.6 min (recon 161 s), one group R [0..9]. Generation N=10 from demos 0, 8: rc 0,
  836 s; planned 340, evaluated 236, passed 14 (all from demo 8; demo 0: 0/170, mostly speed/accel). My first-frame check: 0/10 two cans
  (gen100 RL: 13/13). Distortion still visible (faded right arm at ~1 s, torn can top). Ghost check 0/10. Awaiting the user's eye review.

## 2026-12-12 18:45 DIAGNOSTIC T10 (user request): fitted camera tilted 10 deg up (not a method change)
- Question: is the oversized / sheared can a camera problem? User observes the real body camera ~10 deg higher than expected.
- Change: in the work-dir calibration.json only, rotation composed as R_fit @ Rx(theta) so the optical axis looks 10 deg less
  downward (58.6 -> 48.6 deg below horizontal); position and focal unchanged. Applied after adopt_rig, before reconstruction,
  so objects/table are rebuilt with the tilted camera. Everything else = F1 run (switch --handover-ties, demos 0+8, same flags/QG).
- Matched targets: positions_xy_m = the 10 positions selected in the F1 run (f1/gen lazy_selection.json), N=10 (fewer if some
  fail the unchanged checks). Output tilt/. Compare pairs at the same position by eye (user). A hand-set camera is a diagnostic only.
- 19:09 T10 correction before launch: the renderer's camera (cfg_R.yaml, pooled rig prior + rig params7) looks 65.3 deg below
  horizontal, not 58.6 (that number paired the rig params7 with the task-level cfg.yaml prior). T10 therefore = 65.3 -> 55.3 deg.
  Matched: source demo 8 only, explicit positions_xy_m = the 10 F1-selected targets (same robot motion). Drivers tilt/*.sh.
- 19:15 T10 attempt 1 (same world targets): the tilted camera moves the reconstructed source-8 can by 4.9 cm (y -0.012 -> -0.061),
  so the same world targets = different shifts = different motion; 1/10 passed (speed/accel). Not a matched comparison.
  T10b: targets = F1 shift vectors from source 8 added to the tilted source position (identical robot motion). Generation only, tilt/gen2/.
- 19:17 T10 result (diagnostic, negative for "camera too low"): with the fitted camera tilted 10 deg up, reconstruction of demo 8
  fits the can as a 17.0 x 16.2 x 18.0 cm box (fitted camera: 5.9 x 7.4 x 18.2 cm; real can diameter ~7.5 cm); generation T10b
  (identical F1 shifts) 0/10 pass (speed ratio up to 3.8 vs 1.2 with the fitted camera); attempt 1 1/10. Overlay tilt/overlay.jpg:
  robot-model points with the fitted camera lie on the real arms, with the tilted camera ~100 px off. Conclusion: the fit already
  finds a camera close to the real one; the user's ~10 deg difference is vs the URDF camera frame, whose orientation the pipeline
  does not use. The oversized can is not explained by a 10 deg camera tilt. Open causes: residual 2.64 px, table-height fallback,
  box enclosure. No episodes to show (none passed).

## 2026-12-12 19:47 DIAGNOSTIC CYL (user request): cylinder proxy for the Pringles can, size from the pipeline's own fits
- Question: is the oversized / sheared / jagged can caused by the box proxy shape? User's tape measurement is NOT used.
- Change: cfg_R objects.obj0.proxy = {type: cylinder, radius: 0.0325, length: 0.172}: radius = mean of the median F1 box
  widths (6.7, 6.3 cm) / 2, length = median F1 box height, over the 10 F1 source demos. The shape choice is forced by hand
  (diagnostic only; P1-6 would choose automatically). Known confound: the existing cylinder path fits the table height jointly
  with the pose, and the setup's table stage runs for cylinder configs, so table height also changes; recorded, not separable here.
- Matched: F1 run otherwise (switch --handover-ties), source demo 8, targets = F1 shift vectors added to the new source-8 position.
- Read-out: user eye comparison of new vs F1 pairs; record cylinder silhouette IoU and table z.
- 20:03 CYL result: setup rc 0 (table z 0.2677 in both runs, cylinder silhouette IoU 0.66-0.80 over 10 demos; the table confound
  did not materialise). Source-8 can moved 0.4 cm. Generation 7/10 passed (3 speed/accel, the same rule), all shifts identical
  to the F1 pairs (checked in sfa_provenance). My visual check of 7 pairs: the box's jagged corner at the lid and the lean are
  gone with the cylinder, outline round, can looks closer to real size. Awaiting the user's eye review (cyl/review/compare.html).
  Indicates the proxy shape is a main cause of the can distortion. RoboTwin effect untested.

## 2026-12-12 20:19 REGISTRATION P0-2 camera diagnosis (CAMDIAG; analysis only, pipeline code unchanged)
- Question: why the rig A camera fit leaves 2.64 px held-out contour error (RoboTwin 1.25), and whether the cause is
  (L) lens distortion, (T) camera/joint timing, (M) robot model vs real arm. Camera angle already ruled out (T10).
- Data: rig camera = rig/calibration.json params7 on the rig cfgs' shared guess. Arm masks rebuilt exactly as rig_calib does
  (calibrate._recon_job, masks_only, photometric lag, every 4th frame, agreed contour: agree 0.3, half 8).
  Fit split = the 6 rig_calib demos (battery 0,1,2; Pringles RL 0, 8; R 1). Held-out = battery 4, 6; Pringles R 3, 5.
- Metric: mean distance (px) from the projected robot's outer contour points to the nearest real arm-mask edge, points within
  10 px (x W/640), objects' neighbourhood and image border excluded (as the fit).
- L: refit on the fit split with the same 3-iteration nearest-edge ICP, (a) pose + focal vs (b) pose + focal + k1, k2
  (+ (c) principal point). L is a cause if (b) lowers the HELD-OUT mean by >= 0.3 px and >= 10 % vs (a).
- T: joint states re-sampled at offsets d in {-2,-1,-0.5,0,+0.5,+1,+2} frames around the fitted lag. T is a cause if the
  best d lowers the held-out mean by >= 0.3 px vs d = 0, or if at d = 0 the fastest quarter of frames has >= 1.5x the
  error of the slowest quarter.
- M: per robot geometry (>= 500 points): M is a candidate if a geometry's mean is >= 2x the median of geometry means on BOTH
  splits; those parts are listed.
- Outputs camdiag/: results.json, figures; no pipeline change, no generation. Fixes chosen only after this result.
- 20:31 CAMDIAG result (registered rules applied, no change after seeing data): 10 demos, 1,230 frames, ~1.5 M contour points.
  Mean edge error 2.27 px held-out (2.25 fit). L: pose+focal refit 2.341 -> +k1,k2 2.337 (gain 0.005 px; +principal point
  2.309) -> NOT a cause. T: shifts -2..+2 frames 2.27-2.29 px (best +0.5, gain 0.002 px); fast/slow quarter 1.00 -> NOT a
  cause. M: 16 parts 1.68-2.76 px (median 2.24, flag line 4.5) -> none flagged. Image map 1.7-3.0 px with no edge growth.
  Reading: a uniform ~2.3 px floor, consistent with mask-edge noise on real compressed/blurred video (or a uniform silhouette
  offset; the unsigned metric cannot separate them), not a camera-model error. F6 (lens) not supported. No camera fix.
  Figure camdiag/camdiag.png, numbers camdiag/out/results.json.

## 2026-12-12 21:02 REGISTRATION MERGE CHECK (real-openarm -> main-pipeline)
- Inventory: the only pipeline-code difference vs origin/main-pipeline (3940f91 = merge base) is F1 in sfagen/autoconfig.py
  (+ tests/test_handover_ties.py), uncommitted; the 29 committed files are results/evidence/docs only. Diagnostics (T10, CYL,
  CAMDIAG) live in artifacts/, not in the pipeline.
- Check: autoconfig for all 50 RoboTwin tasks + the 2 real tasks with (A) main-pipeline code (git archive 3940f91),
  (B) branch code switch OFF, (C) branch code switch ON; every output file compared after replacing the run-directory prefix.
  Unit tests on the branch code.
- Rules: merge with the switch OFF (default) only if B == A for all 52 tasks and tests pass. C may differ from A only in
  tasks whose demos have a same-frame close/open; any other difference blocks turning the switch on. Turning the switch ON by
  default stays under the original merge rule (full RoboTwin rerun + eye review), not decided here.
- 21:05 MERGE CHECK result: unit tests 187/187 OK (branch code). 156 autoconfig runs rc 0. 263 output files per variant
  compared (run-dir prefix replaced; autoconfig.json without its wall-time field "seconds", the only field that differed):
  B (switch OFF) == A (main-pipeline) for 52/52 tasks. C (switch ON) == A for all 50 RoboTwin tasks and battery; only
  pringles_v01 differs (groups R [1-7, 9] + RL [0, 8] -> one group R [0-9]). Rule met for merging with the switch OFF.
  Turning the switch ON by default: configs identical for all RoboTwin tasks, decision left to the user (original rule = full rerun).
  merge_check/compare.json, rc.txt, logs.
