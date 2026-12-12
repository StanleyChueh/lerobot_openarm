# final_strict PROTOCOL (append-only)

## 2026-12-09 03:55 REGISTRATION R58: final strict run - only the URDF + the 50 RoboTwin datasets (RGB + joint states)
Driver run_final.sh (stages skip when done; one capped unit, nothing heavy beside it). No hand-made input: no camera guess,
no simulator config, no task pool list, no rig table file, no per-task flag. Derived products:
- S0 rigs/pools: tools/derive_rigs.py (same robot_type + URDF sha256 + image keys/shapes = one rig; sorted chunks of 10 =
  compute split). Result: 1 rig, 5 pools.
- S1 autoconfig --strict-inputs per task (prior from URDF + joint states, finger_open from the URDF).
- S2 per pool: sfagen.camera_prior (pooled) + rig_calib --set intrinsics=fit,focal_grid=5 (R53b).
- S3 wrist focal: sfagen.wrist_calib (R54 + amendment 2) over the rig, written by tools/set_wrist_intrinsics.py. R54's own
  reprojection gate FAILED on pool1 (2.0 / 3.6 px > 1.5 px) - used as a labelled estimate; the wrist render gate decides.
- S5 rig table plane: tools/rig_table.py over a pre-pass (first episode of every config of every 5th task, no plane).
  Check on c50 caches: all 50 tasks median 0.7402 m, every-5th sample 0.7414 m (hand file 0.7394, simulator 0.74).
- S6 every task's setup alone (run_final_task.sh = run_v14 flags: R18b..R47 + R56 + R57 + R57b), with adopt_rig.py.
Gates per task (unchanged): G1-G4, G6 as setup_score.py; G5 <= 600 s = the task's own setup + its share of S2 (pool wall /
pool tasks) + S3/50 + S5/50; G7 by eye; G8 generation-ready census. Camera gates of R53b per pool (fx within 2 %, <= 3 mm,
held-out <= 2 px, agreement >= 0.25, converged). Episodes: the same seen episodes as c50; an unseen-episode run follows.
Render config for G7/G8: membrane_fill (R50) + arm_hole_inpaint fill_keep (R55e).
Status: R53b pool timing under strict inputs (1460-2545 s/pool = 146-254 s/task) makes G5 fail for most tasks -> a registered
exact speed change of the coarse focal search is needed before S2 runs here.

## 2026-12-09 04:01 R58 AMENDMENT 1 (before any R58 stage ran; no R58 result seen)
1. Pools by stride, not contiguous chunks: pool k = sorted tasks[k::n] (derive_rigs.py, test updated). This equals the
   calibgen_strict / calibgen_rig pools exactly (checked), so the hand pool list is now a derived rule.
2. One body-camera calibration per rig (R16), not one per pool: S2 calibrates the rig's pool 0 only (= sorted[::5], the same
   sample as S5). Pools 1-4 (calibgen_strict, R53b) are a cross-check of the rig camera, reported with every gate verdict;
   any pool failure is reported as a generality limit even though pool 0 is adopted. G5 unchanged (<= 600 s); rig share =
   S2 wall / 50 tasks.
3. Reuse: calibgen_strict/out_pool0 (R53b PASS, 2549 s) is adopted as S2 (final_strict/rig -> it), and calibgen_strict
   setup_* as S1 (prep -> it): same autoconfig --strict-inputs, camera_prior and rig_calib --set intrinsics=fit,focal_grid=5.
   Code since then: sil_calib/rig_calib gained an optional parallel focal grid (grid_workers, default 1 = old path, unused).
4. adopt_rig.py fixed: the per-config calibration.json under out_<pool>/setup_* is the point-track START (5-8 px), not the
   rig result; the rig result is out_<pool>/calibration.json (params7 relative to the shared pooled prior). lowest_arm.json is
   recomputed from each config's own demos. Dry run on lift_pot: params7 identical to the rig file.
Rig share now 2549/50 = 51 s/task (+ S3/50 + S5/50).

## 2026-12-09 05:24 R58 stage results (rig products)
- S2 rig camera: calibgen_strict pool0 (R53b PASS; pools 1-4 cross-check also 5/5 PASS, see calibgen_focal/PROTOCOL.md). 2549 s.
- S3 wrist (R54): fx 715.1 (L, 0.997 x truth) / 719.5 (R, 1.003 x truth); held-out 4.07 / 1.63 px, mount 1.2 cm 0.3 deg / 2.6 cm
  6.9 deg -> R54 gate FAIL both (as registered: labelled estimate, only fx adopted, mount stays URDF). 563 s.
- S5 rig plane: z 0.7412 m from 23 free-fit bottoms over 10 tasks (p10 0.7356, p90 0.7658; simulator 0.74). 846 s.
- Rig share for G5: (2549 + 563 + 846) / 50 = 79.2 s/task.

## 2026-12-09 09:24 S6 incident: put_bottles_dustbin OOM + hang
- 07:41 the unit's 50 GB cap OOM-killed 2 of 10 fast.py recon workers (anon RSS ~5.6 GB each). fast.Pool waited forever on
  the dead workers (no error) until I killed the task at 09:25; S6 continued with the next task.
- Fix (pipeline, general): fast.Pool.get polls; a worker that exits without reporting aborts the pool with its exit code
  (test TestFastPoolDeadWorker). Tasks after put_object_cabinet run with it (no effect unless a worker dies).
- dustbin's times.json from this run is invalid (recon killed): its output is deleted and the task is rerun alone and
  rescored after S6/S7. Its memory (10 workers x ~5.6 GB) and G5 (635 s alone in c50) are the known open problem for this task.

## 2026-12-09 10:44 S7 RESULT + S2 timing re-measure registration
S7 (setup_score.py, run/results.json, score.log): G1-G6 48/50. FAIL: put_bottles_dustbin (recon OOM-killed, see incident),
stack_bowls_three G5 603.6 s (16.8 autoconfig + 79.2 rig share + 507.7 recon). open_microwave 598.2 s (margin 1.8 s).
S2 timing is invalid as "alone": calibgen_strict pool0 (02:38-03:20) overlapped the v14dev W=10 setup unit (started 02:37);
its coarse stage took 2264 s vs 1068-1152 s in pools 1-4. Registration: rerun pool0 rig_calib alone (same cfgs, same flags,
current code) into calibgen_strict/out_pool0_alone. If params7 is identical to out_pool0, its wall time replaces 2549 s in
the rig share (camera unchanged, S5/S6 stand) and G5 is rescored for all 50. If params7 differs, the camera is not reused:
report and decide (rerun S5/S6 with the new camera). The time rule is not changed.

## 2026-12-09 11:24 S2 timing re-measure RESULT
calibgen_strict/out_pool0_alone (rig_calib alone, same 21 cfgs and flags): params7 IDENTICAL to out_pool0 (max diff 0.0),
same gates (1.95 mm, fx 0.9949, held-out 1.25 px); wall 1391 s (coarse 1102 s) vs 2545 s contended. camera_prior had not been
counted: timed on fresh strict autoconfig of the pool0 tasks: 44.4 s, same pooled prior (bit-equal). (A first rerun attempt
passed only 1 cfg - script bug - out_pool0_alone_badargs, invalid.)
Rig share = (44 + 1391 + 563 + 846) / 50 = 56.9 s/task (old file: rig_seconds.contended.tsv, 79.2). Rescore after dustbin.

## 2026-12-09 11:32 PAUSED by the user (stand by for resume)
- Stopped: dustbin rerun (unit rerun, rerun_task.sh) mid-setup; partial output run/setup_put_bottles_dustbin_stopped_* (invalid);
  OOM run output run/setup_put_bottles_dustbin_invalid_1124 (invalid). Monitor logs: monitor_put_bottles_dustbin/ (partial).
- State: G1-G6 48/50 in run/results.json (scored with old share 79.2). With the corrected share 56.9 s (rig_results.json
  rewritten), recomputed G5: 49/50 <= 600 s (stack_bowls_three 581.3, open_microwave 575.9); not yet rescored by setup_score.
- RESUME: (1) systemd-run --user --collect --unit=rerun -p MemoryMax=56G -p MemorySwapMax=0 -p OOMPolicy=continue
  --setenv=UNIT=rerun bash final_strict/rerun_task.sh put_bottles_dustbin (alone); (2) speed fix if dustbin G5 > 600 s
  (use monitor logs: GPU- vs CPU-bound); (3) rescore all 50 with rig_results.json (setup_score in chunks of 10, sequential);
  (4) G7 by eye + G8 generation census for all 50; (5) unseen-episode check.
