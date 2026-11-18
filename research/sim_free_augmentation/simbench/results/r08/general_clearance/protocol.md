# R08 general collision-safe generation — protocol (frozen 2026-11-19, before any generation)

Goal (user): sfagen yields self-collision-free synthetic episodes for any task and embodiment from URDF + config only.
OpenArm Pringles (motivating rear-left body hit of the v04-trained policy) is one test case. Design agreed with the user
in an interview on 2026-11-19 (plan: `~/.claude/plans/pasted-content-id-4a71-audit-stanley-glittery-lecun.md`).

## Rules (`checks.swept_clearance`, identical for every robot; flags default off)
- Gate = the robot's own URDF collision meshes. A `collision_attachments` add-on is gated only if it never touches robot
  geometry (<= 0 mm) in any recorded source state (`validate_attachments`; the run refuses otherwise). Attachments placed by
  one shared transform are one assembly: the OpenArm wrist mount (14 parts) touched robot geometry in the Pringles and
  wipe preflights (cable through link 5, housing vs other gripper / other housing, ring vs body) and is `gate: false` for
  OpenArm. Physical mount and cable clearance are therefore not certified.
- Margins `free_m` 0.020 m (body, other arm, nonadjacent links), `two_edge_m` 0.002 m (local mechanical neighbours).
  Never loosened after results.
- `sources_collision_free`: source demos are assumed correct. Robot-robot pairs are exempt on rows bit-identical (float32)
  to the source row at an integer source time, and on intervals between two consecutive copied source rows, per stream
  (state, command). Retimed/interpolated rows are edited. Every edited row and every interval with an edited end must hold
  a swept-clearance certificate (linear joint interpolation, bisection to depth 8, reject on exhaustion).
- `skip_gripper_internal`: skip pairs with no relative joint or moved only by one gripper's finger joints.
- `holder_hand`: the carried object is always checked; within +/-15 source frames of each hold it may touch the holder's
  hand assembly (geometry rigid to its TCP + fingers). Object vs body, other arm and upstream links: 0.020 m.
- `plan.clearance_repair`: edited frames are pushed out of margin (null-space on contact frames) or the candidate is
  rejected; never clipped. All other existing gates unchanged.

## Pass/fail and reported numbers
- PASS = 0 accepted (selected) synthetic episodes without a certificate, re-verified on the exported dataset arrays.
- Reported, not gated: candidates/yield per family and per source, rejection reasons, repair activity, usable-target map
  (a target is unusable only if every source fails), rear-left density within 4 cm of the 3 frozen eval starts vs v04
  [8, 8, 13], body clearance of the selected set vs v04 (35/100 modeled contact, rear-left 11/13).
- Selection: unchanged R04 Amendment 1 N=100 balanced selector; shortfall reported, never padded.

## Runs
1. OpenArm Pringles -> local `ethanCSL/openarm_pringles_lerobot_real_and_sim_10_3cam_v05` (100 synthetic + 10 real),
   work dir `artifacts/simbench_runs/r08_general_v05/`, R04 proposals, existing R04 reconstruction cache. No Hub push
   until the user has checked it.
2. Transfer cases (same rules, config only): OpenArm wipe-board, RoboTwin Aloha handover_block / place_empty_cup /
   stack_blocks_two. LIBERO Franka is blocked: no local LIBERO demos with joint states (LeRobot LIBERO stores EEF state).
Model-space clearance is not physical clearance; near-body trajectories are not hardware-validated.

## Amendment 1 (2026-11-19, after attempt 1 demo 0; before any selection or rendering)
Attempt 1 (`artifacts/simbench_runs/r08_general_v05/`, code 2cd1782) was stopped after demo 0 (0/55 passing) and the
start of demo 1; its outputs are kept. 19/55 demo-0 rejections were the grasping hand approaching the can (e.g. right
finger 18.6 mm at frame 80, grasp hold from frame 100): the +/-15-frame window around the hold did not cover the approach,
so the rule rejected every normal grasp approach. Change (`approach_window: true`, task-agnostic): for each hold, the
intended-contact window extends back (and forward) over the contiguous source frames in which that holder hand assembly is
within the free margin of that object in the source demo (assumed correct), then +/-15 frames as before. Robot body,
self and inter-arm margins and every other rule are unchanged. CPU re-check of the 19 demo-0 cases: 8 pass, 11 still
fail (edited handover 19.7-20.2 mm to the other arm's link 7; edited approach closer than the source).
Attempt 2 runs in `artifacts/simbench_runs/r08_general_v05b/`.

## Amendment 2 (2026-11-19, after attempt 2 demo 0 = 8/55; before any rendering or selection)
Projected yield (~8 per source demo) falls short of the requested N=100. More proposals, no rule change: a second episode
group `extra` (`configs/r08/general/openarm_pringles_extra.yaml`) with 72 targets on the R04 lattice offset by 1.5 cm in
x and y (inside the same bounds), object_workspace only. Same code, rules, margins, sources and selector; the N=100
balanced selector pools both groups (it already supports several groups). Per-group exports are merged with
`simbench/tools/package_task.py` (the RoboTwin recipe: synthetic merge, then real + synthetic with `is_synthetic`).
The attempt-2 driver was detached after starting `generate` so selection waits for both groups.
