# Handoff: real arm never touches, 3D model says contact (2026-11-26)

Branch `r08-general-clearance`. Packed on the GPU machine, to continue on the machine that has OpenArm control.
Nothing here authorizes robot/CAN actions. The experiments below are proposals to decide on together.

## Question
The real right arm never touches the body. Yet recorded real trajectories show contact in our OpenArm 3D model (URDF + meshes),
and RoboTwin planner trajectories that execute fine are rejected by our collision certificate. Why? Is it a URDF mismatch
(mount, joint zeros, meshes), gravity sag, or the margin policy?
This matters because the certificate (20 mm free margin) is what limits even object coverage in synthetic data.

## Look at the mismatch first (self-contained HTML, open in a browser)
| page | what it shows |
|---|---|
| `simbench/results/r10/replay10/index.html` | All 10 real Pringles demos in 3D, original vs rail-fixed URDF. Per-frame gripper depth in the body column. Body camera frame 0 + deepest frame with the model drawn over the real image. |
| `simbench/results/r10/isaac_replay/index.html` | The same 10 demos replayed in Isaac Sim (kinematic + PD) |
| `simbench/results/r09/explainer/index.html` | Pipeline explainer with rail toggle and per-frame arm-body gap (demo 8) |
| `simbench/results/r09/isaac_model_check/index.html` | Isaac Lab OpenArm model vs ours: same arm, mount, body, hand; only the fingers differ |
| `simbench/results/r10/railfix_distribution/index.html` | v05 rerun with the rail fix: certified 152 to 157 of 895; coverage unchanged |
| `simbench/results/r11/even_arena/index.html` | RoboTwin even-arena coverage per task (7 tasks) |

## Evidence so far (model = `lerobot_openarm/model/openarm_description.urdf`, v10 xacro, sha 7b3bcad4)
- **Real demos inside the body in the model:** 2/10 with the original URDF (demo 5 -4.4 mm, demo 8 -6.6 mm, finger). With the rail fix (hand.stl rail 84.1 to 76.1 mm), 1/10 (demo 8 -6.6 mm; demo 5 +2.0 mm).
- **Systematic image offset:** in all 10 demos, the model gripper is drawn about 25-50 px lower-right, toward the body, of the real gripper on the body camera. This is a lead, not proof: there is no lens-distortion model, the gripper is near the image corner, and the camera was calibrated on the arm. It is consistent with about 2 cm arm-pose error.
- **Isaac Sim replay:** the shipped body collider (one convex hull, 5.6x real volume) puts 9/10 demos inside. With convex decomposition, 1/10 (demo 8, f65-67, -13.1 mm). PD replay shows zero body force in 10/10.
- **Isaac Lab model** (+ rail fix): demo 8 -2.9 mm, demo 5 -1.8 mm. It does not remove the false contact.
- **v04 eval rollouts that hit the body** (rear-left eps 8-11) reach -22 to -29 mm in the model. 13 v04 training episodes reach -20 to -30 mm, deeper than any real demo (min -6.6). So the model error (about 2 cm) and the real hits overlap.
- **Coverage limit:** in OpenArm v05, 60/107 rejected positions fail on the arm-body 20 mm margin, which is applied to a model with about 2 cm error.
- **RoboTwin (R12 pre-check, frozen R08 certificate, read-only):** on move_can_pot, all 108 v04-passing candidates are uncertified, all of them by **same-arm self pairs**. The Q=2 max selection goes from 7 to 0 and empty cells from 9 to 12 out of 15.
  RoboTwin demos come from its own planner and run in simulation, so this points to a mismatch between our collision geometry/margin and RoboTwin's planner model, not to real contact.
  File: `cert_precheck/frozen_r08_move_can_pot_summary.json`.
- **Still running when packed:** the source-margin variant (margin = min(20 mm, closest the source demos come - 1 mm) per pair) over 7 tasks, systemd unit `r12cert`, 56/121 jobs. Its results go in a follow-up commit (`cert_precheck/source_margins*`).

## Candidate experiments (to decide, nothing run yet)
1. **Model-gap probe (ready).** Branch `probe/model-gap-v1`, `probes/model_gap_v1/README.md`: 9 right-arm episodes that follow real demo paths at half speed and hold still for 20 s.
   Measure the gripper-to-column gap and the height by hand, plus a joint CSV from `replay_log.py`, before looking at `predictions.json`.
   The fit then separates three causes: a constant offset means the mount, an offset that changes with one joint means that joint's zero, and an offset that grows with reach means sag.
2. **Joint-zero check.** Command each joint to 0 and to known poses, then overlay the URDF on the body camera.
   If the 25-50 px offset changes with a single joint, that joint's zero is off.
3. **Gravity sag.** At the same commanded pose, log commanded minus measured joints for an extended vs a tucked arm. If the error grows with reach, it is sag; extra load makes it clearer.
4. **No robot needed: RoboTwin self-pair.** Compare RoboTwin's planner collision meshes/URDF for the move_can_pot arm with the meshes our certificate loads. Then rerun `r12_cert_check.py` with RoboTwin's own collision geometry.

## Reproduce
- Python: `env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 <repo>/.venv/bin/python`. Tests: from `sfagen/`, run `PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py'` (96/96 OK at packing).
- The HTML pages are self-contained. To regenerate them you need the recon/run dirs under `artifacts/`, which are **local only, not pushed**:
  - `artifacts/simbench_runs/r11_robotwin_even` (R11 run, R12 input);
  - `artifacts/simbench_data/robotwin_r11` (7 packaged RoboTwin datasets);
  - `r10_railfix_v06`;
  - the v05 runs.
  Rebuild them with sfagen from the Hub source datasets, or copy them over.
- Tools: `simbench/tools/r10_replay10.py ORIGINAL.yaml RAILFIX.yaml WORK_DIR OUT.html` (configs in `simbench/configs/r10/`), `r10_isaac_replay.py` / `r10_isaac_report.py` (needs env_isaaclab), `r12_cert_check.py RUN_DIR OUT_DIR WORKERS [--source-margins] TASK...`.
- Robot replay commands stay on `official-lerobot-quest` and `probe/model-gap-v1`, not on this branch.
