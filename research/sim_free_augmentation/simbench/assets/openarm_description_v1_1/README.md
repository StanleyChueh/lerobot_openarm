# OpenArm description v1.1 (local build, not published)

Self-contained: `openarm_description.urdf` + `meshes/` (relative paths). Built by `build_v1_1.py <r2r2r_dir>`; hashes in `PROVENANCE.json`.

| | v1.0 (every published sfagen dataset) | v1.1 |
|---|---|---|
| Arm kinematics (all joints) | `lerobot_openarm/model/openarm_description.urdf`, sha `7b3bcad4` | identical (asserted by the build) |
| Gripper rail | hand.stl, rail ±84.1 mm | **±76.1 mm** (user measurement 2026-11-19, R10 `assets/openarm_slide_fix`) |
| Body camera | none | **`openarm_body_camera` link + fixed joint** (from r2r2r description, 2026-11-30): mount mesh only, no optical frame |
| Body top cap | body_link0(_symp).stl, top at z 0.773 m | **noshell** meshes, top at z 0.758 m (the camera mount sits there) |
| Wrist camera mounts, TCP 0.06 m, gripper_u fingers (in r2r2r) | — | **not included**: unverified against the real robot |

## Contact check on the 10 real Pringles demos (`check_contact.py` → `contact_check.json`)
Every frame of `observation.state`. URDF geometry only. Real demos never touched the body, so any contact is a model error.

| | v1.0 | rail fix | v1.1 |
|---|---|---|---|
| Demos with right gripper inside the body column (R10 depth rule) | 2/10: demo 5 −4.4 mm, demo 8 −6.6 mm | 1/10: demo 8 −6.6 mm (demo 5 +2.0 mm) | **1/10: demo 8 −6.6 mm** (demo 5 +2.0 mm) |
| Arm-body mesh contact frames | demo 5: 3, demo 8: 11 | demo 8: 9 | demo 8: 9 |
| Closest arm to the body camera mount | — | — | 81.0 mm (all demos) |
| Closest hand to hand | 26.5 mm | 26.5 mm | 26.5 mm |

The v1.0 and rail-fix numbers reproduce R10/R12 (`results/r12/HANDOFF_model_contact.md`). v1.1 equals the rail fix for every arm
and body number. The camera mount adds no contact, and demo 8 remains (the about 2 cm arm-pose error; model-gap probe, needs the robot).

## Before publishing
- Confirm the body-camera mount pose was measured on the real robot.
- Tag v1.0 first; record the model version in each dataset card.
