# Model-gap probe v1: interim report (2026-12-01)

**Status:** episode 0 is measured. Episodes 1 and 3 are still to be measured (amendment 1).
`predictions.json` has **not** been opened, and no model numbers have been compared yet.
Hardware: OpenArm v1.0, right arm. Branch `probe/model-gap-v1`, commit `20dfa49`, plus uncommitted edits (listed below).

## Pre-registration

| file | written | sha256 |
|---|---|---|
| `PROTOCOL_FROZEN.md` (the analysis rule) | 2026-12-01 10:59:56 CST | `51ef0a3e698350cf420234b8fca16f4cb7f593cf08fa54c77280adb014b18c75` |
| `PROTOCOL_AMENDMENT_1.md` (measure ep 0, 1, 3; min over the measured holds) | before any measurement | `74807ae97a6b530df5eb4d0cc27d6a27e369f6ac94b5d76fcdc07229de8d7a35` |

## Measurements (real robot)

| ep | pose | gap to post | closest part | fingertip height | how measured |
|---|---|---|---|---|---|
| 0 | demo 8, frame 64 | **~10 mm** at the fingertip (lowest part); ~20 mm at the finger top | right gripper, left finger | **2–3 mm** (2.5 mm recorded) | by eye, no gauge; no contact |
| 1 | demo 8, frame 70 | pending | | | |
| 3 | demo 7, frame 202 | pending | | | |

Reading precision is about ±3 mm (eye estimate).
The finger is not parallel to the post: the gap is 10 mm at the fingertip and 20 mm at the finger top.
Any model must reproduce that tilt as well as the closest distance.

## Is it useful?

Yes.
- **Height 2–3 mm.** The fingertip nearly touches the table. This is the most precise number so far, and it directly tests vertical offset and sag in the model.
- **Gap ~10 mm with no contact.** The earlier analysis (from the other session, not `predictions.json`) said the model puts this gripper up to 6.6 mm *inside* the post in demo 8. If that applies at this frame, the model is cautious by roughly 15 mm, much more than the ±3 mm reading error. The exact model number at this frame is in `predictions.json` and will be opened only after episodes 1 and 3 are measured.
- **Tilt (10 mm at the tip vs 20 mm at the top).** This points to an orientation error (wrist or joint zero) rather than a pure shift. Episodes 6–8 would separate the two.

## Joint logs (measured angles at the hold)

Episode 0 hold, run `ep0_20261201_113436` (median over the 62 s hold, rad):

| | RJ1 | RJ2 | RJ3 | RJ4 | RJ5 | RJ6 | RJ7 | RJ8 (gripper) |
|---|---|---|---|---|---|---|---|---|
| commanded | -0.4068 | +0.4629 | -0.5198 | +1.5303 | -0.1280 | +0.6815 | +0.0990 | -1.2644 |
| measured | -0.4126 | +0.4515 | -0.5243 | +1.5482 | -0.1169 | +0.6788 | +0.1143 | -1.2312 |
| cmd − meas | +0.0057 | +0.0114 | +0.0046 | -0.0179 | -0.0111 | +0.0027 | -0.0153 | -0.0332 |

**Repeatability.** Ten runs of the episode 0 pose (Nov 19, Nov 26 and today) settle within 0.0027 rad on RJ1–3 (about 1 mm at the gripper) and 0.0065 rad on RJ7. A reading from any of today's runs applies to all of them.

**Commanded − measured at the hold, for all 9 episodes** (morning runs 11:02–11:10, 22 s holds; full table in `hold_joints.csv`):

| ep | RJ1 | RJ2 | RJ3 | RJ4 | RJ5 | RJ6 | RJ7 | RJ8 |
|---|---|---|---|---|---|---|---|---|
| 0 | +0.0080 | +0.0114 | +0.0046 | -0.0179 | -0.0111 | +0.0023 | -0.0153 | -0.0259 |
| 1 | +0.0019 | +0.0153 | -0.0027 | -0.0214 | -0.0111 | +0.0050 | -0.0107 | -0.0263 |
| 2 | +0.0004 | +0.0237 | +0.0130 | +0.0072 | -0.0023 | -0.0038 | -0.0061 | -0.0721 |
| 3 | +0.0023 | +0.0149 | +0.0141 | +0.0065 | -0.0065 | -0.0034 | -0.0095 | -0.0706 |
| 4 | +0.0099 | +0.0137 | +0.0019 | -0.0172 | -0.0076 | +0.0050 | -0.0027 | -0.0076 |
| 5 | -0.0042 | +0.0126 | +0.0130 | +0.0065 | -0.0065 | -0.0015 | -0.0080 | -0.0679 |
| 6 | +0.0121 | +0.0114 | +0.0046 | -0.0179 | -0.0111 | +0.0023 | -0.0118 | -0.0328 |
| 7 | +0.0080 | +0.0262 | +0.0046 | -0.0179 | -0.0111 | +0.0023 | -0.0122 | -0.0332 |
| 8 | +0.0057 | +0.0114 | +0.0186 | -0.0179 | -0.0111 | +0.0027 | -0.0153 | -0.0332 |

RJ2 always holds below its command, by 0.011–0.026 rad (0.6–1.5°). That is consistent with gravity sag: over roughly 0.4 m of lever it is about 4–10 mm at the fingertip, the same size as the effect being measured. The model must be evaluated at the *measured* angles (as the frozen rule says), not the commanded ones.

## Odd things seen

1. **The README command does not import on this machine.** ROS Humble's `PYTHONPATH`/`LD_LIBRARY_PATH` pull a Python 3.10 pinocchio into the 3.12 venv. Run it under `env -i HOME=$HOME PATH=/usr/bin:/bin`.
2. **The driver asks for a typed YES before the start ramp.** Non-interactive runs need `--robot.assume_yes=true`. This skips only that prompt; the ramp speed, max-delta refusal, step limit and safety guard stay on.
3. **The first 1–3 observations after the start ramp are stale.** For example, LJ1 read +0.196 rad against a −0.005 command, and the ramp reported a "LJ7 residual 1.03 rad" that was not real. Harmless here, but anything reading the first tick gets a wrong pose.
4. **Intermittent CAN feedback** from LJ1 or RJ1 (the first motor of an arm) at about half of the connects. No joint reading ever froze.
5. **The gripper does not fully reopen.** In episodes 2, 3 and 5 it stops about 0.07 rad short of the open command, which changes the finger position.
6. **The README hold windows** for episodes 1, 3, 4 and 5 end 0.3–0.5 s after the return motion starts.
7. **The fixed cameras cannot see the gap.** The body cam looks down from the top of the post; the right wrist cam sees only the table and fingertips.
8. **The photos show the closest part but no distance,** because the gap runs along the line of sight and there is no scale in that plane.
9. **The phone photos carry GPS EXIF.** Only the re-encoded, GPS-free copies are kept in `results/photos/`.

## How the runs were made

```bash
cd ~/Stanley_ws/lerobot_openarm
env -i HOME=$HOME PATH=/usr/bin:/bin PROBE_EXTRA_HOLD_S=40 .venv/bin/python probes/model_gap_v1/replay_log.py \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 --robot.assume_yes=true \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --dataset.repo_id=local/openarm_model_gap_probe_v1 --dataset.root=probes/model_gap_v1/dataset --dataset.episode=0
```

Uncommitted changes in `probes/model_gap_v1/replay_log.py`:
- It saves camera frames.
- `PROBE_EXTRA_HOLD_S` repeats the hold command for that many extra seconds (40 s here, giving a 62 s hold). Pacing is per tick, so the rest of the path runs at its normal speed. A dry test on episodes 0, 1 and 3 found no new jumps between commands.

Without the variable it behaves as before. The driver and plugin code are unchanged.

## Runs today

| run (`outputs/model_gap_probe/`) | episode | hold | cameras | measured |
|---|---|---|---|---|
| `ep0_20261201_110201.csv` … `ep8_20261201_111041.csv` | 0–8 | 22 s | no | no (joint logs only) |
| `ep0_20261201_111806.csv` | 0 | 22 s | yes | no |
| `ep0_20261201_111934.csv` | 0 | 22 s | yes | gap ~1 cm, closest part |
| `ep0_20261201_112314.csv` | 0 | 62 s | yes | photos |
| `ep0_20261201_113302.csv`, `ep0_20261201_113436.csv` | 0 | 62 s | yes | gap at tip/top, height |

All runs passed the checks: no frozen joint, no tracking error above 0.1 rad on an arm joint after the first 5 ticks, no traceback, and no tick gap above 84 ms.

## Files

Package: `outputs/model_gap_probe/model_gap_probe_v1_20261201.tar.gz`. It contains:
- today's CSV logs and run logs;
- `probes/model_gap_v1/results/`: this report, `measurements.csv`, `hold_joints.csv`, both protocol files and the GPS-free photos;
- the `replay_log.py` diff;
- one mid-hold frame per camera per camera run.

The full camera frames (1.9 GB) stay in `outputs/model_gap_probe/ep0_*/`.

## Next

1. Measure episode 1 (demo 8, frame 70) and episode 3 (demo 7, frame 202) with the 62 s hold.
2. Then open `predictions.json`, recompute the model at the measured angles, and apply the frozen rule.
