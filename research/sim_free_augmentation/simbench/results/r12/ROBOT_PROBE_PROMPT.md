You are on the machine connected to the real OpenArm (v1.0 hardware): repo `~/Stanley_ws/lerobot_openarm`, branch `probe/model-gap-v1`.

**Task:** run the prepared "model-gap probe" with me and record the results. Read `probes/model_gap_v1/README.md` first; it is the protocol.

## Why

- Our 3D model (URDF) puts the right gripper up to 6.6 mm inside the body column in real demo 8. Isaac Sim puts it 13 mm inside.
- The real arm never touched the body.
- The synthetic-data collision check keeps a 20 mm margin to the body in the model, and that margin removes many object positions near the body.
- We want to measure the real gap at a few poses. That tells us how far the model is off, and why: arm mount offset, one joint's zero offset, or sag under gravity.

## Safety rules (hard)

- Never run anything that moves the robot or writes to CAN without my explicit "go" for that exact command. Ask before EVERY episode.
- Read-only checks (`ip link`, `candump -n`, file reads) are fine after telling me.
- One episode at a time. I keep a hand on the e-stop. The table is cleared (no can, no lid).
- If anything looks wrong, stop and tell me; do not retry automatically. That includes:
  - unexpected motion;
  - a joint reading frozen in the log (possible CAN wedge);
  - error output.
- Do not commit or push unless I ask. Do not modify the driver or plugin code.

## Step 0: preflight (no motion)

1. Run `git status` and `git diff`. There are local edits in:
   - `probes/model_gap_v1/replay_log.py`;
   - `plugins/lerobot_robot_openarm_umeow/lerobot_robot_openarm_umeow/auto_resume.py`;
   - `plugins/lerobot_robot_openarm_umeow/lerobot_robot_openarm_umeow/rerun_status.py`.

   Show me a diff summary. Say whether the edits change how the robot moves (speed, ramp, step limit, safety guard). If they do, stop and ask me.
2. Check that the probe dataset loads: 9 episodes in `probes/model_gap_v1/dataset`. Print each episode's length and hold window, and confirm the left arm stays at rest.
3. Check that `can0` and `can1` are up (read-only).

## Step 1: freeze the analysis rule BEFORE any measurement

Write `probes/model_gap_v1/results/PROTOCOL_FROZEN.md` with the current date and time, and print its sha256. Content:

- **Error per hold:** `e = real_gap - model_gap` at each hold, in mm. Positive means the model is cautious: it puts the arm closer to the body than reality. The model gap is recomputed at the MEASURED joint angles from the CSV log.
- **Margin rule:** the real-world clearance target stays 20 mm.
  - If `e > 0` at every hold: new body margin in the model = `20 mm - min(e over all 9 holds)`, never below 10 mm.
  - If any hold has `e < 0`: the margin becomes `20 mm + |min e|`.
- **Cause fit:**
  - the same offset at every pose points to the mount;
  - an offset that changes when one joint turns points to that joint's zero (episodes 6-8 turn joints 1, 2 and 3 by +5 deg);
  - an offset that grows with reach points to sag.
- **No change to this rule after seeing data.**

## Step 2: run the 9 episodes

Use the README "Run" command with `--dataset.episode=0..8`, one episode at a time, each only after my "go".

During each 20 s hold I measure:

- **gap (mm):** shortest gap from any part of the right gripper (rail/palm or fingers) to the body column (58 x 58 mm post); 0 if touching. Plus which part is closest.
- **height (mm):** from the lowest point of the right gripper down to the table top.
- **photos** from the side and from above. I will save them; ask me for their paths.

I will tell you the numbers. Write them into `probes/model_gap_v1/results/measurements.csv` immediately, with:

- the episode index;
- the CSV log path from `outputs/model_gap_probe/`;
- the time.

Do NOT open `predictions.json` or tell me any model numbers until all 9 holds are measured.

## Step 3: after all 9 are measured (no motion needed)

1. From each CSV log, compute:
   - the measured joint angles during the hold (median over the hold);
   - the commanded-minus-measured joint difference per joint (this shows sag or tracking error).
2. Only now open `predictions.json`. It was made with the original long-rail model. Make a table with these columns:

   | episode | pose | real gap | model gap | e | real height | model height | closest part, real vs model |
   |---|---|---|---|---|---|---|---|

3. The final model numbers will be recomputed on the other machine with the rail-fix model (gripper rail 76.1 mm), so treat `predictions.json` as preliminary.
4. Write `probes/model_gap_v1/results/SUMMARY.md` with:
   - the table;
   - the CSV paths and photo paths;
   - anything odd;
   - the frozen-rule sha256.
5. Print two things:
   - a short summary I can paste back to the other Claude session;
   - the exact list of files to copy over: CSV logs, `measurements.csv`, `SUMMARY.md`, `PROTOCOL_FROZEN.md` and the photos.
