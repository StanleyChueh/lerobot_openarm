Continue the model-gap probe on the real OpenArm, in `~/Stanley_ws/lerobot_openarm` on branch `probe/model-gap-v1`.

Read these first:

- `probes/model_gap_v1/README.md`
- `probes/model_gap_v1/results/INTERIM_REPORT.md`
- `probes/model_gap_v1/results/PROTOCOL_FROZEN.md`
- `probes/model_gap_v1/results/PROTOCOL_AMENDMENT_1.md`

## Goal

The 3D model says the right gripper is 0-13 mm inside the body column at these poses. The real arm never touched it. Episode 0 measured about 10 mm by eye (±3 mm).

We need **gauge-accurate real gaps** at the probe holds, plus a side video of the approach. The other machine will compare them with the model at the measured joint angles. Those model numbers are already computed and sealed there.

**Logs alone are not enough. The measured gap is the ground truth.**

## Safety rules (unchanged, hard)

- Never move the robot or write to CAN without my explicit "go" for that exact command. Ask before EVERY episode.
- One episode at a time. I keep a hand on the e-stop. The table is clear.
- Stop and tell me on anything odd: unexpected motion, a frozen joint reading, CAN errors, a traceback. No automatic retries.
- Do not modify driver or plugin code. Do not commit or push unless I ask.
- Use the working command from `INTERIM_REPORT.md` ("How the runs were made"): `env -i ...`, `--robot.assume_yes=true`, cameras, `PROBE_EXTRA_HOLD_S=40`.

## Step 1: amendment 2 BEFORE any new measurement (no motion)

Write `probes/model_gap_v1/results/PROTOCOL_AMENDMENT_2.md` with the date, time and sha256. Content:

1. **Measured holds** become episodes 0, 1, 2, 3, 4, 5, plus 6, 7 and 8 if time allows. All are measured with gauges.
   - Episode 0 is re-measured with gauges. The earlier by-eye reading stays in the file, marked "by eye".
   - The rule stays `min(e over the measured holds)`.
2. **Gauge method, the same for every hold:**
   - **Gap:** go/no-go with known-size items (hex keys, drill bits or feeler-gauge stacks). Record the largest size that slides between the right gripper and the post without touching, and the smallest that does not fit. Gap = midpoint; uncertainty = half the difference.
   - **Height:** the same go/no-go method, between the lowest fingertip and the table.
   - Record which part is closest: fingertip, finger top, rail/palm, or other.
3. **Side video:** a phone or webcam on a fixed stand at the side of the post, level with the gripper, recording the whole episode. Put a ruler or a printed mm scale against the post, in the plane of the gap.
4. Nothing else in `PROTOCOL_FROZEN.md` changes. Still do not open `predictions.json` until all planned holds are measured.

## Step 2: run and measure (each run only after my "go")

For each planned episode:

1. Start the side video first.
2. Run the episode with the command from `INTERIM_REPORT.md`.
3. During the hold, I take the gauge readings and tell you. Write them into `probes/model_gap_v1/results/measurements.csv` immediately, with:
   - the run's CSV log path;
   - the go/no-go sizes;
   - the gap with its uncertainty;
   - the closest part;
   - the height with its uncertainty;
   - the video file name;
   - the time.
4. After each run, check the log the same way as before:
   - no frozen joint;
   - no tracking error above 0.1 rad after the first 5 ticks;
   - no tick gap above 84 ms.

Report the result in one line.

## Step 3: package for the other machine (no motion)

1. Update `hold_joints.csv`: the median measured angles and commanded-minus-measured over each measured hold, for every run used.
2. Write `results/SUMMARY.md` with:
   - the measurement table;
   - the run list;
   - anything odd.
3. Only after all planned holds are measured, open `predictions.json` and add the preliminary comparison table. The final numbers come from the other machine, which uses the rail-fix model at the measured angles.
4. Make `outputs/model_gap_probe/model_gap_probe_v2_<date>.tar.gz` containing:
   - all of today's per-tick CSV logs and run logs;
   - `probes/model_gap_v1/results/`, with GPS-free photos only (re-encode or strip EXIF);
   - the side videos, with audio and EXIF/GPS metadata removed;
   - one mid-hold frame per robot camera per run;
   - the `replay_log.py` diff.

   Print the file size, its sha256, and a short summary I can paste back to the other Claude session.
