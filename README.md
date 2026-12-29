# Residual RL on the frozen battery GR00T

A small network learns, on the real robot, to correct GR00T's right hand while it inserts the battery and pushes it flat. GR00T
itself never changes. The network learns from your help and from how each run ended.

This branch holds only residual RL. To teleoperate, record demonstrations, train GR00T or evaluate other models, use
[`official-lerobot-quest`](https://github.com/StanleyChueh/lerobot_openarm/tree/official-lerobot-quest).

**State, 2026-12-29:** the first 10 training runs on the robot are done. **It is not shown yet that the success rate goes up;** only the
comparison (step 5) can show that.

| | |
|---|---|
| Task | "Pick up the charging station with the left arm, and insert battery in it with the right arm" |
| GR00T N1.7 | `ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02` |
| Its demonstrations | `ethanCSL/openarm_insertbattery_lerobot_real_v02` (55) |
| Explained with pictures | `research/residual_rl/how_it_works.html` (open it in a browser) |

## 1. Set up

Once:

```bash
cd ~/Stanley_ws/lerobot_openarm
git checkout research/residual-rl
uv sync
```

After every boot, start the CAN links:

```bash
cd ~/Stanley_ws/openarm_can/setup && sudo ./my_arm
```

In every new terminal:

```bash
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
```

You also need the Quest app sending to this PC (UDP port 5006), one GPU with 7 GB free, and 20 GB of free RAM.

## 2. Practise taking over (optional)

No GR00T and no battery. Type `YES` when it asks; the arms go to the start pose and stand still. Hold the **right grip** and the right hand follows yours; let go and
it stays there. Ctrl-C ends it. Nothing is recorded or learned.

```bash
python -m lerobot_robot_openarm_umeow.takeover --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1
```

## 3. Train: one round of 10 runs

```bash
python -m lerobot_robot_openarm_umeow.residual_run \
  --policy=ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02 --episodes=10 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}"
```

Type `YES` when it asks, and the arms go to the start pose. It then drives the 10 runs with GR00T and learns from them (about 1 minute per run). **The same command again is the next round,** with the
newest correction. The first use of a GR00T prepares it first (about 11 minutes, the arms do not move).

**Rounds recorded before 28 December 2026 used a 7 mm limit. Add `--fresh` once** to start over with today's 15 mm.

### Set up each run

- **Empty slot:** always slot 2 (second from the left) for now. Never slot 4: the demonstrations never had it empty.
- **Charger and battery:** move them a few cm and turn them slightly each run, inside the area of the demonstrations.
- **Emergency stop** within reach.

### During a run

| Quest | What it does |
|---|---|
| Hold **right grip** | You move the right hand; it moves half as far as yours. GR00T keeps the left arm and both grippers |
| Release it | GR00T goes on |
| **A** | Ends the run: the battery is **flat** in the slot |
| **B** | Ends the run: it is **not flat**, or not in the slot |

- **Hands off while it goes well.** Help only when the battery sits wrong or the push is too weak, and let go when it is right.
- The grip works once the right gripper has closed and while the hands are within 15 cm of each other.
- Wrong button? Press the right one before the next run starts, or within its first 3 seconds.
- On the keyboard, `1` is A and `2` is B. `3` (Quest X) means "never in the slot"; it counts the same as B for learning.
- Enter also ends a run, Left arrow repeats it, Right arrow skips the waiting time, Esc stops.

## 4. After a round

```bash
python -m lerobot_robot_openarm_umeow.residual_run --policy=ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02 --report
```

This shows how the runs ended. It does not move the robot. Read the last lines of the training too:

- **`WARNING: the critics disagree`:** the new correction may be worse. Go back one round: copy the earlier `actor_<runs>_episodes.pt` over
  `actor.pt`.
- **`STOP`** (possible from 20 helped runs on): the network cannot see which correction is needed. More rounds will probably not help.

**Start over,** for example after wrong labels: add `--fresh` to the command of step 3, once. The old rounds move to `old_<date>_<time>`;
nothing is deleted.

Everything is in `outputs/residual/<model name>/`: `rounds/` (recordings and labels), `actor.pt` (the newest correction), `training.log`,
`server.log`. Nothing is uploaded.

## 5. Compare with GR00T alone

The only fair test: 60 runs without your help, 30 with GR00T alone and 30 with the correction, in a hidden random order. Label them as
before. The result appears when all 60 are done; if you stop early, the same command goes on.

```bash
python -m lerobot_robot_openarm_umeow.residual_run \
  --policy=ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02 --compare=60 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}"
```

Use the same slot and the same kind of positions as in training. The result holds only for those.

## Another GR00T or task

Give another model with `--policy=<Hub repo or folder>`; each has its own folder and correction. It must be a GR00T with relative actions.
The program corrects only the right hand, once its gripper has closed and the hands are within 10 cm of each other, so other tasks need code
changes unless they have such a moment. `how_it_works.html` lists which of our tasks do.

## Limits of the correction

At most 15 mm and 6° per plan, eased in, and never aiming more than 30 mm ahead of the measured hand (or further than GR00T itself does). It
never moves the left arm or the grippers.

## Results so far

![Which slot was empty, and how the first 10 runs ended](research/residual_rl/round1/empty_slot.png)

| First round, 28 December 2026 | Flat |
|---|---|
| Slot 1, 2 or 3 empty (in the demonstrations) | 3 of 3, two of them with help |
| Slot 4 empty (never in the demonstrations) | 1 of 7, with help |

- These were training runs, so they do not measure the correction.
- 96 % of the help was larger than the 7 mm limit of that day. That is why it is 15 mm now; 65 % is still larger.
- The main doubt: in offline tests, GR00T's features did not visibly show errors of a few millimetres.

All experiments, including the failed ones, and how to repeat every number:
[`research/residual_rl/README.md`](research/residual_rl/README.md). Design, and what differs from the paper it follows
([RRL-AC](https://arxiv.org/abs/2612.01035)): [design document](docs/superpowers/specs/2026-12-24-residual-rl-design.md).

## Check the code without the robot

Close other GPU programs first. These start in a clean environment, because pinocchio does not load with ROS:

```bash
py() { env -i HOME=$HOME PATH=$PATH HF_HUB_OFFLINE=1 LD_LIBRARY_PATH=/usr/local/cuda/lib64 .venv/bin/python -W ignore "$@"; }
py plugins/tests/test_residual.py      # the correction, its limits and the learner, 35 s
py plugins/tests/test_takeover.py      # taking over, 16 s
plugins/tests/residual_chain/run_chain.sh outputs/residual/openarm_insertbattery_lerobot_real_gr00t_v02   # a whole round with stand-in arms, 6 minutes
```

## Code

In `plugins/lerobot_robot_openarm_umeow/lerobot_robot_openarm_umeow/`:

| File | What it does |
|---|---|
| `residual_run.py` | the command above: rounds, comparison, report |
| `takeover.py` | your help with the Quest |
| `residual.py` | adds the correction to GR00T's plan, with its limits |
| `residual_train.py` | learns the correction |
