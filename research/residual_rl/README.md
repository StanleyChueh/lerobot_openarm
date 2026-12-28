# Residual RL on the frozen battery GR00T

**Purpose.** The battery GR00T N1.7 gets the charger and a battery, then fails at the insertion and the push: about 1 of 20 end up
flat. GR00T stays as it is. A small network learns, on the real robot, to correct its right hand during the insertion, from a
person's help and from how each run ended.

**State, 2026-12-28: first round of 10 on the robot. Nothing here shows a higher success rate yet;** only `--compare` can.

## First round on the robot, 2026-12-28

![the empty slot](round1/empty_slot.png)

- **The empty slot decides.** In the 55 demonstrations slot 1, 2 or 3 is empty, never slot 4. Runs 1 to 3 (slots 3, 2, 1): 3 of 3 flat, 2 with
  help. Runs 4 to 10 (slot 4): 1 of 7, with help; in 3 of them the battery never got to the charger. Residual RL cannot teach a new slot.
- **The limit was too small.** 96 % of the person's corrections were larger than 7 mm (median 19 mm). The person does not press harder than
  GR00T (command 12 against 21 mm ahead of the hand) but moves the hand 2 to 5 cm along the charger. With 15 mm 65 % are still larger; the
  critics' warning is gone when the same 10 runs are learned again. Rounds from here on: slots 1 to 3, limit 15 mm.

- In plain words, with pictures of a real run, and whether it fits other tasks: `how_it_works.html` (open in a browser)
- How it works, what differs from the paper, the doubts, the order of the robot sessions:
  `docs/superpowers/specs/2026-12-24-residual-rl-design.md`
- How to run it: `python -m lerobot_robot_openarm_umeow.residual_run --help`
- Which GR00T: `--policy=<Hub repo or folder>`. Each model has its own correction in `outputs/residual/<model name>`; a new one is
  prepared at its first use. The correction, its limits and the keys 1, 2, 3 are made for the battery insertion with the right hand.

## What was shown without the robot

### 1. The whole round works, with stand-ins for the arms and the person

The real program, your GR00T, the policy server, the robot client, the recording and the training; only the arms, the cameras and the
person are stand-ins. The check compares with pinocchio, not with our own geometry. All passed:

- the recorded command moved the hand as the controller, half as far, to 0.1 mm, and the right arm received every recorded command;
- the training target is what the person did instead of GR00T's plan, to 0.3 mm in 590 rows, and only rows the person drove count as such;
- the comparison was stopped after 2 of 4 runs and went on later, never says which kind a run is, and shows the table at the end;
- with a zero correction the server sends GR00T's plan bit for bit; the correction costs 5 ms per plan (130 to 135 ms);
- a network with random large output moves the hand by 15.4 mm at most (limit 15 mm since 2026-12-28) and no other joint; it does not pile up over 40 plans.

### 2. The learner works in a simple simulation, and a person's help makes it fast

![simulation](toy_results/toy_rrlac.png)

A made-up insertion along one axis, with the robot's timing, limits and training code. Its cameras show the error exactly, so this says
that the learner works, not that the real cameras are good enough. Success is measured without help, on 2,000 new runs. Every rule was
written before its run (`toy_rrlac.py`); failed ones are kept:

| Question | Rule | Result |
|---|---|---|
| Does our rebuild learn at all? (start 40 %) | 20 points better after 120 runs, 3 seeds | **failed** at first: 0 to 5 %, trained 11 times too long. With the paper's 1.16 iterations per sample passed: 100 % in 5 of 5 |
| Does it learn from the robot's results? | coin-flip labels must not help | passed: 3 to 9 %, below the start. So wrong labels do harm. Two earlier controls with shuffled labels **failed** (31 points up; they keep how many succeeded) |
| Start 5 %, a person takes over in every run | 93 % after 20 runs, 20 points up after 60 | **failed**: 88 % after 20. With half the exploration noise passed, but one of 3 fell from 100 to 68 % |
| The same, but only where it goes wrong | the same, and none may fall by 10 points | passed: 98, 99, 100 % after 20 and 100 % after 60. So: hands off while it goes well |
| The brake as tight as the paper's, 3 % of the limit | the same | **failed**: 75 % after 20 |
| The brake at 10 % (now in the trainer) | the same | passed: 99, 89, 99 % after 20, 100 % after 60 |
| Without help, labels only (now in the trainer) | none | 3, 6, 18 % after 20, 87, 73, 69 % after 60 |

### 3. How much of a person's help carries over to new runs?

![carry-over](carry_over.png)

Help was added by hand to your 20 recorded runs (`made_up_help.py`): the hand needs up to 5 mm, a person gives it for 1.5 s, the real trainer
learns from some of the runs, and the others show how much of it the correction then gives by itself.

- **Where the hands' places show what is wrong, about half carries over,** and more with more runs: 32, 49 and 56 % after 5, 10 and 15.
- **Where only the pictures show it, about a tenth.** The training learns those runs by heart (92 %) and does not recognise the next one.

**This is a best case.** The made-up person reacts the moment it goes wrong. With one who reacts a second late, 12 % carried over instead
of 49 %; only 2 to 4 of the 10 runs then had any help before they ended, so there was much less to learn from. A real person is late too, but
can go on helping until it is right.

So a mistake that is the same in every run, such as a hand that stops too high, should be learned. A battery that lies differently each
time may not be. The program checks this on your real help from 20 helped runs on and prints STOP if the inputs do not show it.

Two attempts to improve this did not meet the rules written before them: noise on what the network sees or hiding GR00T's plan (best: 9.75
points better, 10 needed), and noise or fewer picture numbers (8.0 points, 10 needed). A third, no brake in the 2 s before a person takes
over, was inconclusive: no difference, but too little help in the test. The trainer is unchanged. Only real help can settle the third: look
after the first rounds whether the correction starts by itself before you would step in.

### 4. Can GR00T's features show an error of millimetres?

Not visibly. They show the hand's own place to 6 or 7 mm, and in the last second before the release they add nothing to what the joints
already tell (`IMAGE_PROBE.md`, `feature_probe.py`). This is the main doubt. It is also why the network gets the joints: where the hands are,
and how far each command is ahead of its hand.

## What it cannot fix

In about 7 of the 20 recorded runs (0, 1, 2, 12, 15, 17, 19) the battery never gets into the slot, and in about 12 it lies in the slot with one end
up. This is my reading of the videos, not confirmed. The correction works only while the hands are together (less than 10 cm apart), so those 12
are its target. The push is inside that window: in the 6 demonstrations I looked at, the battery lies flat when it ends, and in 6 of GR00T's runs
it lies the same a second later.

## Repeat it

From the repository root. `py` is an environment without ROS (with ROS sourced, pinocchio does not load):

```bash
py() { env -i HOME=$HOME PATH=$PATH HF_HUB_OFFLINE=1 LD_LIBRARY_PATH=/usr/local/cuda/lib64 .venv/bin/python -W ignore "$@"; }

# once: features of the 55 demonstrations and the critics' warm-up, about 11 minutes. The correction stays zero.
py -m lerobot_robot_openarm_umeow.residual_train --dir=outputs/residual/battery \
  --policy=ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02 --demos=ethanCSL/openarm_insertbattery_lerobot_real_v02

py plugins/tests/test_takeover.py                                          # 45 checks, 16 s
py plugins/tests/test_residual.py                                          # 59 checks, 35 s
plugins/tests/residual_chain/run_chain.sh outputs/residual/battery         # part 1: the whole round, about 6 minutes
py research/residual_rl/server_check.py                                    # part 1: the real GR00T with the correction, 90 s
py research/residual_rl/pileup_check.py                                    # part 1: does it pile up, 60 s
py research/residual_rl/toy_rrlac.py 29 --hard --offset --takeover --needed --budget=0.03   # part 2, one seed, 4 to 10 minutes
py research/residual_rl/toy_chart.py                                       # part 2: the chart
py research/residual_rl/made_up_help.py carry place 0                      # part 3, one seed, 1 minute; "carry late 0 plain 10" for the pictures
py research/residual_rl/carry_chart.py                                     # part 3: the chart
py research/residual_rl/feature_probe.py                                   # part 4, 10 s
```

The chain and the two checks load GR00T: 20 GB of free RAM, 7 GB of GPU memory, one at a time. `made_up_help.py` also needs the recorded runs in
the cache, about 8 minutes, once:

```bash
py -c "from pathlib import Path; from lerobot_robot_openarm_umeow.residual_train import cache_dataset
runs = 'ethanCSL/eval_openarm_battery_insertion_real_async_rtc_groot_v02'
cache_dataset(runs, 'ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02', Path('outputs/residual/battery/cache') / (runs.replace('/', '--') + '.npz'))"
```

## Files

| File | What it is |
|---|---|
| `plugins/lerobot_robot_openarm_umeow/.../residual_run.py` | the one command for rounds, the comparison and the report |
| `.../residual.py`, `.../residual_train.py` | the correction as the server runs it; the learner |
| `.../takeover.py` | the person takes over with the Quest; alone, it is the first robot test |
| `toy_rrlac.py`, `toy_results/`, `toy_chart.py` | the simulation: rules, results, chart |
| `made_up_help.py`, `carry_chart.py` | what the trainer makes of a person's help on the recorded runs: rules, results, chart |
| `server_check.py`, `pileup_check.py` | the real GR00T with the correction on recorded observations |
| `IMAGE_PROBE.md`, `image_probe.py`, `feature_probe.py` | can the pictures show millimetres? |
| `STATE_GAIN.md`, `state_gain.py`, `drift_model.py`, `step_model.py` | why a correction stays: GR00T follows its joints by 99 % (first design, replaced) |
| `why_not_yet.html` | the page from the afternoon, before this was built; its measurements still hold |
