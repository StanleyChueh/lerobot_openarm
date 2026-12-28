# Residual RL on the frozen battery GR00T

Status, 2026-12-24: **built and rehearsed without the robot. No robot run yet, so no gain in success is shown.** Every robot
session needs the user's approval first.

- Results, failed rules and how to repeat every number: `research/residual_rl/README.md`.
- How to run it: `python -m lerobot_robot_openarm_umeow.residual_run --help`.
- 2026-12-28: `--policy=<GR00T>` chooses the model; each has its own folder, since a correction fits only the GR00T it was trained with.

## Goal and decisions

GR00T N1.7 (`ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02`) picks up the charger and a battery, then fails at the
insertion and the push: about 1 of 20 batteries end up flat in the slot (the user's number). It stays frozen. A small network
learns, on the real robot, to correct its right hand during the insertion.

Decided by the user: residual RL on this model with this data, following published work; a person's Quest corrections first, then
RL; the complete pipeline, aimed at the insertion and the push.

Decided by Claude, open to change:

- **The method** is RRL-AC (arXiv 2612.01035), rebuilt from the paper because no code is public. It was tested on GR00T N1.6 in
  simulation and on two real OpenArms with another VLA (kettle assembly, 10 of 30 to 24 of 30 after 200 robot episodes).
- **The person takes over the right hand** instead of adding a nudge to GR00T's motion, which is what the user had approved. The
  person steers the hand as in the teleoperation and does not work against GR00T's own movement. The published methods that learn
  from a person's corrections do the same (2609.30023, 2612.05206).
- **Training in rounds** of about 10 runs, because one 16 GB GPU holds either GR00T or the trainer.

## How it works

```
cameras, joints --> frozen GR00T --> 16 steps for all joints --(+)--> person? --> the robot's own limits --> arms
                        |                                       ^        ^
                        +-- what it sees --> small network -----+        +-- right grip held: the Quest moves the right hand
                                             a move of the right hand
```

- **Input:** 64 numbers from GR00T's averaged image and language tokens; 23 from the joints (where the right hand is, seen from the
  left hand, and how far each command is ahead of its hand, which is this robot's only sign of force); GR00T's own plan.
- **Output:** for steps 3 to 12 of each plan a small move of the right hand along the left hand's axes, because the left hand holds
  the charger. At most 15 mm and 6 degrees per plan (7 mm until 2026-12-28), never aiming more than 30 mm ahead of the hand, eased in over 6 steps, turned into the right arm's 7 joints. Steps 0 to 2 are
  already past when a plan arrives.
- **Only during the insertion:** the right gripper has closed and the hands are less than 10 cm apart. Never outside the space the
  demonstrations used (+10 mm). The left arm and both grippers are never touched.
- GR00T plans relative to the measured joints, so a correction that was carried out stays, and the next plan starts from there. A
  steady correction can therefore move a free hand at up to about 70 mm/s until the edge of that space. A blocked hand is not
  pushed harder and harder.

## One round

1. `residual_run --episodes=10` starts the policy server and the robot client. GR00T drives, with the newest correction and a
   little random variation (0.35 mm, 0.14 degrees).
2. The person watches the insertion. **Hands off while it goes well.** When the battery sits wrong or the push is too weak: hold
   the right grip and do it (the hand follows at half scale, at most 80 mm/s, at most 30 mm ahead of where it really is). Let go
   when it is right. This has to begin while the hands are together: in the 20 recorded runs GR00T pulled away about 5 s after its
   gripper opened (median; 1.7 to 12.5 s), and half a second later the hands are 15 cm apart, where the grip does nothing.
3. 1, 2 or 3 (Quest A, B, X) says how the run ended: flat in the slot, in the slot but not flat, never in the slot. That also ends
   the run.
4. The server stops and the correction learns from all rounds so far, about 1 minute per run.

`residual_run --compare=60` is the fair test: GR00T alone and with the correction, 30 runs each, in hidden random order, no help.

## What it learns from

- **The result.** Reward 1 at the end of an insertion that ended flat, 0 otherwise. Six critics estimate the chance of success; the
  correction moves towards what they rate higher and holds back where they disagree.
- **The person's hand.** Where the person drove, the correction is pulled towards what the person did instead of GR00T's plan, cut
  to its own limits. What came before the first help counts as failed. That is why helping a run that goes well does harm. If the
  help began only after the hands had parted, the whole insertion counts as failed, whatever the label says.
- **A brake** keeps corrections small where nobody helped: 10 % of the limit on average, 1.5 mm. Rows a person drove do not count.
- **The demonstrations:** 15,000 iterations before the first round, then 30 % of every batch.

## Differences from the paper

| | Paper | Here | Why |
|---|---|---|---|
| Person | none | takes over, is copied | from 1 of 20 there is almost no success to learn from; the paper started at 33 % on the robot |
| Training | while the robot runs, on H100s | between rounds, on the robot's GPU | one 16 GB GPU |
| Correction | joints, up to 0.3 of half their range, 25 cm at this hand | a move of the hand, 15 mm / 6 degrees per plan | safety; the insertion needs millimetres |
| Exploration noise | 2.4 mm at the hand | 0.35 mm, 0.14 degrees | corrections stay and add up here; twice as much failed its rule in the simulation |
| Brake | 3 % of the limit on average | 10 % | 3 % was too slow and failed its rule in the simulation |
| Corrected steps | after 4 committed steps, 10 steps | after 3, 10 steps, of which 3 to 8 are used | measured on the user's runs |
| GR00T's features | all tokens and the state token | averaged, reduced to 64 numbers, plus 23 from the joints | only 55 demonstrations; more numbers read the hand's place no better |
| Iterations | 154,816 for 133,502 robot samples | the same 1.16 per sample | counted per episode it was 11 times too much and ruined the correction in the simulation |

## Limits and doubts

- **It cannot help before the insertion.** In about 7 of the 20 recorded runs the battery never gets into the slot (Claude's reading
  of the videos, not confirmed). About 12 end with the battery in the slot and one end up: those are the target.
- **Main doubt: can it see millimetres?** GR00T's averaged features show the hand's own place only to 6 or 7 mm and add nothing to
  the joints in the last second of the demonstrations (`IMAGE_PROBE.md`). What depends on where the hands are is learned well; what
  only the pictures show may not be.
- **New runs.** With made-up help on the recorded runs, the correction gives about half of what is needed in runs it has not seen,
  where the hands' places show the need: 32, 49 and 56 % after 5, 10 and 15 runs. Where only the pictures show it, 10 % after 10 runs:
  it learns those by heart. That is a best case, with a person who reacts at once; one who reacted a second late left so little help
  in the runs that 12 % carried over instead of 49 %. So expect several rounds, and more from mistakes that repeat than from ones
  that differ in every run. After the first rounds, look whether the correction starts by itself before a person would step in.
- **Wrong labels do harm:** coin-flip labels ended at 3 to 9 % in the simulation instead of 100 %. Press 1 only when it stayed in.
- **A later round can be worse.** Every round's correction is kept, and the trainer warns when the critics disagree much more about
  the correction than about what the robot did. No warning does not mean that the correction is good.
- **Late plans.** The more steps of a plan arrive too late, the fewer corrected ones are used: 3 late steps are planned for. Close other
  programs that use the CPU (an old Rerun viewer took 8 cores on 2026-12-24, and 5 to 6 steps came late in the rehearsal).
- GR00T with relative actions only. pi0.5 and SmolVLA need their own feature hook (`Features`) and absolute targets.

## Stop rules

- From 20 helped runs on, the trainer checks whether the person's corrections in runs it has not learned from can be told from the
  inputs at least 20 % better than by always giving the average one. If not, it prints STOP: more rounds are unlikely to help, the
  inputs have to change.
- The comparison decides, not the training rounds. Its size is fixed when it starts, and its result is shown at the end.

## Robot sessions, in this order, each with its own approval

1. **Takeover alone**, no GR00T, no battery, arms apart (`python -m lerobot_robot_openarm_umeow.takeover`, 5 minutes): does the
   right hand go where the controller goes, slowly, and stop when the grip is released?
2. Two or three runs with a battery (`--episodes=3`): the rhythm of helping and labelling.
3. Rounds of 10 until about 20 runs were helped, then the stop rule above.
4. `--compare=60`.
