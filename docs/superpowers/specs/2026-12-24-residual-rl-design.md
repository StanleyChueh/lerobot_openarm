# Residual RL on a frozen VLA, trained on the real OpenArm

Status: approved by the user on 2026-12-24. Branch `research/residual-rl`. Date 2026-12-24.

"User" marks what the user decided. "My call" marks what Claude filled in; the user can change any of it.

## Why

`ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02` (GR00T N1.7, 55 demos) brings the battery to the charger but
often leaves it tilted, raised or in no slot. More demos would help. The user wants to know whether residual RL, trained
on the real robot, can raise the success rate of the model that already exists, in a way that also works for pi0.5 and
SmolVLA.

## Goals

1. Higher success on battery insertion than the frozen GR00T model alone, shown on the same test layouts. (User)
2. One implementation that sits after the VLA's output, so GR00T, pi0.5 and SmolVLA use the same code. (User)
3. Training on the real robot only, no simulator. (User)
4. A result that separates what the corrections add from what RL adds. (My call)

## Non-goals

- Changing or retraining the VLA.
- Fixing a dropped battery, a wrong slot or a missing gripper release. A small residual cannot reach these.
- A learned success detector, a force sensor, other tasks, distilling the result back into the VLA.

## What would make this a failure even if it runs

- The residual looks good only because the baseline used different execution settings.
- It pushes harder and harder, or into the neighbouring battery.
- We report a gain without knowing whether RL did anything beyond copying the corrections.

## What we measured first

From the 20-episode eval set of 2026-11-03 and the 55 demos. Video readings are Claude's, not confirmed by the user.

| Finding | Number | Consequence |
|---|---|---|
| Battery fully seated | about 3-5 of 20 | Near the ~20 % level below which one paper saw little gain from residual RL |
| Out of reach: dropped (12, 17), wrong slot (15, 19), probably no release (2) | 5 of 20 | Best possible is about 75 % on a set like this |
| Hands closer than 100 mm | in 53 of 53 usable demos, from 2.5 s before release (median) to 4.8 s after | Automatic on/off switch for the residual |
| Commanded hand jump at a new chunk, during insertion | median 4.1 mm, 90th percentile 10.4 mm; other ticks 1.5 and 3.3 mm | Smooth chunk switches first |
| Measured hand jerkiness against the demos | about 20-30 % higher | The arm filters most of the jump; smoothing alone may not fix the task |
| Right-hand vertical stiffness | about 1.8 N per mm | Sets the safe size of the residual |
| Hand tilt at release, against the demos' average | demos 8 degrees (median), 17 (95th percentile); failed episodes 4, 5, 6, 8, 9 are at 1-10, 3 and 14 at 15-17; seated ones at 7-13 | The hand angle does not separate failed from seated episodes. The cause is more likely position, or how the battery sits in the fingers, which only the wrist cameras can see |
| Push force from joint errors, in this phase | demos 19 N down (99th percentile), 31 N at most | Upper limit for the force the residual may cause |
| Push force, by result | seated episodes pushed less than most tilted ones | Weak pushing is NOT shown to be the cause |

RTC is off for this checkpoint: LeRobot 3f2c29ef drops the RTC prefix for relative-action GR00T models
(`modeling_groot.py:356`). Runs with `--rtc=true` were plain async.

## Approaches considered

| | How | Trade-off |
|---|---|---|
| **A. Corrections, then RL (chosen by the user)** | Human nudges train the residual, then RL improves it | Needs a nudge mode for the Quest |
| B. RL only | Same residual, no human | Least work; 0-4 % in another lab's insertion tests |
| C. RL on VLA features | Corrects whole chunks inside the model | Separate work per VLA, against goal 2 |

## Design

### Where it sits

A new client class in the `openarm_umeow` plugin, stacked inside the recorder and the metrics, so both see the final
action. The hook is `_action_tensor_to_action_dict`, where one action has just been popped from the queue. The policy
server does not change. Without the new flag, the client behaves exactly as today.

```
VLA chunk -> queue -> base action (16 joints) --+
                                                +--> right arm joints 1-7 adjusted --> existing safety guard --> robot
cameras, joints, torque --> residual (10 Hz) ---+
Quest grip held          --> your nudge replaces the residual
```

### The residual action (my calls)

- **Six numbers:** 3 translation and 3 tilt, in the left hand's frame, because the left hand holds the charger. The
  tilt turns about the right fingertip point (the URDF's `openarm_right_hand_tcp`), so tilting does not swing the battery.
- **Right arm joints 1-7 only.** The left arm and both grippers always follow the VLA.
- **Caps:** the fingertip moves at most 7 mm in total (length, not per axis) and tilts at most 6 degrees, which is less than
  the demos vary among themselves. An AA battery is 14.5 mm wide, so 7 mm stays under half of the closest possible slot
  spacing. First robot runs use 3 mm and 3 degrees. The tilt cap may rise, up to 10 degrees, only if your corrections keep
  hitting it. Caps are frozen after the first 10 corrected episodes.
- **Force limit:** the residual is reduced whenever the force estimated from the command-to-measured gap would pass the
  demos' maximum, about 30 N down and 22 N sideways. If the force is still above that with the residual at zero, the
  residual stays off for the rest of the episode. This limits what the residual adds. It does not limit the VLA itself, which
  reached 41-45 N in your evaluation with no residual at all.
- **Joint and speed limits of its own:** at most 0.25 rad per joint (0.12 rad in the 3 mm, 3 degree runs), measured on demo
  poses as what 99 % of full-size corrections need, and at most 30 mm/s and 30 degrees/s. The existing safety hold trips
  only at 0.25 rad per tick or 0.5 rad error, far too coarse for this.
- **Rate:** decided at 10 Hz, interpolated to 30 Hz. This avoids noise through the velocity feed-forward.
- **Mapping:** forward kinematics of the base action, offset, then a damped Jacobian step to the joints.
- **Outer limit, last resort only:** the commanded right-in-left position stays inside the box the demos visited in this
  phase, plus 10 mm. If it is still outside with the residual at zero, the drift is already in the VLA's own command: the
  residual stays off and the episode does not count. The box covers several slots, so it does not protect the
  neighbouring battery.
- **Safety hold during an episode:** the residual goes to zero and the episode does not count.

### When it is on

It switches on when the right gripper has closed on the battery and the hands are closer than 100 mm. It then **stays on**
through the release and the push, and switches off only above 120 mm, fading out over 0.3 s. While the gripper is opening
or closing the residual is held still, so the hand does not shift at release. The same numbers are used for every VLA.

### Stopping drift with relative-action models

GR00T predicts each chunk relative to the measured joints, which already contain the residual. So a correction can be added
again with every chunk, or be cancelled under contact, depending on what state the VLA is sent. A one-joint model
(`research/residual_rl/drift_model.py`) shows how much of a constant correction is left 5 s later. 1.0 is perfect. The model
covers corrections made while approaching and while pressing, in both directions, free, half blocked and fully blocked.

| State sent to the VLA | If the VLA follows its state fully | If it follows 60 % |
|---|---|---|
| Unchanged | 1.0 to 40 (runs away) | 1.0 to 2.5 |
| Minus the full residual (first draft) | 0 to 0.7 (**gone when pressing**) | 0.4 to 1.0 |
| Minus what the arm carried out, usual gap taken at switch-on | 0 to 12 | 0.6 to 1.4 |
| **Minus what the arm carried out, usual gap = steady part + lag x speed** | **0.6 to 1.1** | **1.0** |

We use the last one. Per joint, the client compares command and measurement, removes the gap that normal motion explains,
and subtracts only the part of the residual the arm has really carried out. The steady part and the lag are fitted from the
demos. The subtraction is made on a copy, so the recorded data keeps the true joint state.

**The table assumes a perfect fit, and the real fit is not.** Below, the model uses the real fitting errors of held-out
demos (0.004-0.010 rad per joint, averaged over one second). It shows how often a correction keeps 0.6 to 1.2 of its size:

| How strongly the VLA follows its state | Small correction (0.02 rad) | Medium (0.05 rad) | Large (0.10 rad) |
|---|---|---|---|
| 100 % | 13 % | 21 % | 41 % |
| 80 % | 27 % | 54 % | 81 % |
| 60 % | 58 % | 83 % | 97 % |
| 40 % | 81 % | 97 % | 100 % |

So this design works only if **this** checkpoint follows its state by clearly less than 80 %. The only figure so far, about
60 %, comes from the Pringles GR00T model. **It is measured on this checkpoint first, before anything is built.**

**There is no working fallback yet.** The first idea was to send the true state and limit the running sum. In the same model
the correction then drops to zero under full contact at every setting, so it is dropped. If the measurement fails, we stop
and I bring you a changed design. The images still show the shifted hand, which recorded frames cannot test.

### What the residual sees

- Crops around the fingertips from both wrist cameras, through a frozen ResNet-18 (already on this machine). Keep a
  spatial feature map, not one pooled vector, because millimetres matter.
- Right-in-left hand pose, right-arm joint velocity and motor torque with a short history, the base action relative to
  the current pose, the previous residual, the right gripper command, and time since it switched on.

Torque comes from `get_motor_health()`, which needs no extra CAN traffic. Its quality is unknown until the baseline runs.

### Your correction (Quest)

Hold the **right grip**: your hand motion since you pressed is added to the residual that was active at that moment, at one
quarter scale (28 mm of hand motion is 7 mm). It has the same caps as the network, so a correction can never do more than
the residual could learn. **Keep holding until the battery is in and pushed down.** When you let go, control fades back to
the network over 0.3 s. It reads the Quest packets directly and does not use the existing teleop driver, whose grip means
"hold" and whose X means "go home". Quest packets regularly pause for 0.1-0.25 s, so the nudge holds still during a pause
and fades out after 0.4 s.

### Labels

After each episode one key, read only from the evaluation terminal: `s` success, or `1` dropped, `2` wrong slot, `3` tilted or not pushed in, `4` other.
Every failure counts as 0. The next episode does not start without a label.

**Success (my proposal):** when the arms start to return, the battery lies flat in the slot that was empty, both ends in,
and no other battery was pushed out.

### Learning

- **Small networks:** one actor, 10 critics with LayerNorm. The actor's last layer starts at zero, so the first policy
  equals the VLA.
- **Stage 1, corrections:** supervised. Target is your nudge while you hold the grip, and zero in episodes that succeeded
  with no correction. Other steps are not used.
- **Stage 2, RL:** TD3 on the same actor, plus an imitation term on corrected steps. Only steps with the residual on are
  stored. The episode's label is the reward at switch-off or at the end of the
  episode, whichever comes first: 1 for success, else 0. Exploration noise is 1 mm and 0.5 degrees, smoothed between
  decisions and inside the same caps. Batches are half corrected data and half
  autonomous data. The critics train first, on the baseline and correction episodes, before the actor moves.
- **Corrections during RL** are allowed and are added to the corrected data. Those episodes never count as successes in a
  check.
- **When it trains:** during the scene reset, after the arms are home. About 5 ms per update on this GPU (random-data
  test), so a few hundred updates take a few seconds and never compete with the VLA during an episode. It runs in small
  batches so the keys keep working, and the reset time must be longer than the 3 s in the current command.
- **Starting hyperparameters:** discount 0.98 at 10 Hz, 3-step returns, batch 256, critic rate 3e-4, actor rate 3e-5.
- The 55 demos are not used as residual targets: the VLA was trained on them, so the difference would be almost zero.
- Our own small TD3 instead of LeRobot's SAC, which lacks an imitation term, multi-step returns, a zero start and a
  deterministic test mode. The ResFiT code is CC-BY-NC, so none of it is copied.

### What is saved

Per episode: base action, residual, the action the robot actually executed, joint state, velocity, torque, camera crops,
whether you were correcting, the label, and the exact execution settings. Everything stays local in `outputs/residual/`,
and the residual mode never uploads to the Hub. The recorder is always on in this mode, because without it the client reads
the robot only when it sends an observation.

## Order of work and stop rules

| Step | Robot episodes | Go on if |
|---|---|---|
| 0. Build it, test with a fake robot, run the offline checks | 0 | All checks below pass |
| 1. Choose the chunk smoothing, then freeze every execution setting | about 20 | A setting lowers the jump at new chunks and is not visibly worse |
| 2. Labelled baseline, residual off | 40 | At least half reach the right slot. If not, more demos are the better investment |
| 3. Corrections, then stage 1, then a check without help | 40 + 20 | The check is at least 20 % and not below the baseline. If not, no RL |
| 4. RL, with a check without help or exploration after 50 and 100 episodes | 100 + 40 | Stop if a check is 4 or more successes of 20 below step 3 |
| 5. Final comparison | 3 x 40 | Reported whatever the result |

About 380 episodes, roughly 7 hours of robot time at about 65 s each, over several sessions.

**Final comparison.** Three methods: the VLA alone, the residual trained on **all** corrections without RL, and the
residual after RL. The second one uses every correction from steps 3 and 4, so RL gets no credit for extra human data. The
Quest is off for all three.

- 40 fixed layouts (empty slot, charger, battery, start position), written down before step 2 and **never used in training**.
- The three methods run back to back on each layout, in shuffled order, so battery wear and daily drift affect them equally.
- The screen hides the method until you have pressed the label.
- **The one main test:** VLA alone against the residual after RL, paired by layout, over all episodes. With 40 layouts there
  is roughly an 86 % chance to detect 25 % rising to 60 %, but only 56 % for 25 % rising to 50 % (computed for an unpaired
  test).
- **RL against corrections only** is reported as numbers, not as proof: 40 layouts are too few to separate two close methods.
- The policy tested is the last RL checkpoint, unless the check at 100 is 4 or more successes below the one at 50.

**After GR00T:** repeat steps 2-5 for pi0.5 and SmolVLA. This needs battery checkpoints for them. Expect a separate
residual per VLA.

## Checks before the robot moves

1. Residual off: actions are identical to today's client, bit for bit.
2. Before anything is built: how strongly this checkpoint follows its state. Above 80 %, stop.
   After the state handling is built: drift on the real GR00T with recorded frames over 20 chunks, with the simulated arm
   following fully, half and not at all, and with the real fitting errors added. At least 90 % of the cases must keep 0.6
   to 1.2 of a 7 mm correction, and 0.5 to 1.5 of a 3 mm one. If not, stop.
3. Caps, force limit, outer limit, stay-on through release, fade, safety hold and lost Quest packets, with the fake robot.
4. Loop time with the VLA and the residual on the same GPU: at least 29 Hz on average and 99 % of ticks under 45 ms.
   Peak GPU memory leaves at least 1 GB free.
5. The learner solves a toy version (known offset, sparse reward) from corrections and then RL.

**First robot run, in free space:** the residual alternates between +3 and -3 mm every 2 s. Pass: the measured hand follows
by 4 to 8 mm at each switch, and the VLA's own target does not drift with or against the residual by more than 1 mm/s. The
VLA's normal motion cancels out over many switches. This is the only test of how GR00T reacts to the shifted images. If it
fails, we stop.

## Risks

- **Robot:** each session needs the user's approval, hand on the emergency stop.
- **The VLA may fight the residual,** because the cameras show the shifted hand. The free-space run shows whether it does.
- **Memory:** 30 GB RAM, about 10 GB free now. Loading GR00T needs more, so close the large browser tab first.
- **CAN:** one arm can freeze silently during a run. The client stops the episode if one arm's readings stop changing.
- **Caps too small:** if more than a quarter of corrected steps sit at a cap, stop and review the caps before RL.
- **Wear:** hundreds of insertions on the same charger springs can change the task. Swap chargers during training.

## Left to the builder

File layout, crop size, history length, feature caching, network sizes, whether the actor runs on GPU or CPU, damping.

## Evidence

Read in the papers themselves on 2026-12-24; single-lab results, mostly 10-30 trials.

- ForceRFT, arXiv 2609.22840: plug insertion 7/30 for SmolVLA, 12/30 with a force-conditioned base, 19/30 with
  corrections only, 25/30 with RL.
- Res-HIL, arXiv 2609.30023: harder peg task 28 % to 96 %; residual RL without a human 0-4 % on its five tasks.
- ResFiT, arXiv 2509.19301: real bimanual robot, 14 % to 64 % and 23 % to 64 %.
- VLA post-training for dexterous hands, arXiv 2609.19666: little gain when the base is below about 20 %.
- RRL-AC, arXiv 2612.01035: two OpenArms, 33 % to 80 % in 200 episodes, with far larger GPUs.

No paper found does this with GR00T on one 16 GB GPU, so these gains may not carry over.
