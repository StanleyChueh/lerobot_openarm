# How strongly the battery GR00T follows its joint state

**Result: about 0.99. The rule says stop.**

If the sent joint state is 0.03 rad off, the model's target is about 0.03 rad off as well.

Rule, fixed before the run: median over the seven joints above 0.8, stop. Otherwise go on; Task 2 makes the final decision.
The median is 1.00, 0.99 and 0.99 at steps 1, 5 and 10. All three are above 0.8, so the choice of step does not matter.

## What was measured

- Model: `ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02`, run as the policy server runs it.
- 60 insertion-phase frames: 30 from 30 demos, 30 from the 20 evaluation episodes (`insertion_frames.json`).
- One right-arm joint of the state is shifted by +0.03 or -0.03 rad. Images and noise stay the same.
- Gain = shift of the absolute target / shift of the state. 1 = the target follows the state, 0 = it ignores it.
- Step k is row k of the chunk, counted from 0: the target k ticks after the observation.

## Gain per joint

Median over 60 frames and both signs, with the 5-95 % range below it.

| step | RJ1 | RJ2 | RJ3 | RJ4 | RJ5 | RJ6 | RJ7 | median of joints | all values, 5-95 % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | 0.98 to 1.01 |
| | 0.98 to 1.00 | 0.97 to 1.00 | 0.99 to 1.01 | 1.00 to 1.03 | 0.98 to 1.01 | 0.99 to 1.01 | 0.99 to 1.01 | | |
| 5 | 0.99 | 0.98 | 0.99 | 1.00 | 0.98 | 1.00 | 0.99 | **0.99** | 0.96 to 1.02 |
| | 0.98 to 1.00 | 0.93 to 1.00 | 0.97 to 1.00 | 0.98 to 1.02 | 0.95 to 1.00 | 0.98 to 1.01 | 0.97 to 1.02 | | |
| 10 | 0.99 | 0.97 | 0.99 | 1.00 | 0.97 | 1.00 | 0.99 | **0.99** | 0.92 to 1.02 |
| | 0.97 to 1.01 | 0.89 to 0.99 | 0.96 to 1.00 | 0.96 to 1.03 | 0.87 to 0.99 | 0.97 to 1.02 | 0.95 to 1.03 | | |

Of the 840 single values per step, 0, 1 and 3 are below 0.8 (steps 1, 5, 10). They come from two frames; the lowest is 0.34.

Largest effects on another joint: RJ5 to RJ4 -0.03 (step 10), RJ2 to RJ4 -0.02 (step 5). All others are 0.01 or less.

## Does it depend on how it was measured?

Median of the seven joints:

| | step 1 | step 5 | step 10 |
|---|---|---|---|
| demo frames | 1.00 | 0.99 | 0.99 |
| evaluation frames | 1.00 | 0.99 | 0.99 |
| shift +0.03 | 1.00 | 0.99 | 0.99 |
| shift -0.03 | 1.00 | 0.99 | 0.99 |
| second noise seed, 15 frames | 1.00 | 0.99 | 0.99 |
| without clipped states | 1.00 | 0.99 | 0.99 |

- **Signs:** within one frame, +0.03 and -0.03 differ by 0.004, 0.008 and 0.013 in the median (steps 1, 5, 10).
- **Clipping of the state:** the model's input is clipped to the training range. In 9.0 % of the pairs it saw less than the full
  shift. Most are RJ6 (56.7 % of its pairs), then RJ1 and RJ3 (2.5 %) and RJ5 (1.7 %). Leaving them out changes nothing.
- **Clipping of the answer:** at its limit in 0.0, 0.0 and 0.2 % of the pairs.

## Is the pipeline right?

- The same frame with the same seed gives exactly the same numbers.
- On the demo frames the model is close to the recorded action, much closer than holding the current state:

| mean error, rad | step 1 | step 5 | step 10 | step 15 |
|---|---|---|---|---|
| model | 0.0033 | 0.0044 | 0.0063 | 0.0089 |
| holding the current state | 0.0177 | 0.0326 | 0.0498 | 0.0640 |

- `--self-check` replaces only the network by a fake one with gain 0.6 and gets 0.60 for every joint.

One extra run on 12 of the frames, not stored in the npz, shows why the gain is so high:

- The shift does reach the network. It just hardly uses it.
- Sending the joint state of another frame (0.12 rad away per joint) changes the network's own answer by 0.003 rad at step 5.
  Another noise seed changes it by as much. Sending the images of another frame changes it by 0.017 rad.
- So the network plans its motion from the images, and the decoder adds that motion to the state.
- The gain is the same for shifts of 0.01, 0.03, 0.10 and 0.25 rad (0.98 to 1.00), and for all seven joints shifted together.

## Files

- `state_gain.py`: the measurement. `state_gain.py --self-check` runs the test without the model.
- `state_gain.npz`: every shift as [frame, shifted joint, sign, step, target joint], so the 7x7 matrix is available.
- `insertion_frames.json`: the 60 frames, for Task 2.
