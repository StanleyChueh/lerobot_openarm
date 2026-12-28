# Do the wrist cameras show how far the right hand still is from the right place?

**Result: the rule is not met. In the last second before release, this probe gets nothing from the images that the joints do
not already give.** Earlier they do help: at 1.5 s, and at 2.0 s when one model is trained on all times. The probe is coarse, so the fail does not prove that
the cameras cannot show the last millimetres.

Rule, fixed before the run: at 1.0 s and at 0.5 s before release, joints + images must have a mean horizontal error at least
20 % below joints only, and the 95 % interval of the paired difference must lie below 0 at both times.

- 1.0 s: 5.37 mm against 5.40 mm (-1 %), difference -0.03 mm, 95 % -0.18 to +0.12. Not met.
- 0.5 s: 3.13 mm against 3.09 mm (+1 %), difference +0.04 mm, 95 % -0.17 to +0.26. Not met.

![error against time](image_probe.png)

Mean horizontal error in mm (median, 95 %) on demos the model never saw. After the semicolon: mean 3-D error.

| s before release | demos | spread of the target, sd x, y, z | training mean | joints only | images only | joints + images |
|---|---|---|---|---|---|---|
| 2.0 | 37 | 13.4, 21.7, 11.4 | 22.87 (21.4, 47.9); 25.63 | 13.96 (12.3, 31.1); 15.83 | 16.06 (13.2, 36.9); 19.79 | 14.09 (12.5, 31.1); 16.29 |
| 1.5 | 51 | 10.4, 11.6, 8.5 | 13.85 (13.4, 27.8); 16.21 | 9.95 (9.0, 17.1); 11.17 | 10.56 (8.7, 22.6); 12.69 | 8.30 (7.7, 17.2); 9.74 |
| 1.0 | 53 | 5.9, 5.2, 5.1 | 7.08 (6.3, 14.1); 8.86 | 5.40 (5.5, 10.1); 6.89 | 6.05 (5.2, 12.9); 7.53 | 5.37 (5.3, 10.0); 6.75 |
| 0.7 | 53 | 3.6, 3.4, 3.4 | 4.19 (3.6, 9.6); 5.33 | 3.78 (3.3, 8.0); 5.02 | 4.03 (3.5, 8.9); 5.15 | 3.86 (3.4, 8.2); 5.12 |
| 0.5 | 53 | 2.6, 2.6, 3.3 | 3.23 (2.7, 6.5); 4.34 | 3.09 (2.8, 5.9); 4.19 | 3.29 (2.8, 6.9); 4.34 | 3.13 (2.9, 5.9); 4.17 |
| 0.3 | 53 | 1.3, 1.9, 2.3 | 2.04 (1.9, 3.7); 2.64 | 1.98 (2.0, 3.6); 2.71 | 2.06 (1.9, 3.7); 2.65 | 1.98 (2.0, 3.6); 2.71 |

## What was measured

- 53 human demos (55 without 22 and 23). Release = the last tick before the right gripper command starts to open. On a contact
  sheet of 8 demos (0, 7, 14, 21, 30, 37, 44, 52), taken one tick later, the fingers are still closed on the battery and its
  lower end is in the slot. 0.33 s later the fingers are open and the battery stays there, tilted and not yet pushed in.
- Target = right-hand position at release minus now, in the left-hand frame. "Horizontal" = x and y, the plane of the charger
  face: x runs along the battery (up in the room), y across the slots. The pressing direction is z: the hand backs off 9 mm in
  -z after the release and moves 20 mm in +z in the first 1.5 s of the push. During the push the arm command also shifts
  sideways in y, so z is the main direction and not the only one. The 3-D errors give the same answer.
- One ridge model per time, 10 folds by episode. PCA size, scaling, regularisation and the weight of the images are chosen
  inside the training folds. Images: frozen ResNet-18 up to layer3, 6x6 map, both wrist cameras.

## Controls

- **Images of another demo** (20 swaps, mean): 5.55 mm at 1.0 s and 3.14 mm at 0.5 s. There was no benefit to lose at these
  times. At 1.5 s there is one, and the swap removes it: 8.30 mm becomes 10.15 mm, and 9.94 mm when the other demo has the same
  slot. Joints only is 9.95 mm.
- **Number of training demos** 10, 20, 30, 47 (mean of 5 draws). Joints + images: 7.66, 6.71, 5.99, 5.58 mm at 1.0 s and 3.72,
  3.31, 3.22, 3.11 mm at 0.5 s. Joints only: 7.20, 6.38, 5.91, 5.50 mm and 3.58, 3.33, 3.17, 3.08 mm. At no size do the images
  gain more than 0.02 mm at these two times.
- **Other choices** give the same answer at 1.0 s and 0.5 s: 20 other fold splits (change by images -3 to +5 %), folds in
  recording order, without demo 36, and all joint numbers kept while only the images are reduced.

Added after the first run, so weaker evidence:

- **One model for all times** instead of one per time. The rule fails here too: -4 % at 1.0 s (95 % -0.93 to +0.53 mm) and +7 %
  at 0.5 s (-0.38 to +1.04 mm). Further away the gain is clear: 13.55 to 9.58 mm at 2.0 s (-29 %, 95 % -5.54 to -2.45 mm) and
  9.14 to 6.97 mm at 1.5 s (-24 %, -3.33 to -1.09 mm). Images of another demo lose it (13.65 and 9.16 mm). With the same slot
  they lose two thirds of it (12.18 and 8.39 mm), so about one third of the gain is only knowing the slot.
- **Yardstick.** The images alone had to give the present hand-to-hand position, which the joints already give. They miss it by
  7.9 mm at 1.0 s and 6.1 mm at 0.5 s. That is more than the error of simply guessing the mean remaining distance (7.1 and
  3.2 mm). So these features with about 50 demos are too coarse for the last millimetres.

## Limits

- These are demos by a human, not the robot's own mistakes. Passing would have been necessary but not sufficient.
- A trained or finer image encoder might see more. This test does not say.
- At 0.5 s even the joints (3.09 mm) hardly beat the training mean (3.23 mm). Part of the rest may be the human's free choice of
  where to let go, which no sensor can predict.
- At 1.0 s, 5 of the 10 folds gave the images weight 0. The narrow interval there partly means "images switched off".
- The slot changes with the demo number (slot 1 in 0-19, 2 in 20-39, 3 in 40-54), so slot and recording time are mixed.
- In demo 36 the left wrist camera is pushed out of place before the insertion. It is kept.

Run: `image_probe.py` (about 20 s; the features are cached in the session scratchpad and rebuilt if missing).

## The same test with GR00T's own features (added later, no pass rule)

The residual that was built reads GR00T's averaged image tokens, not a ResNet. `feature_probe.py`, same demos, folds and models:

| s before release | demos | training mean | joints | images | joints + images | change by images | 95 % of the difference, mm | present hand position from images |
|---|---|---|---|---|---|---|---|---|
| 2.0 | 37 | 22.87 | 13.96 | 14.56 | 13.86 | -1 % | [-1.52  1.32] | 13.63 |
| 1.5 | 51 | 13.85 | 9.95 | 9.14 | 8.23 | -17 % | [-2.58 -0.84] | 8.69 |
| 1.0 | 53 | 7.08 | 5.40 | 5.84 | 5.29 | -2 % | [-0.48  0.25] | 7.27 |
| 0.7 | 53 | 4.19 | 3.78 | 3.94 | 3.76 | -1 % | [-0.19  0.17] | 6.24 |
| 0.5 | 53 | 3.23 | 3.09 | 3.22 | 3.19 | +3 % | [-0.03  0.24] | 7.23 |
| 0.3 | 53 | 2.04 | 1.98 | 2.04 | 2.01 | +2 % | [-0.01  0.07] | 7.04 |

Mean horizontal error in mm. Same picture as above: a help at 1.5 s, nothing in the last second, and the present hand position only to
6-7 mm. So these features do not visibly solve the reader problem. What this cannot tell: a linear reader on 53 successful demos,
where only 3-7 mm are left to explain, says little about a trained network on failed runs, where the errors are larger.
