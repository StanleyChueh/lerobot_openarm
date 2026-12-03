# Model-gap probe v1: analysis rule (frozen)

Frozen: 2026-12-01 10:59:56 CST, before any measurement. Branch probe/model-gap-v1, commit 20dfa49.
predictions.json has not been opened.

## Error per hold
e = real_gap - model_gap at each hold, in mm.
Positive e means the model is cautious: it puts the arm closer to the body than it really is.
model_gap is recomputed at the MEASURED joint angles (median over the hold) from the CSV log.

## Margin rule
The real-world clearance target stays 20 mm.
- If e > 0 at every hold: new body margin in the model = 20 mm - min(e over all 9 holds), never below 10 mm.
- If any hold has e < 0: new body margin in the model = 20 mm + |min e|.

## Cause fit
- The same offset at every pose points to the arm mount.
- An offset that changes when one joint turns points to that joint's zero
  (episodes 6, 7, 8 turn right joints 1, 2, 3 by +5 deg from the episode 0 pose).
- An offset that grows with reach points to sag under gravity.

## No change to this rule after seeing data.
