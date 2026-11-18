# Revised Stage 1 failed at the copied start pose

The revised planner enforces pair-specific clearance. It rejected **516 of 516** Pringles proposals from ten sources before optimizing a trajectory. The N=100 selector returned **0**. At the three frozen rear-left evaluation starts, the counts within 4 cm were **0, 0, 0**. V04 had **8, 8, 13**, and the revised acceptance gate required a mean of **7.76**.

Every synthetic proposal starts at its source's first pose. In that modeled pose the limiting pair was **right link 4 and the right wrist-mount cable**, with **11.63–11.72 mm** of clearance against a **20 mm** requirement. These were positive gaps. They trigger a margin rejection rather than recording a collision. No trajectory was optimized or rendered because each proposal violates a necessary condition. The counts therefore measure start-pose feasibility, and they say nothing about which targets could clear a different, independently qualified start pose.

![Clearance at each copied start and locations tested around the rear-left targets](clearance_and_targets.png)

## Constraint and verification

Modeled contacts in recorded demonstrations are permitted. The synthetic gate checks float32 states and commands across the entire modeled trajectory, including copied sections, nonadjacent robot links and the payload. An interval passes only if a conservative bound on relative motion establishes positive margin through the interval. Pair policy uses **20 mm** for free-space pairs and **2 mm** for local two-edge neighbors, with **559** robot pairs and **64** small-margin pairs. The mount parts are collision-only attachments to the wrist. The interpolation certificate and active clearance repair are tested on fixtures. The run's necessary-condition exit exercised rejection on all real input starts.

Stage 2 transfer remains gated on an OpenArm pass. The modeled cable represents its pinned rigid CAD shape. Physical cable deformation and robot tracking error remain outside the certificate.

All **83 tests passed**, including seven new regressions. The flags-off guard matched **28/28 candidate files** and **4/4 body renders**.

[Protocol](protocol.md) · [Metrics](metrics.json) · [Collision pair policy](robot_pairs.json) · [Reproduction](reproduce.md) · [Independent review](independent_review.md) · [Final guard](guard_result.json)
