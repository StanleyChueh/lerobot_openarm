# Fixed-camera encoder offset result

**Gate failed.** On five held-out demos, the fitted offsets reduced right-arm mean silhouette-edge error from 17.395 to 16.504 px (0.891 px improvement, threshold >1 px). Gains by demo 1, 3, 5, 7, 9 were 0.315, 0.792, 0.854, 0.954 and 1.539 px. Left-arm mean error moved from 15.333 to 15.336 px. Each arm contributed 60 held-out frame means. R06/F supplied the fixed mask observations. They were prompted using the original URDF and are an imperfect reference. The development data and camera have been used in earlier studies.

The worst-arm pooled 95th-percentile transverse discrepancy was 27.808 mm before fitting and 27.157 mm with the candidate offsets. These numbers come from one camera. Error along its optical axis remains unmeasured. The original parameters apply to generation because the offset adoption gate failed.

The paired images show the last sampled frame of each held-out demo. Green marks the observed mask edge and orange marks the eligible projected contour. Camera housings and cables are visibly imperfectly represented at these poses. This operator inspection cannot identify which part of the residual is due to joint zero, latency, mask quality or missing geometry.

The CPU synthetic coordinate check recovered [+0.079, −0.061, +0.096] rad for an injected [+0.080, −0.060, +0.090] rad at a fixed camera. Error fell from 3.738 to 0.042 px.
