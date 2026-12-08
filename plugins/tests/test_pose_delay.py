"""PoseDelayBuffer bridges a Quest frame hole with a straight line. No hardware.

    env -u PYTHONPATH LD_LIBRARY_PATH=/usr/local/cuda/lib64 python plugins/tests/test_pose_delay.py
"""

import numpy as np

from lerobot_teleoperator_openarm_quest.quest_input import PoseDelayBuffer

q = [0.0, 0.0, 0.0, 1.0]
buf = PoseDelayBuffer(0.15)
arrival_offset = 100.0  # PC clock minus headset clock
# the hand moves along x at 0.5 m/s; packets every 1/72 s with a 120 ms hole after t=0.2
times = [t for t in np.arange(0.0, 0.5, 1 / 72) if not 0.2 < t < 0.32]
samples = []
for now in np.arange(0.0, 0.7, 0.002):
    while times and times[0] + arrival_offset <= now + arrival_offset:
        t = times.pop(0)
        buf.push(t, t + arrival_offset, np.array([0.5 * t, 0.0, 0.0, *q]))
    samples.append(buf.sample(now + arrival_offset, None)[0])

x = np.array(samples)
v = np.diff(x) / 0.002
moving = v[(np.arange(len(v)) * 0.002 > 0.17) & (np.arange(len(v)) * 0.002 < 0.6)]
assert np.allclose(moving, 0.5, atol=0.02), (moving.min(), moving.max())  # no stop, no rush through the hole
assert abs(x[-1] - 0.5 * max(t for t in np.arange(0.0, 0.5, 1 / 72))) < 1e-6  # ends on the newest pose
assert PoseDelayBuffer(0.0).sample(0.0, "newest") == "newest"  # 0 = old behaviour
print("PASS  pose delay buffer")
