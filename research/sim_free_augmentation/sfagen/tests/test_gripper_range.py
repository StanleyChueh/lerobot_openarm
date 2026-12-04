"""A gripper that never moves in the demos (autoconfig: open_raw == closed_raw) must read as open, not NaN.
NaN openness made the finger links NaN, so they vanished from the calibration render (open_microwave, 2026-12-04)."""
import unittest
from types import SimpleNamespace
import numpy as np
from sfagen.robot import Robot


class GripperRange(unittest.TestCase):
    def test_constant_gripper_is_open(self):
        fake = SimpleNamespace(arms=["L", "R"], sidx={"L": [0], "R": [2]}, joint_offsets={},
                               grip={"L": {"state_index": 1, "open_raw": 1.0, "closed_raw": 0.0},
                                     "R": {"state_index": 3, "open_raw": 1.0, "closed_raw": 1.0}})
        out = Robot.split(fake, np.array([[0.1, 0.25, 0.2, 1.0], [0.1, 0.0, 0.2, 1.0]]))
        np.testing.assert_allclose(out["gL"], [0.25, 0.0])
        np.testing.assert_allclose(out["gR"], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
