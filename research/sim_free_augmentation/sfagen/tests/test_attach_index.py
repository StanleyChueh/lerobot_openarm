"""plan._attach must skip the X entry of every 'placed' segment (R47 push before the grasp, R24 set-down/regrasp)."""
import unittest
import numpy as np
from sfagen.plan import _attach


class _Rec:
    arms = ("L", "R")

    def tool_local(self, arm, t):
        return np.eye(4)


class TestAttachIndex(unittest.TestCase):
    def test_placed_before_grasp(self):
        Xp, Xa = np.eye(4) * 2, np.eye(4) * 3
        o = {"holder": [("table", 0, 10), ("placed", 10, 20), ("R", 20, 30)], "X": [Xp, Xa]}
        np.testing.assert_array_equal(_attach(o, _Rec(), "R", 25), Xa)

    def test_regrasp(self):
        X1, Xp, X2 = np.eye(4) * 2, np.eye(4) * 3, np.eye(4) * 4
        o = {"holder": [("table", 0, 5), ("L", 5, 10), ("placed", 10, 15), ("R", 15, 30)], "X": [X1, Xp, X2]}
        np.testing.assert_array_equal(_attach(o, _Rec(), "L", 7), X1)
        np.testing.assert_array_equal(_attach(o, _Rec(), "R", 20), X2)


if __name__ == "__main__":
    unittest.main()
