import unittest
import numpy as np
from sfagen.same_object import candidate


def poses(xyz):
    T = np.tile(np.eye(4), (len(xyz), 1, 1)); T[:, :3, 3] = xyz; return T


class SameObject(unittest.TestCase):
    n = 100

    def lift(self, dx_right):
        """L closes at 10, R at 20, both lift 10 cm from 30 to 60, open at 95 (> 60 frames: not a hand-over); R drifts dx_right."""
        z = np.clip((np.arange(self.n) - 30) / 30, 0, 1) * 0.10
        L = np.c_[np.zeros(self.n), np.full(self.n, 0.1), z]; R = np.c_[z * dx_right / 0.10, np.full(self.n, -0.1), z]
        ev = {"L": {"closes": [10], "opens": [95]}, "R": {"closes": [20], "opens": [95]}}
        return ev, {"L": poses(L), "R": poses(R)}

    def test_coupled(self):
        ev, tcp = self.lift(0.01)
        self.assertEqual(candidate(ev, tcp, "R", 20, self.n), ("coupled", "L"))

    def test_relative_motion_is_not_coupled(self):
        ev, tcp = self.lift(0.12)          # the gap changes by 12 cm while both move >= 10 cm: drift > 0.5 x motion
        self.assertIsNone(candidate(ev, tcp, "R", 20, self.n)[0])

    def test_handover_is_left_to_the_handover_rule(self):
        ev, tcp = self.lift(0.0); ev["L"]["opens"] = [40]
        self.assertIsNone(candidate(ev, tcp, "R", 20, self.n)[0])

    def test_regrasp(self):
        ev = {"L": {"closes": [10], "opens": [40]}, "R": {"closes": [60], "opens": [90]}}
        L = np.zeros((self.n, 3)); R = np.zeros((self.n, 3)); R[:, 0] = 0.05
        self.assertEqual(candidate(ev, {"L": poses(L), "R": poses(R)}, "R", 60, self.n), ("regrasp", "L"))
        R[:, 0] = 0.20
        self.assertIsNone(candidate(ev, {"L": poses(L), "R": poses(R)}, "R", 60, self.n)[0])
        ev["L"]["closes"] = [10, 50]; ev["L"]["opens"] = [40, 95]      # something else grasped in between
        R[:, 0] = 0.05
        self.assertIsNone(candidate(ev, {"L": poses(L), "R": poses(R)}, "R", 60, self.n)[0])


if __name__ == "__main__":
    unittest.main()
