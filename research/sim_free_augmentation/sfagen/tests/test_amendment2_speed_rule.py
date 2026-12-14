"""P0-4 Amendment 2 (speed rule): matched clock time map, idle-joint envelope floor, defaults reproduce v1.3-rc."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfagen.workspace_plan import matched_time_map, time_map, _stretch_segments
from sfagen.checks import Checker

M = {"t_motion": 10, "t_approach": 40, "t_grasp": 50, "t_rejoin": 80, "protected_windows": [(45, 60)]}
T = 120


class MatchedClock(unittest.TestCase):
    def test_unit_rate_is_identity(self):
        tau, _ = matched_time_map(M, T, np.ones(T))
        np.testing.assert_array_equal(tau, np.arange(T, dtype=float))

    def test_same_segments_as_time_map(self):
        _, kn = matched_time_map(M, T, np.ones(T)); _, kn2 = time_map(M, T, 1.0)
        self.assertEqual(kn["src_knots"], kn2["src_knots"])

    def test_unedited_frames_stay_integer_and_segments_gain_whole_frames(self):
        r = np.ones(T); r[15:35] = 2.7; r[62:75] = 1.9; r[47:58] = 5.0    # 47-58 lies in a protected window: must be ignored
        tau, kn = matched_time_map(M, T, r)
        self.assertEqual(tau[0], 0.0); self.assertEqual(tau[-1], T - 1.0); self.assertTrue(np.all(np.diff(tau) > 0))
        _, segs = _stretch_segments(M, T); out = kn["out_knots"]
        for (a, b, stretch), o0, o1 in zip(segs, out[:-1], out[1:]):
            part = tau[o0:o1]
            self.assertEqual(part[0], a)                                  # every segment starts on its integer source knot
            if not stretch:                                               # copied segments: exact integer source frames
                np.testing.assert_array_equal(part, a + np.arange(b - a, dtype=float))
        self.assertGreater(len(tau), T)                                   # the stretch happened
        prot = [o for (a, b, s), o in zip(segs, zip(out[:-1], out[1:])) if 45 <= (a + b) / 2 <= 60]
        for o0, o1 in prot:
            self.assertTrue(np.all(tau[o0:o1] == np.round(tau[o0:o1])))   # protected window untouched

    def test_slowdown_follows_r(self):
        r = np.ones(T); r[20:30] = 3.0
        tau, _ = matched_time_map(M, T, r)
        dt = np.diff(tau); src = tau[:-1]
        self.assertLess(dt[(src > 21) & (src < 28)].max(), 0.5)           # slowed where r is high
        self.assertAlmostEqual(dt[(src > 12) & (src < 17)].min(), 1.0, places=6)   # source pace where r == 1


class EnvelopeFloor(unittest.TestCase):
    def _ck(self, frac):
        V = [np.array([0.1, 2.0, 1.0, 0.05, 0.4, 0.4]), np.array([0.2, 1.5, 1.2, 0.04, 0.3, 0.5])]
        it = iter(V)
        ck = SimpleNamespace(cfg={"envelope_floor_frac": frac} if frac is not None else {},
                             robot=SimpleNamespace(arms=["L", "R"], sidx={"L": [0, 1, 2], "R": [3, 4, 5]}),
                             ctx=SimpleNamespace(src=SimpleNamespace(arrays=lambda e: (np.zeros((3, 6)), None))),
                             kin=lambda A: (next(it), np.ones(6)), lowest=lambda S: np.zeros(3))
        return Checker.envelope(ck, [0, 1])

    def test_default_is_v13rc(self):
        env = self._ck(None)
        self.assertEqual(env["speed"], [0.2, 2.0, 1.2, 0.05, 0.4, 0.5]); self.assertNotIn("floor_frac", env)

    def test_floor_per_arm(self):
        env = self._ck(0.5)
        np.testing.assert_allclose(env["speed"], [1.0, 2.0, 1.2, 0.25, 0.4, 0.5])   # L floor 0.5*2.0, R floor 0.5*0.5


if __name__ == "__main__":
    unittest.main()
