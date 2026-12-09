import unittest, numpy as np
from sfagen.recon import hill_climb


class HillClimb(unittest.TestCase):
    grid = [round(float(L), 6) for L in np.arange(-3.0, 0.51, 0.25)]

    def test_unimodal_equals_argmax(self):
        for peak in (-2.75, -1.0, 0.0, 0.5):
            f = lambda L: -abs(L - peak)   # noqa: E731
            self.assertEqual(hill_climb(self.grid, -0.25, f)[0], peak)

    def test_all_nan_keeps_base(self):
        self.assertEqual(hill_climb(self.grid, -0.25, lambda L: float("nan")), (-0.25, 3))

    def test_few_evaluations(self):
        best, n = hill_climb(self.grid, 0.0, lambda L: -abs(L + 0.25))
        self.assertEqual(best, -0.25); self.assertLessEqual(n, 4)


if __name__ == "__main__":
    unittest.main()
