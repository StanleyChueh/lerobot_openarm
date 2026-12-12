import unittest
import numpy as np
from sfagen.rig_background import combine


class TestRigFill(unittest.TestCase):
    def test_never_seen_pixels_filled_from_table_not_left_nan(self):
        m = np.full((40, 40, 3), 230, np.float32); m[10:20, 10:20] = np.nan        # an object that never leaves its spot
        B, _ = combine([m, m.copy()], fill=True)
        self.assertTrue(np.isfinite(B).all()); self.assertLess(np.abs(B[15, 15] - 230).max(), 3)
        self.assertTrue(np.isnan(combine([m, m.copy()])[0][15, 15, 0]))          # default unchanged


if __name__ == "__main__":
    unittest.main()
