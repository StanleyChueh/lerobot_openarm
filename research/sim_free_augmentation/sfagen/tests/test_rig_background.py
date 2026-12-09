"""R59: cross-demo background combine/consistency and the side-effect mask."""
import unittest
import numpy as np
import torch
from sfagen.rig_background import combine, consistency
from sfagen.render import Renderer


class TestRigBackground(unittest.TestCase):
    def test_static_footprint_filled_from_other_demos(self):
        a = np.full((4, 4, 3), 200.0, np.float32); b = a.copy(); c = a.copy()
        a[1, 1] = np.nan                      # never free in demo a (static object), free in b and c
        B, cons = combine([a, b, c])
        self.assertEqual(B[1, 1, 0], 200.0); self.assertEqual(max(cons), 0.0)
        only_one = a.copy(); only_one[0, 0] = np.nan; B2, _ = combine([only_one, a])
        self.assertTrue(np.isnan(B2[1, 1, 0]))   # free in < 2 demos -> undefined

    def test_consistency(self):
        B = np.full((8, 8, 3), 200.0, np.float32); p = np.full((8, 8, 3), 203, np.uint8); p[0, 0] = 0
        self.assertEqual(consistency(B, p), 3.0)

    def test_effect_mask(self):
        H = W = 64; r = Renderer.__new__(Renderer)
        r.H, r.W, r.dev, r.cat_of = H, W, "cpu", np.array([0, 1, 2])   # parts: 0,1 arms; 2 object
        r.rec = type("R", (), {"arms": ("L", "R")})()
        r.plate = torch.full((H, W, 3), 200.0); r.rig_bg = np.full((H, W, 3), 200.0, np.float32)
        img = torch.full((H, W, 3), 200.0); part = torch.full((H, W), -1, dtype=torch.long)
        part[20:30, 20:30] = 2
        img[30:34, 20:30, 0] = 230.0          # halo touching the object
        img[55:60, 55:60, 0] = 230.0          # unrelated change far away
        m = r._effect(img, part, torch.tensor([False, False, True]), {"radius": 25, "tau": 12})
        self.assertTrue(m[30:34, 20:30].all()); self.assertFalse(m[55:60, 55:60].any()); self.assertFalse(m[20:30, 20:30].any())
        m2 = r._effect(img, part, torch.tensor([False, False, False]), {"radius": 25, "tau": 12})
        self.assertFalse(m2.any())            # object not moved -> no effect mask


if __name__ == "__main__":
    unittest.main()
