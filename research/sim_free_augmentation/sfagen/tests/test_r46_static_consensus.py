"""R46: static-period consensus of the frame-0 mask, decided 2 of 3 with the SAM 3 board instance."""
import unittest
from types import SimpleNamespace
import numpy as np
from sfagen.recon import Recon


def fake(m0, mt, s3, T=30):
    H, W = m0.shape; masks = {"obj0": np.stack([m0] + [mt] * (T - 1)).astype(np.uint8), "left": np.zeros((T, H, W), np.uint8)}
    r = SimpleNamespace(objects=[{"name": "obj0", "grasp_frame": 20}], info={}, T=T, arms=["left"], masks=masks)
    r._sam3_instances = lambda: s3
    return r


def box(y0, y1, x0, x1, H=60, W=80):
    m = np.zeros((H, W), bool); m[y0:y1, x0:x1] = True; return m


class R46(unittest.TestCase):
    def test_leaky_prompt_frame_is_replaced(self):
        obj, leak = box(20, 40, 30, 50), box(5, 55, 5, 75)
        r = fake(leak, obj, [box(20, 40, 30, 51)])
        np.testing.assert_array_equal(Recon._r46(r, 0, leak), obj)
        self.assertEqual(r.info["r46"]["obj0"]["status"], "consensus")

    def test_kept_when_sam3_backs_frame_0(self):
        full, part = box(10, 50, 20, 60), box(40, 50, 35, 45)     # track lost the body, kept the handle
        r = fake(full, part, [box(10, 50, 20, 61)])
        np.testing.assert_array_equal(Recon._r46(r, 0, full), full)

    def test_kept_without_board(self):
        leak, obj = box(5, 55, 5, 75), box(20, 40, 30, 50)
        np.testing.assert_array_equal(Recon._r46(fake(leak, obj, []), 0, leak), leak)


if __name__ == "__main__":
    unittest.main()
