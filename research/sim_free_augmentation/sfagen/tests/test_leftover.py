import unittest
import numpy as np
from sfagen.leftover import frame_leftover


class TestLeftover(unittest.TestCase):
    def setUp(self):
        self.src = np.full((80, 120, 3), 235, np.uint8); self.src[20:40, 20:40] = (90, 90, 90)        # grey object on a white table
        self.cat = np.full((80, 120), -1); self.cat[20:40, 20:40] = 2                                 # object category (2 arms)
        self.mv = self.cat == 2; self.tmn = np.zeros((80, 120), bool); self.tmn[20:40, 80:100] = True   # moved 60 px right

    def test_object_left_behind_is_flagged(self):
        out = self.src.copy(); out[20:40, 80:100] = (90, 90, 90)                                        # ghost stays at the start
        r, _ = frame_leftover(self.src, out, self.cat, self.mv, self.tmn, 2)
        self.assertGreaterEqual(r["obj_px"], 300); self.assertEqual(r["arm_px"], 0)

    def test_clean_vacated_spot_passes(self):
        out = self.src.copy(); out[20:40, 20:40] = 235; out[20:40, 80:100] = (90, 90, 90)
        self.assertEqual(frame_leftover(self.src, out, self.cat, self.mv, self.tmn, 2)[0]["obj_px"], 0)

    def test_faint_ghost_is_flagged_but_table_coloured_mask_is_not(self):
        out = self.src.copy(); out[20:40, 20:40] = (120, 120, 120)                                      # half-faded copy
        self.assertGreater(frame_leftover(self.src, out, self.cat, self.mv, self.tmn, 2)[0]["obj_px"], 0)
        src = self.src.copy(); src[20:40, 20:40] = 232                                                  # mask spill on table
        self.assertEqual(frame_leftover(src, src.copy(), self.cat, self.mv, self.tmn, 2)[0]["obj_px"], 0)


if __name__ == "__main__":
    unittest.main()
