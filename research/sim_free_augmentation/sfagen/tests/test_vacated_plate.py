"""R60: the vacated plate keeps scenery that stays and drops object parts the masks missed."""
import unittest
import numpy as np
from sfagen.vacated_plate import vacated_plate, geo_free_median


class FakeRec:
    """1 object; frames 0-9 it sits at x=0 (an unmasked 'cap' at pixel rows 2-3 moves with it), frames 10-19 it is 0.5 m away.
    A blue 'pad' (scenery, never masked) sits at rows 6-7 the whole demo."""
    H, W, T, lag, fw = 12, 12, 20, 0.0, None
    objects = [{"points": np.zeros((1, 3))}]

    def __init__(self):
        self.F = np.full((self.T, self.H, self.W, 3), 200, np.uint8)
        self.F[:10, 2:4, 4:8] = (255, 0, 0)          # cap, present only while the object sits at its start spot
        self.F[:, 6:8, 4:8] = (0, 0, 255)            # pad, always there
        self.masks = {"L": np.zeros((self.T, self.H, self.W), np.uint8), "obj0": np.zeros((self.T, self.H, self.W), np.uint8)}

    def obj_pose(self, k, t):
        P = np.eye(4); P[0, 3] = 0.0 if t < 10 else 0.5
        return P

    def robot_sil(self, t):
        return np.zeros((self.H, self.W), bool)

    def obj_sil(self, k, Tw, dil=1):
        return np.zeros((self.H, self.W), bool)       # silhouette far off-image after leaving


class TestVacatedPlate(unittest.TestCase):
    def test_scenery_stays_missed_part_goes(self):
        rec = FakeRec(); region = np.ones((rec.H, rec.W), bool)
        V, n = vacated_plate(rec, 0, [0], region, step=1, occ_dil=1, sil_dil=1)
        np.testing.assert_array_equal(V[2, 5], [200, 200, 200])   # cap gone: only after-leave frames count
        np.testing.assert_array_equal(V[6, 5], [0, 0, 255])       # pad kept
        self.assertEqual(n[2, 5], 10)

    def test_never_leaves_is_unobserved(self):
        rec = FakeRec(); rec.obj_pose = lambda k, t: np.eye(4)
        V, n = vacated_plate(rec, 0, [0], np.ones((rec.H, rec.W), bool), step=1, occ_dil=1, sil_dil=1)
        self.assertTrue(np.isnan(V).all()); self.assertEqual(n.max(), 0)

    def test_min_frac_drops_rarely_observed(self):
        rec = FakeRec(); rec.masks["L"][10:18, 2:4, 4:8] = 1           # cap spot hidden in 8 of the 10 after-leave frames
        V, _ = vacated_plate(rec, 0, [0], np.ones((rec.H, rec.W), bool), step=1, occ_dil=1, sil_dil=1, min_frac=0.25)
        self.assertTrue(np.isnan(V[2, 5]).all()); np.testing.assert_array_equal(V[6, 5], [0, 0, 255])


class TestGeoFreeMedian(unittest.TestCase):
    """R61: the demo's own free median excludes the URDF robot and object mesh silhouettes, so parts SAM missed never enter it."""
    def rec(self):
        rec = FakeRec()
        rec.F[:15, 9:11, 4:8] = 0                                    # unmasked gripper part, frames 0-14
        rec.robot_sil = lambda t: np.pad(np.ones((2, 4), bool), ((9, 1), (4, 4))) if t < 15 else np.zeros((12, 12), bool)
        rec.obj_sil = lambda k, Tw, dil=1: np.pad(np.ones((2, 4), bool), ((2, 8), (4, 4))) if Tw[0, 3] == 0 else np.zeros((12, 12), bool)
        return rec

    def test_robot_and_object_excluded_scenery_kept(self):
        rec = self.rec(); D = geo_free_median(rec, step=1, occ_dil=1, sil_dil=1)
        np.testing.assert_array_equal(D[9, 5], [200, 200, 200])     # gripper part gone (frames 15-19 only)
        np.testing.assert_array_equal(D[2, 5], [200, 200, 200])     # cap gone (object silhouette there until it leaves)
        np.testing.assert_array_equal(D[6, 5], [0, 0, 255])         # pad kept

    def test_object_never_leaves_is_nan(self):
        rec = self.rec(); rec.obj_pose = lambda k, t: np.eye(4)
        D = geo_free_median(rec, step=1, occ_dil=1, sil_dil=1)
        self.assertTrue(np.isnan(D[2, 5]).all()); np.testing.assert_array_equal(D[6, 5], [0, 0, 255])

    def test_rarely_free_pixel_is_nan(self):
        rec = self.rec(); rec.robot_sil = lambda t: np.pad(np.ones((2, 4), bool), ((9, 1), (4, 4))) if t < 17 else np.zeros((12, 12), bool)
        rec.F[:, 9:11, 4:8] = 0                                     # gripper there in all frames; silhouette misses it in 17-19
        D = geo_free_median(rec, step=1, occ_dil=1, sil_dil=1)      # 3 of 20 free frames < 25 %
        self.assertTrue(np.isnan(D[9, 5]).all()); np.testing.assert_array_equal(D[6, 5], [0, 0, 255])


if __name__ == "__main__":
    unittest.main()

