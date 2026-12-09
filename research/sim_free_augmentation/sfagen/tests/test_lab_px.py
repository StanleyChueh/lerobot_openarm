import unittest, numpy as np, cv2
from sfagen.recon import _lab_px, colour_lab


class LabPx(unittest.TestCase):
    def test_same_as_full_image(self):   # S4l exactness
        rng = np.random.default_rng(0)
        for i in range(300):
            H, W = ((240, 320), (480, 640), (7, 5))[i % 3]
            img = rng.integers(0, 256, (H, W, 3), np.uint8); m = rng.random((H, W)) < rng.random()
            if not m.any():
                continue
            self.assertTrue(np.array_equal(_lab_px(img, m), cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[m]))
            self.assertTrue(np.array_equal(colour_lab(img, m), np.median(cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[m].astype(np.float32), axis=0)))


if __name__ == "__main__":
    unittest.main()
