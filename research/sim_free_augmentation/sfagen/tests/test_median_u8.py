import unittest, numpy as np
from sfagen.recon import _median_u8


class MedianU8(unittest.TestCase):
    def test_equals_numpy_median(self):
        rng = np.random.default_rng(0)
        for n in list(range(1, 12)) + list(rng.integers(1, 200000, 60)):
            for hi in (2, 7, 256):
                x = rng.integers(0, hi, (int(n), 3), dtype=np.uint8)
                a, b = _median_u8(x), np.median(x.astype(np.float32), axis=0)
                self.assertEqual(a.dtype, b.dtype); self.assertTrue(np.array_equal(a, b), (n, hi, a, b))


if __name__ == "__main__":
    unittest.main()
