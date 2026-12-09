"""S4i: the cropped / cached robust_masks equals the full-image version on random scenes."""
import types, unittest, numpy as np, torch
from sfagen.render import Renderer


def fake(seed, grow):
    r = np.random.default_rng(seed); H, W = 120, 160
    F = r.integers(0, 255, (2, H, W, 3), dtype=np.uint8); plate = F[0].copy()
    for _ in range(4):   # foreground blobs on frame 1
        y, x = r.integers(0, H - 12), r.integers(0, W - 12); plate[y:y + 12, x:x + 12] = r.integers(0, 255, 3)
    F[1] = plate; y, x = r.integers(20, 80), r.integers(20, 110); F[1][y:y + 20, x:x + 30][r.random((20, 30)) < 0.6] = 0   # local differences -> cropped box
    masks = {n: np.stack([np.zeros((H, W), np.uint8), (r.random((H, W)) < 0.02).astype(np.uint8)]) for n in ("L", "R", "obj0", "obj1")}
    rec = types.SimpleNamespace(F=F, plate=plate, masks=masks, arms=["L", "R"], ctx=types.SimpleNamespace(cfg={}))
    R = Renderer.__new__(Renderer)
    R.__dict__.update(rec=rec, H=H, W=W, cats=["L", "R", "obj0", "obj1"], cat_of=np.array([0, 1, 2, 3]), cfg={"object_mask_grow": grow})
    lab = torch.tensor(np.where(r.random((H, W)) < 0.1, r.integers(0, 4, (H, W)), -1))
    return R, lab


class RobustMasksCrop(unittest.TestCase):
    def test_equal_full(self):
        for seed in range(20):
            for grow in (None, 6, 60):
                R, lab = fake(seed, grow)
                self.assertTrue(np.array_equal(R.robust_masks(1, lab), R._robust_masks_full(1, lab)), (seed, grow))


if __name__ == "__main__":
    unittest.main()
