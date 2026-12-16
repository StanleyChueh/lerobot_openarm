"""Exact depth ties in the splat z-buffer must pick the same point every call (lowest point index), on every GPU.
Before the fix `out[pix] = jj` with duplicate indices kept an arbitrary tied write (87 distinct outputs in 300 calls)."""
import os, sys, types, unittest
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sfagen import mesh


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TieDeterminism(unittest.TestCase):
    def setUp(self):
        self.cam = types.SimpleNamespace(H=48, W=64, R=np.eye(3), t=np.zeros(3), K=np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]]))
        g = torch.Generator().manual_seed(0)
        base = torch.rand(400, 3, generator=g) * torch.tensor([0.6, 0.4, 0.0]) - torch.tensor([0.3, 0.2, 0.0]); base[:, 2] = 1.0
        self.P = base.repeat(8, 1)                   # every point 8x -> exact ties at the same pixel and depth
        self.ids = torch.arange(len(self.P)) % 5

    def test_same_output_and_lowest_index(self):
        for dev in [f"cuda:{i}" for i in range(torch.cuda.device_count())]:
            P, ids = self.P.to(dev), self.ids.to(dev); prior = mesh._min_depth(P, self.cam, 2, dev)
            outs = [mesh._splat_prior(P, ids, self.cam, 1, prior, dev) for _ in range(50)]
            for d, l, p in outs[1:]:
                self.assertTrue(torch.equal(p, outs[0][2]) and torch.equal(l, outs[0][1]) and torch.equal(d, outs[0][0]))
            pt = outs[0][2]; got = pt[pt >= 0]
            self.assertTrue(bool((got < 400).all()), "a tie did not take the lowest point index")
            outs2 = [mesh._splat(P, ids, self.cam, 1, dev)[2] for _ in range(20)]
            self.assertTrue(all(torch.equal(o, outs2[0]) for o in outs2))
            self.assertTrue(bool((outs2[0][outs2[0] >= 0] < 400).all()))


if __name__ == "__main__":
    unittest.main()
