"""Speed work (2026-12-02): every replacement below must give the same result as the code it replaces."""
import collections, unittest
import numpy as np, torch
from sfagen import mesh
from sfagen.camera import Camera
from sfagen.lazy import select

CAM = Camera({"intrinsics": {"width": 64, "height": 48, "fx": 50, "fy": 50, "cx": 32, "cy": 24}, "extrinsics": {"position": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}})


def scene(seed, n=4000):
    g = torch.Generator().manual_seed(seed)
    P = torch.rand(n, 3, generator=g) * torch.tensor([2.0, 1.6, 2.0]) - torch.tensor([1.0, 0.8, -0.02])
    P[: n // 3, 2] = P[: n // 3, 2] * 0.01 + 0.6                       # a dense near layer: occlusion and ties
    return P, torch.randint(0, 7, (n,), generator=g)


class PooledSplat(unittest.TestCase):
    def test_min_depth_equals_offset_scatter(self):
        for seed in range(5):
            P, ids = scene(seed)
            a, _, _ = mesh._splat(P, ids, CAM, 2, "cpu")
            self.assertTrue(torch.equal(a, mesh._min_depth(P, CAM, 2, "cpu")))

    def test_prior_pass_same_depth_and_coverage(self):
        for seed in range(5):
            P, ids = scene(seed)
            dc, _, _ = mesh._splat(P, ids, CAM, 2, "cpu"); d0, l0, p0 = mesh._splat(P, ids, CAM, 1, "cpu", prior=dc)
            d1, l1, p1 = mesh._splat_prior(P, ids, CAM, 1, mesh._min_depth(P, CAM, 2, "cpu"), "cpu")
            self.assertTrue(torch.equal(d0, d1)); self.assertTrue(torch.equal(p0 >= 0, p1 >= 0))
            z = (P - torch.tensor(CAM.t, dtype=torch.float32)) @ torch.tensor(CAM.R, dtype=torch.float32)
            has = p1 >= 0; self.assertTrue(bool((z[p1[has], 2] == d1[has]).all()))   # the chosen point attains the depth


class NativeCounts(unittest.TestCase):
    def test_c_counts_equal_numpy(self):
        from sfagen._native import fitcore
        core = fitcore()
        if core is None:
            self.skipTest("no C compiler")
        rng = np.random.default_rng(0); H, W = 40, 50
        rc = np.stack(list(np.meshgrid(np.linspace(-0.4, 0.4, W), np.linspace(-0.3, 0.3, H))) + [np.ones((H, W))], -1).astype(np.float64)
        for _ in range(50):
            ob = rng.random((H, W)) < 0.3; uk = (rng.random((H, W)) < 0.4) & ~ob; dz = rng.uniform(0.2, 1.5, (H, W)).astype(np.float32)
            dz[rng.random((H, W)) < 0.2] = -np.inf
            Rm = np.linalg.qr(rng.normal(size=(3, 3)))[0]; Bm = np.linalg.qr(rng.normal(size=(3, 3)))[0]; o = rng.normal(size=3)
            lo, hi = -rng.uniform(0.01, 0.2, 3), rng.uniform(0.01, 0.2, 3); lo[2] = 0.0
            x0, x1, y0, y1 = 5, 45, 3, 35; m = (rng.random((y1 - y0, x1 - x0)) < 0.5).astype(np.uint8)
            mb = m > 0; amb = mb & uk[y0:y1, x0:x1]; vy, vx = np.nonzero(amb); vy = vy + y0; vx = vx + x0
            r = (rc[vy, vx] @ Rm.T) @ Bm
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (lo - o) / r, (hi - o) / r
                tn = np.nanmax(np.minimum(t1, t2), 1)
            want = [int((mb & ob[y0:y1, x0:x1]).sum()), int(mb.sum()), int(amb.sum()), int((dz[vy, vx] >= tn + 0.01).sum())]
            keep = [np.ascontiguousarray(a) for a in (ob.astype(np.uint8), uk.astype(np.uint8), dz, rc, Rm)]
            prm = np.concatenate([Bm.ravel(), o, lo, hi]).astype(np.float64); out = np.zeros(4, np.int64)
            core(m.ctypes.data, x0, x1, y0, y1, W, *[a.ctypes.data for a in keep], prm.ctypes.data, 0.01, out.ctypes.data)
            self.assertEqual(out.tolist(), want)


class LazySelection(unittest.TestCase):
    def test_lazy_equals_eager(self):
        rng = np.random.default_rng(3); step = .03
        for trial in range(20):
            src = {e: rng.uniform(0, 0.3, 2) for e in range(5)}; rows = []
            for e in src:
                for k in range(30):
                    p = src[e] + rng.uniform(-0.1, 0.1, 2)
                    rows.append({"source": e, "key": f"t{k:03d}", "shift_cm": float(100 * np.linalg.norm(p - src[e])), "pos": p.tolist(),
                                 "cell": tuple(int(v) for v in np.round(p / step)), "ok": bool(rng.random() < 0.5)})
            asked = collections.Counter()
            lazy = select([dict(r) for r in rows], src, 40, step, lambda r: (asked.update([1]), r["ok"])[1])
            eager = select([dict(r) for r in rows if r["ok"]], src, 40, step, lambda r: True)
            self.assertEqual([(r["source"], r["key"]) for r in lazy], [(r["source"], r["key"]) for r in eager])
            self.assertLessEqual(asked[1], len(rows))


class ContourDistance(unittest.TestCase):
    def test_distance_from_indices_equals_edt(self):
        from scipy.ndimage import distance_transform_edt
        from sfagen.calibrate import edge_distance
        rng = np.random.default_rng(0)
        for _ in range(10):
            edge = rng.random((120, 160)) < 0.01
            dist, (iy, ix) = distance_transform_edt(~edge, return_indices=True)
            ys, xs = np.nonzero(rng.random(edge.shape) < 0.2)
            self.assertTrue(np.array_equal(edge_distance(iy.astype(np.uint16), ix.astype(np.uint16), ys, xs), dist[ys, xs]))


if __name__ == "__main__":
    unittest.main()
