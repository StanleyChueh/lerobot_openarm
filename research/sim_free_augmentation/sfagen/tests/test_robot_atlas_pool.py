import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from sfagen.render import Renderer


class TestRobotAtlasPool(unittest.TestCase):
    def test_fills_only_unseen_robot_points(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.array([[1, 1, 1], [np.nan] * 3, [np.nan] * 3, [9, 9, 9]], np.float32); b = a.copy(); b[1] = 5; b[2] = np.nan
            for i, x in enumerate((b, b, a)):
                np.save(Path(d) / f"{i}.npy", x)
            me = SimpleNamespace(cfg={"robot_atlas_pool": [str(p) for p in sorted(Path(d).glob("*.npy"))]}, G=SimpleNamespace(local=np.zeros((3, 3))), dev="cpu", _rpool=None)
            own = torch.tensor([[2, 2, 2], [np.nan] * 3, [np.nan] * 3, [np.nan] * 3], dtype=torch.float32)
            out = Renderer._pool_fill(me, own)
        self.assertEqual(out[0, 0].item(), 2)              # own colour kept
        self.assertEqual(out[1, 0].item(), 5)              # unseen robot point from the other demos' median
        self.assertTrue(torch.isnan(out[2, 0]))            # never seen anywhere stays NaN
        self.assertTrue(torch.isnan(out[3, 0]))            # non-robot entries (past len(G.local)) untouched
        self.assertTrue(torch.isnan(own[1, 0]))            # input not modified

    def test_off_by_default(self):
        A = torch.zeros((2, 3)); me = SimpleNamespace(cfg={})
        self.assertIs(Renderer._pool_fill(me, A), A)


if __name__ == "__main__":
    unittest.main()


class TestRenderCfg(unittest.TestCase):
    def test_pool_true_lists_other_saved_banks(self):
        from sfagen.render_stage import render_cfg
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "robot_atlas").mkdir()
            for e in (1, 2):
                np.save(Path(d) / "robot_atlas" / f"ep{e}.npy", np.zeros((1, 3)))
            ctx = SimpleNamespace(cfg={"render": {"robot_atlas_pool": True, "tm_erode": 21}}, cache_dir=Path(d), episodes=lambda: [1, 2, 3])
            cfg = render_cfg(ctx, SimpleNamespace(e=1))
            self.assertEqual([Path(p).name for p in cfg["robot_atlas_pool"]], ["ep2.npy"])   # own and unsaved (3) excluded
            self.assertIs(ctx.cfg["render"]["robot_atlas_pool"], True)                         # config not mutated
            self.assertNotIn("robot_atlas_pool", render_cfg(SimpleNamespace(cfg={"render": {}}), SimpleNamespace(e=1)))
