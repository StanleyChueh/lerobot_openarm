import unittest
import numpy as np
from sfagen.render import _illum


class R48Illum(unittest.TestCase):
    def test_shadow_highlight_vs_objects(self):
        plate = np.full((4, 4, 3), 230, np.uint8); img = plate.copy()
        img[0, 0] = (0.85 * 238 - 8,) * 3          # soft shadow: uniform scale 0.85
        img[0, 1] = (1.2 * 168 - 8,) * 3            # plate holds a shadow the frame lacks
        img[1, 0] = 70                               # dark grey pan: ratio ~0.33
        img[1, 1] = (200, 120, 40)                   # coloured object
        p = np.full((4, 4, 3), 160, np.uint8); p[:] = plate; p[0, 1] = 160
        m = _illum(img, p, (0.75, 1.35, 0.05))
        self.assertTrue(m[0, 0]); self.assertTrue(m[0, 1]); self.assertFalse(m[1, 0]); self.assertFalse(m[1, 1])
        self.assertFalse(_illum(img, p, None).any())   # off by default


class R48bRelightFill(unittest.TestCase):
    def test_big_hole_takes_surrounding_ratio(self):
        import torch
        from sfagen.render import Renderer
        for fill, expect in ((False, 230.0), (True, 0.8 * 238 - 8)):
            R = object.__new__(Renderer); R.dev = "cpu"; R.cfg = {"plate_adapt": 10, "relight_fill": fill}
            R.plate = torch.full((200, 200, 3), 230.0); img = (R.plate + 8) * 0.8 - 8
            fg = torch.zeros((200, 200), dtype=torch.bool); fg[40:160, 40:160] = True    # 120-px hole >> sigma 10
            out = R.adapted_plate(img, fg)
            self.assertAlmostEqual(float(out[100, 100, 0]), expect, delta=1.0)


class R49ContactShadow(unittest.TestCase):
    def test_persistent_ring_not_passing_shadow(self):
        from types import SimpleNamespace
        from sfagen.render import Renderer
        T, H, W = 40, 120, 160; plate = np.full((H, W, 3), 230, np.uint8); F = np.repeat(plate[None], T, 0).copy()
        obj = np.zeros((H, W), np.uint8); obj[50:70, 50:70] = 1
        F[:, 46:74, 46:74] = (0.9 * 238 - 8); F[:, 50:70, 50:70] = (40, 90, 160)     # contact-shadow ring + coloured object
        F[:12, 40:60, 100:120] = (0.85 * 238 - 8)                                         # robot shadow passing in 30 % of frames
        masks = {"L": np.zeros((T, H, W), np.uint8), "obj0": np.repeat(obj[None], T, 0)}
        rec = SimpleNamespace(objects=[{"grasp_frame": 40}], masks=masks, F=F, plate=plate, lag=0.0, T=T, arms=["L"])
        R = object.__new__(Renderer); R.rec = rec; R.cfg = {"illum_invariant": [0.75, 1.35, 0.05], "contact_shadow": True}; R.cats = ["L", "obj0"]; R.K = 1
        S, jend = R.contact_shadow(0)
        self.assertTrue(S[47, 60] and S[72, 60]); self.assertFalse(S[50:70, 50:70].any()); self.assertFalse(S[40:60, 100:120].any())
        cat = np.full((H, W), -1); cat[obj > 0] = 1; out = R._add_shadows(5, cat.copy())
        self.assertEqual(out[47, 60], 1); self.assertEqual(R._add_shadows(39, cat.copy())[47, 60], -1)   # after the static period: unchanged


class R50PushPull(unittest.TestCase):
    def test_fill_matches_boundary(self):
        import torch
        from sfagen.render import _pushpull
        H, W = 64, 64; D = torch.zeros(1, H, W); D[0, :, :32] = -6.0; D[0, :, 32:] = 2.0   # left darker than right
        known = torch.ones(H, W, dtype=torch.bool); known[16:48, 16:48] = False
        f = _pushpull(D, known)
        self.assertTrue(torch.equal(f[:, known], D[:, known]))                       # known values exact
        self.assertLess(float(f[0, 32, 17]), -2.0); self.assertGreater(float(f[0, 32, 46]), -1.0)   # interior follows its own side
        self.assertTrue(bool((f[0, 16:48, 16:48] >= -6.01).all() and (f[0, 16:48, 16:48] <= 2.01).all()))


class R51Persist(unittest.TestCase):
    def test_weight_stays_full_to_end(self):
        from sfagen.workspace_plan import _w_src, time_map
        m = {"t_motion": 10, "t_approach": 30, "t_grasp": 60, "t_rejoin": 79}; t = np.arange(80)
        w0 = _w_src(m, t); w1 = _w_src({**m, "persist": True}, t)
        self.assertLess(w0[78], 1.0); self.assertTrue((w1[30:] == 1.0).all()); self.assertTrue(np.array_equal(w0[:71], w1[:71]))
        tau, _ = time_map({**m, "persist": True, "protected_windows": [[52, 72]]}, 80, 1.5)
        self.assertEqual(tau[-1], 79.0); self.assertTrue((np.diff(tau) > 0).all())


class R53bPrior(unittest.TestCase):
    def test_look_at_axes(self):
        from sfagen.camera_prior import look_at
        from sfagen.camera import Camera
        import pinocchio as pin
        c = np.array([0.2, 0.0, 1.4]); tgt = np.array([0.6, 0.1, 0.8]); R = look_at(c, tgt); q = pin.Quaternion(R)
        cam = Camera({"intrinsics": {"fx": 500, "fy": 500, "cx": 320, "cy": 240, "width": 640, "height": 480},
                      "extrinsics": {"position": c.tolist(), "quat_wxyz": [q.w, q.x, q.y, q.z]}})
        uv, z = cam.project(tgt[None]); self.assertTrue(np.allclose(uv[0], [320, 240], atol=1e-6) and z[0] > 0)   # target at the centre
        up, _ = cam.project((tgt + [0, 0, 0.05])[None]); self.assertLess(up[0, 1], 240)                           # world up = image up


class R54WristBundle(unittest.TestCase):
    def test_focal_recovered_with_known_motion(self):
        import pinocchio as pin
        from sfagen.wrist_calib import bundle, _cams, _project
        rng = np.random.default_rng(0); W, H, f = 640, 480, 600.0; X = np.eye(4)
        P = np.c_[rng.uniform(-0.3, 0.3, 80), rng.uniform(-0.2, 0.2, 80), rng.uniform(0.0, 0.1, 80)]   # table scene
        M = []
        for t in range(30):                                  # camera 0.5 m above, moving and tilting, looking down
            R = pin.exp3(np.array([np.pi + 0.3 * np.sin(t / 5), 0.25 * np.cos(t / 7), 0.4 * t / 30]))
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [0.15 * np.sin(t / 6), 0.1 * t / 30 - 0.05, 0.5 + 0.1 * np.cos(t / 4)]; M.append(T)
        M = np.array(M); trs = []
        for P_ in P:
            fi = np.arange(30); u, z = _project(_cams(M, X, np.zeros(6)), np.repeat(P_[None], 30, 0), f, W / 2, H / 2)
            ok = (z > 0) & (u[:, 0] > 0) & (u[:, 0] < W) & (u[:, 1] > 0) & (u[:, 1] < H)
            if ok.sum() >= 8:
                trs.append((fi[ok], u[ok] + rng.normal(0, 0.5, (ok.sum(), 2))))
        lf, d, med, _ = bundle([(M, trs)], X, float(np.log(450.0)), W, H)
        self.assertLess(abs(np.exp(lf) / f - 1), 0.01); self.assertLess(med, 1.5)


if __name__ == "__main__":
    unittest.main()


class TestR55bHoles(unittest.TestCase):
    def test_small_holes(self):
        from sfagen.render import _small_holes
        m = np.zeros((40, 40), bool); m[5:30, 5:30] = True; m[10:12, 10:12] = False; m[0:3, 35:40] = True
        h = _small_holes(m, 80)
        self.assertEqual(int(h.sum()), 4); self.assertTrue(h[10:12, 10:12].all())


class TestSetWristIntrinsics(unittest.TestCase):
    def test_apply(self):
        import importlib.util, pathlib
        sp = importlib.util.spec_from_file_location("swi", pathlib.Path(__file__).parents[1] / "tools" / "set_wrist_intrinsics.py")
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        model = {"c": {"intrinsics": {"fx": 554.0, "fy": 554.0, "cx": 320.0}}}
        out = m.apply({"c": {"best": {"convention": "ros", "fx": 713.3, "heldout_px": 3.6, "ok": False}}}, model)
        self.assertEqual(out["c"]["intrinsics"]["fy"], 713.3); self.assertFalse(out["c"]["intrinsics_source"]["r54_gate_pass"])
        with self.assertRaises(SystemExit):
            m.apply({"c": {"best": {"convention": "flip_x", "fx": 1.0, "heldout_px": 1, "ok": True}}}, model)


class TestDeriveRigs(unittest.TestCase):
    def test_pools(self):
        import importlib.util, pathlib, tempfile, json as js
        sp = importlib.util.spec_from_file_location("dr", pathlib.Path(__file__).parents[1] / "tools" / "derive_rigs.py")
        m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        with tempfile.TemporaryDirectory() as d:
            roots = []
            for i, (name, shape) in enumerate([("b", 480), ("a", 480), ("c", 240)]):
                r = pathlib.Path(d) / name; (r / "meta").mkdir(parents=True); roots.append(str(r))
                (r / "meta" / "info.json").write_text(js.dumps({"robot_type": "x", "features": {"cam": {"dtype": "video", "shape": [shape, 640, 3]}, "s": {"dtype": "float32"}}}))
            out = m.pools(roots, "sha", 1)
        self.assertEqual(out, [("rig0_pool0", ["a"]), ("rig0_pool1", ["b"]), ("rig1_pool0", ["c"])])
        with tempfile.TemporaryDirectory() as d:
            roots = []
            for name in "abcde":
                r = pathlib.Path(d) / name; (r / "meta").mkdir(parents=True); roots.append(str(r))
                (r / "meta" / "info.json").write_text(js.dumps({"robot_type": "x", "features": {}}))
            self.assertEqual(m.pools(roots, "sha", 2), [("rig0_pool0", ["a", "d"]), ("rig0_pool1", ["b", "e"]), ("rig0_pool2", ["c"])])


class TestFastPoolDeadWorker(unittest.TestCase):
    def test_killed_worker_raises(self):
        import multiprocessing as mp, os, signal
        from sfagen import fast
        p = fast.Pool.__new__(fast.Pool); cx = mp.get_context("spawn"); p.out = cx.Queue(); p.ins = [cx.Queue()]
        p.procs = [cx.Process(target=__import__("time").sleep, args=(60,), daemon=True)]; p.procs[0].start()
        os.kill(p.procs[0].pid, signal.SIGKILL); p.procs[0].join()
        with self.assertRaisesRegex(RuntimeError, "died without reporting"):
            p.get(poll=0.2)
