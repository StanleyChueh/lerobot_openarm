"""R17 object box fit (render-and-compare over the trajectory): a known box seen by one oblique static camera, lifted and moved
by a 'gripper' that also hides part of it; the fit must recover footprint, height and centre. A flat 'shadow' attached to the
frame-0 mask must not inflate the box when moving frames are used."""
import unittest
from pathlib import Path
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
from sfagen.camera import Camera
from sfagen import object_fit


def look_at(eye, target):
    f = np.array(target, float) - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); d = np.cross(f, r)
    q = Rot.from_matrix(np.stack([r, d, f]).T).as_quat()
    return Camera({"intrinsics": {"width": 640, "height": 480, "fx": 600, "fy": 600, "cx": 320, "cy": 240},
                   "extrinsics": {"position": list(eye), "quat_wxyz": [q[3], q[0], q[1], q[2]]}})


def box_px(cam, dims, W, M=np.eye(4)):
    ex, ey, h = dims; C = np.array([[a, b, c] for a in (-ex / 2, ex / 2) for b in (-ey / 2, ey / 2) for c in (0, h)]); X = M @ W
    uv, _ = cam.project(C @ X[:3, :3].T + X[:3, 3]); return uv


class FakeRec:
    def __init__(self, dims, T0, motion, cam, occlude=False, shadow=False, settle=None, leak=False, handle=None):
        self.cam, self.W, self.H, self.lag, self.z_table, self.arms = cam, 640, 480, 0.0, T0[2, 3], ["L"]
        self.T = len(motion); self.objects = [{"table": T0, "arm": "L", "grasp_frame": 10}]; self.M = motion
        self.masks = {"obj0": np.zeros((self.T, 480, 640), np.uint8), "L": np.zeros((self.T, 480, 640), np.uint8)}
        for j, M in enumerate(motion):
            W0 = T0 @ settle if (settle is not None and j >= 10) else T0      # the grasp moves the object in the gripper
            uv = box_px(cam, dims, W0, M); cv2.fillConvexPoly(self.masks["obj0"][j], cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            if handle is not None:                                  # R43: thin bar (length along +x) off the +x face, near the top
                Hb = W0.copy(); Hb[:3, 3] += W0[:3, :3] @ [dims[0] / 2 + handle / 2, 0, dims[2] - 0.012]
                uvh = box_px(cam, (handle, 0.008, 0.008), Hb, M); cv2.fillConvexPoly(self.masks["obj0"][j], cv2.convexHull(uvh.astype(np.float32)).astype(np.int32), 1)
            if shadow and j < 10:                                   # flat shadow on the table, next to the box, before the grasp
                S = T0.copy(); S[:3, 3] += T0[:3, :3] @ [dims[0], 0, 0]
                uv = box_px(cam, (dims[0] * 1.5, dims[1], 0.0), S); cv2.fillConvexPoly(self.masks["obj0"][j], cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            if leak and 10 <= j < 40:                                # carried-frame mask leaks onto the gripper / its shadow
                cc = uv.mean(0).astype(int); cv2.ellipse(self.masks["obj0"][j], (int(cc[0]) + 35, int(cc[1]) + 20), (45, 25), 30, 0, 360, 1, -1)
            if occlude and j >= 10:                                 # a 'gripper' covering the top of the object
                cc = uv.mean(0).astype(int); cv2.circle(self.masks["L"][j], (int(cc[0]), int(cc[1]) - 12), 16, 1, -1)
                self.masks["obj0"][j][self.masks["L"][j] > 0] = 0

    def tcp(self, arm, t):
        T = self.objects[0]["table"].copy(); T[2, 3] += 0.03; return T

    def obj_pose(self, k, t):
        return self.M[int(round(min(max(t, 0), self.T - 1)))] @ self.objects[0]["table"]


def motion(n=60):
    out = []
    for j in range(n):
        s = max(0.0, (j - 10) / (n - 10)); M = np.eye(4); M[:3, 3] = [-0.15 * s, -0.20 * s, 0.12 * min(1, 3 * s)]
        M[:3, :3] = Rot.from_euler("z", 0.3 * s).as_matrix(); out.append(M)
    return out


class Fit(unittest.TestCase):
    def setUp(self):
        self.cam = look_at(np.array([0.2, 0.0, 1.35]), [0.55, 0.0, 0.75])
        self.T0 = np.eye(4); self.T0[:3, :3] = Rot.from_euler("z", 0.3).as_matrix(); self.T0[:3, 3] = [0.55, 0.05, 0.75]

    def check(self, dims, **kw):
        rec = FakeRec(dims, self.T0, motion(), self.cam, **kw); T, d, info = object_fit.fit(rec, 0, np.ones(rec.T, bool))
        self.assertIsNotNone(T, info)
        self.assertLess(np.linalg.norm(T[:2, 3] - self.T0[:2, 3]), 0.006, (T[:2, 3], d, info))
        np.testing.assert_allclose(sorted(d[:2]), sorted(dims[:2]), atol=0.006, err_msg=str(info))
        self.assertAlmostEqual(d[2], dims[2], delta=0.006, msg=str(info))

    def test_cube(self):
        self.check((0.05, 0.05, 0.05))

    def test_tall_block(self):
        self.check((0.06, 0.06, 0.20))

    def test_flat_box_with_gripper_occlusion(self):
        self.check((0.12, 0.08, 0.04), occlude=True)

    def test_grasp_settling_shift(self):
        D = np.eye(4); D[:3, :3] = Rot.from_euler("z", 6, degrees=True).as_matrix(); D[:3, 3] = [0.01, -0.006, 0.0]
        self.check((0.06, 0.06, 0.20), settle=D)

    def test_leaky_carried_masks(self):
        self.check((0.05, 0.05, 0.05), leak=True)

    def test_shadow_in_frame0_does_not_inflate(self):
        self.check((0.05, 0.05, 0.05), shadow=True)

    def wrist(self, dims, n=4):
        """static object seen by a 'wrist' camera at close range from n poses around it (before the grasp)"""
        out = []
        for a in np.linspace(-0.9, 0.9, n):
            eye = self.T0[:3, 3] + [-0.25 * np.cos(a), 0.25 * np.sin(a), 0.22]; cam = look_at(eye, self.T0[:3, 3] + [0, 0, dims[2] / 2])
            m = np.zeros((480, 640), np.uint8); uv = box_px(cam, dims, self.T0)
            cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1); out.append((cam, m > 0, 0, 0.0))
        return out

    def test_wrist_views_give_height_the_body_camera_cannot_see(self):
        dims = (0.06, 0.06, 0.20); rec = FakeRec(dims, self.T0, motion(), self.cam); cut = 170
        rec.cam = rec.cam.copy(); rec.cam.K[1, 2] -= cut; rec.cam.H = rec.H = 480 - cut    # body image cropped at the top
        rec.masks = {n_: m_[:, cut:] for n_, m_ in rec.masks.items()}
        _, _, info0 = object_fit.fit(rec, 0, np.ones(rec.T, bool))
        self.assertFalse(info0["height_observed"], info0)              # the body camera alone never sees the top
        T, d, info = object_fit.fit(rec, 0, np.ones(rec.T, bool), wrist=self.wrist(dims))
        self.assertGreaterEqual(info["wrist_views"], 3, info); self.assertTrue(info["height_observed"], info)
        self.assertAlmostEqual(d[2], dims[2], delta=0.006, msg=str(info))
        np.testing.assert_allclose(sorted(d[:2]), sorted(dims[:2]), atol=0.006, err_msg=str(info))

    def test_native_loss_is_exact(self):
        """S4n: the C loss path (projection, hull, fill, occluder depth, robust sum) gives the same fit as the Python path"""
        D = np.eye(4); D[:3, :3] = Rot.from_euler("z", 6, degrees=True).as_matrix(); D[:3, 3] = [0.01, -0.006, 0.0]
        for dims, kw, wr in (((0.12, 0.08, 0.04), {"occlude": True}, False), ((0.06, 0.06, 0.20), {"settle": D}, False),
                             ((0.05, 0.05, 0.05), {}, True)):
            rec = FakeRec(dims, self.T0, motion(), self.cam, **kw); w = self.wrist(dims) if wr else None
            a = object_fit.fit(rec, 0, np.ones(rec.T, bool), {"native_loss": False, "procs": 1}, wrist=w)
            b = object_fit.fit(rec, 0, np.ones(rec.T, bool), {"native_loss": True, "procs": 1}, wrist=w)
            np.testing.assert_array_equal(a[0], b[0]); self.assertEqual(a[1], b[1]); self.assertEqual(repr(a[2]), repr(b[2]))

    def test_r40_enclosure_native_is_exact(self):
        """R40: with enclose_beta0 = 2 the C and Python loss paths still give the same fit"""
        rec = FakeRec((0.12, 0.08, 0.04), self.T0, motion(), self.cam, occlude=True)
        a = object_fit.fit(rec, 0, np.ones(rec.T, bool), {"native_loss": False, "procs": 1, "enclose_beta0": 2.0})
        b = object_fit.fit(rec, 0, np.ones(rec.T, bool), {"native_loss": True, "procs": 1, "enclose_beta0": 2.0})
        np.testing.assert_array_equal(a[0], b[0]); self.assertEqual(a[1], b[1]); self.assertEqual(repr(a[2]), repr(b[2]))

    def test_r41_contact_point_pulls_the_box(self):
        """R41: a contact centroid 4 cm beyond the true footprint ends inside the fitted footprint (and C == Python)"""
        dims = (0.08, 0.08, 0.04); rec = FakeRec(dims, self.T0, motion(), self.cam)
        p = (self.T0 @ np.array([0.08, 0.0, 0.02, 1.0]))[:3]
        a = object_fit.fit(rec, 0, np.ones(rec.T, bool), {"native_loss": False, "procs": 1, "contact_pts": [p.tolist()]})
        b = object_fit.fit(rec, 0, np.ones(rec.T, bool), {"native_loss": True, "procs": 1, "contact_pts": [p.tolist()]})
        np.testing.assert_array_equal(a[0], b[0]); self.assertEqual(a[1], b[1])
        q = (p - a[0][:3, 3]) @ a[0][:3, :3]
        self.assertLessEqual(abs(q[0]), a[1][0] / 2 + 0.005, (q, a[1])); self.assertLessEqual(abs(q[1]), a[1][1] / 2 + 0.005, (q, a[1]))

    def test_wrist_views_correct_a_wrong_table_plane(self):
        dims = (0.05, 0.05, 0.05); rec = FakeRec(dims, self.T0, motion(), self.cam); rec.z_table = self.T0[2, 3] - 0.015
        T, d, info = object_fit.fit(rec, 0, np.ones(rec.T, bool), wrist=self.wrist(dims))
        self.assertTrue(info["bottom_free"], info); self.assertAlmostEqual(T[2, 3], self.T0[2, 3], delta=0.004, msg=str(info))
        self.assertAlmostEqual(d[2], dims[2], delta=0.006, msg=str(info))
        self.assertLess(np.linalg.norm(T[:2, 3] - self.T0[:2, 3]), 0.006, (T[:2, 3], d, info))


class Appearance(unittest.TestCase):
    """R17 v3.2: the carried-frame / wrist mask gate (recon.looks_like)."""
    def test_shadow_patch_rejected_object_kept(self):
        from sfagen.recon import colour_lab, looks_like
        rng = np.random.default_rng(0)
        img = np.clip(np.full((240, 320, 3), 235.0) + rng.normal(0, 3, (240, 320, 3)), 0, 255).astype(np.uint8)   # white table
        img[60:110, 60:110] = (20, 200, 20)                             # green block at frame 0
        m0 = np.zeros((240, 320), bool); m0[60:110, 60:110] = True
        ref = colour_lab(img, m0)
        car = img.copy(); car[60:110, 60:110] = 235; car[100:150, 150:200] = (15, 150, 15)   # carried: block moved, darker
        car[160:200, 210:260] = (180, 180, 185)                         # grey shadow patch on the table
        blk = np.zeros_like(m0); blk[100:150, 150:200] = True
        sh = np.zeros_like(m0); sh[160:200, 210:260] = True
        self.assertTrue(looks_like(car, blk, ref))
        self.assertFalse(looks_like(car, sh, ref))
        self.assertIsNone(looks_like(car, np.zeros_like(m0), ref))

    def test_colour_score_prefers_whole_object_over_face_and_halo(self):
        """v3.4: wrist close-up of a block - darker side face + bright top face, a faint same-hue halo on the table; the
        whole block outranks its side face alone and the block + halo."""
        from sfagen.recon import colour_lab, colour_score
        img = np.full((240, 320, 3), 235, np.uint8)
        img[40:200, 60:260] = (245, 200, 200)                           # faint red tint on the table around the block
        img[60:100, 100:220] = (250, 30, 30)                            # top face (bright)
        img[100:180, 100:220] = (170, 15, 15)                           # side face (darker)
        side = np.zeros((240, 320), bool); side[100:180, 100:220] = True
        whole = side.copy(); whole[60:100, 100:220] = True
        halo = np.zeros_like(side); halo[40:200, 60:260] = True
        ref = colour_lab(img, side)                                     # frame-0 colour from the side face
        sc = {n: colour_score(img, m, ref) for n, m in (("side", side), ("whole", whole), ("halo", halo))}
        self.assertGreater(sc["whole"], sc["side"]); self.assertGreater(sc["whole"], sc["halo"])


class SupportPlanes(unittest.TestCase):
    """R17 v3.2/v3.8: Recon._support_planes: the scene plane (lowest summed loss) unless a box's own candidate is clearly better."""
    def test_sunk_box_moves_to_the_shared_plane_and_a_raised_box_keeps_its_own(self):
        from types import SimpleNamespace
        from sfagen.recon import Recon
        true_z = {"a": 0.741, "b": 0.741, "c": 0.80}          # c rests on something else (e.g. a plate)
        free_z = {"a": 0.726, "b": 0.741, "c": 0.80}          # a: free fit sank 1.5 cm
        objs = [{"name": n, "proxy": "box", "table": np.eye(4), "dims": [0.05] * 3} for n in "abc"]
        rec = SimpleNamespace(objects=objs, z_table=0.724, ctx=SimpleNamespace(cfg={"objects": {n: {"proxy": {}} for n in "abc"}}, work=Path("/nonexistent")),
                              info={"object_fit": {n: {"x_full": [0, 0, 0, .05, .05, .05, free_z[n]], "bottom_z": free_z[n], "bottom_free": True} for n in "abc"}, "objects": {}},
                              _mask0=lambda k: None)
        def fit_box(r, k, ok, cfg, mask0=None, wrist=None, x_init=None):
            self.assertGreater(cfg["wrist_min_views"], 100)    # bottom fixed at r.z_table
            n = objs[k]["name"]; T = np.eye(4); T[2, 3] = r.z_table
            return T, [0.05] * 3, {"loss": 0.05 + abs(r.z_table - true_z[n]), "x_full": [0, 0, 0, .05, .05, .05, r.z_table], "bottom_z": r.z_table}
        Recon._support_planes(rec, [0, 1, 2], {}, {}, {0: None, 1: None, 2: None}, fit_box)
        got = {o["name"]: rec.info["object_fit"][o["name"]]["support_plane"]["chosen"] for o in objs}
        self.assertAlmostEqual(got["a"], 0.741); self.assertAlmostEqual(got["b"], 0.741); self.assertAlmostEqual(got["c"], 0.80)
        self.assertAlmostEqual(rec.z_table, 0.724)                 # restored
        # v3.8: a box whose loss is flat across candidates (poorly observed) joins the scene's plane
        free_z2 = {"a": 0.741, "b": 0.741, "c": 0.722}; flat = {"a": 1.0, "b": 1.0, "c": 0.02}   # c prefers 0.722 only slightly
        rec.info = {"object_fit": {n: {"x_full": [0, 0, 0, .05, .05, .05, free_z2[n]], "bottom_z": free_z2[n], "bottom_free": True} for n in "abc"}, "objects": {}}
        def fit_box2(r, k, ok, cfg, mask0=None, wrist=None, x_init=None):
            n = objs[k]["name"]; T = np.eye(4); T[2, 3] = r.z_table
            return T, [0.05] * 3, {"loss": 0.05 + flat[n] * abs(r.z_table - free_z2[n]), "x_full": [0, 0, 0, .05, .05, .05, r.z_table], "bottom_z": r.z_table}
        Recon._support_planes(rec, [0, 1, 2], {}, {}, {0: None, 1: None, 2: None}, fit_box2)
        self.assertAlmostEqual(rec.info["object_fit"]["c"]["support_plane"]["chosen"], 0.741)
        self.assertNotIn(0.724, rec.info["object_fit"]["a"]["support_plane"]["fixed_losses"])   # table rule not a candidate

    def test_table_rule_is_the_fallback_without_free_bottoms(self):
        from types import SimpleNamespace
        from sfagen.recon import Recon
        objs = [{"name": "a", "proxy": "box", "table": np.eye(4), "dims": [0.05] * 3}]
        rec = SimpleNamespace(objects=objs, z_table=0.724, ctx=SimpleNamespace(cfg={"objects": {"a": {"proxy": {}}}}, work=Path("/nonexistent")),
                              info={"object_fit": {"a": {"x_full": [0, 0, 0, .05, .05, .05, 0.724], "bottom_z": 0.724, "bottom_free": False}}, "objects": {}},
                              _mask0=lambda k: None)
        fit_box = lambda r, k, ok, cfg, mask0=None, wrist=None, x_init=None: (np.eye(4), [0.05] * 3, {"loss": 0.1, "x_full": x_init, "bottom_z": r.z_table})  # noqa: E731
        Recon._support_planes(rec, [0], {}, {}, {0: None}, fit_box)
        self.assertEqual(list(rec.info["object_fit"]["a"]["support_plane"]["fixed_losses"]), [0.724])

    def test_rig_plane_is_always_a_candidate(self):
        """T1b: a box with a poorly observed bottom (flat loss) whose free fit sank must not set the scene plane alone: with
        the rig's table plane (work_dir/rig_plane.json) that plane is a candidate too, and a well-observed box picks it. The
        upstream table rule (rec.z_table) stays as it is and is restored."""
        import json, tempfile
        from types import SimpleNamespace
        from sfagen.recon import Recon
        objs = [{"name": n, "proxy": "box", "table": np.eye(4), "dims": [0.05] * 3} for n in "ab"]
        slope = {"a": 3.0, "b": 0.01}                     # a: no free bottom (= table rule); b: basket, flat loss, sank
        info = lambda: {"object_fit": {"a": {"x_full": [0, 0, 0, .05, .05, .05, 0.709], "bottom_z": 0.709, "bottom_free": False},  # noqa: E731
                                       "b": {"x_full": [0, 0, 0, .05, .05, .05, 0.696], "bottom_z": 0.696, "bottom_free": True}}, "objects": {}}
        with tempfile.TemporaryDirectory() as td:
            rec = SimpleNamespace(objects=objs, z_table=0.709, ctx=SimpleNamespace(cfg={"objects": {n: {"proxy": {}} for n in "ab"}}, work=Path(td)),
                                  info=info(), _mask0=lambda k: None)
            def fit_box(r, k, ok, cfg, mask0=None, wrist=None, x_init=None):
                n = objs[k]["name"]; T = np.eye(4); T[2, 3] = r.z_table
                return T, [0.05] * 3, {"loss": 0.05 + slope[n] * abs(r.z_table - 0.739), "x_full": [0, 0, 0, .05, .05, .05, r.z_table], "bottom_z": r.z_table}
            Recon._support_planes(rec, [0, 1], {}, {}, {0: None, 1: None}, fit_box)
            self.assertEqual(list(rec.info["object_fit"]["a"]["support_plane"]["fixed_losses"]), [0.696])   # no rig plane: unchanged
            (Path(td) / "rig_plane.json").write_text(json.dumps({"z": 0.739}))
            rec.info = info(); Recon._support_planes(rec, [0, 1], {}, {}, {0: None, 1: None}, fit_box)
            self.assertEqual(sorted(rec.info["object_fit"]["a"]["support_plane"]["fixed_losses"]), [0.696, 0.739])
            self.assertAlmostEqual(rec.info["object_fit"]["b"]["support_plane"]["chosen"], 0.739)
            self.assertAlmostEqual(rec.z_table, 0.709)                  # upstream table rule restored

    def test_physical_support(self):
        """R19 (object_fit.support = physical): a box whose views prefer floating (a: insole-like mask, best loss 5 cm up)
        or sinking (b) rests on the rig table; a box observed on top of another (c on d) keeps that top; a rig plane above
        the lowest arm point + 3 cm (another table height) is not used; flag off = v3.8 choice."""
        import json, tempfile
        from types import SimpleNamespace
        from sfagen.recon import Recon
        xy = {"a": (0, 0), "b": (0.3, 0), "c": (0, 0.3), "d": (0, 0.3)}
        best = {"a": 0.79, "b": 0.70, "c": 0.789, "d": 0.739}           # where each box's views put it (lowest loss)
        objs = [{"name": n, "proxy": "box", "table": np.eye(4), "dims": [0.05] * 3} for n in "abcd"]
        info = lambda: {"object_fit": {n: {"x_full": [*xy[n], 0, .05, .05, .05, best[n]], "bottom_z": best[n], "bottom_free": True} for n in "abcd"}, "objects": {}}  # noqa: E731

        def fit_box(r, k, ok, cfg, mask0=None, wrist=None, x_init=None):
            n = objs[k]["name"]; T = np.eye(4); T[:2, 3] = xy[n]; T[2, 3] = r.z_table
            return T, [0.05] * 3, {"loss": 0.05 + abs(r.z_table - best[n]), "x_full": [*xy[n], 0, .05, .05, .05, r.z_table], "bottom_z": r.z_table}
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "rig_plane.json").write_text(json.dumps({"z": 0.739})); (Path(td) / "lowest_arm.json").write_text(json.dumps({"z": 0.745}))
            rec = SimpleNamespace(objects=objs, z_table=0.744, ctx=SimpleNamespace(cfg={"objects": {n: {"proxy": {}} for n in "abcd"}}, work=Path(td)),
                                  info=info(), _mask0=lambda k: None)

            def run(ofc):
                rec.info = info(); Recon._support_planes(rec, [0, 1, 2, 3], ofc, {}, {k: None for k in range(4)}, fit_box)
                return {n: rec.info["object_fit"][n]["support_plane"]["chosen"] for n in "abcd"}
            got = run({"support": "physical"})
            self.assertAlmostEqual(got["a"], 0.739); self.assertAlmostEqual(got["b"], 0.739)
            self.assertAlmostEqual(got["c"], 0.789); self.assertAlmostEqual(got["d"], 0.739)
            self.assertAlmostEqual(run({})["a"], 0.79)                  # flag off: v3.8 (own candidate clearly better)
            (Path(td) / "lowest_arm.json").write_text(json.dumps({"z": 0.64}))   # rig plane 10 cm above this task's table
            self.assertAlmostEqual(run({"support": "physical"})["a"], 0.79)
            self.assertFalse(rec.info["rig_support"]["valid"])


class CloseRangeSplat(unittest.TestCase):
    """v3.3: a surface 9 cm from a wrist-like camera (3 mm sampling -> ~20 px apart) renders as dots; with
    Geometry.near_points (dense resampling of the near triangles) it is solid without bleeding past its outline; a far
    surface gets no extra points, so far views are unchanged."""
    def setUp(self):
        import torch
        from sfagen import mesh
        self.torch, self.mesh = torch, mesh; rng = np.random.default_rng(0)
        V = np.array([[-0.02, -0.02, 0], [0.02, -0.02, 0], [0.02, 0.02, 0], [-0.02, -0.02, 0], [0.02, 0.02, 0], [-0.02, 0.02, 0]], float)
        G = mesh.Geometry.__new__(mesh.Geometry); G.dev, G.spacing = "cpu", 0.003
        G._tri = (torch.tensor(V.reshape(-1, 3, 3), dtype=torch.float32), torch.zeros(2, dtype=torch.long))
        G.local = torch.tensor(mesh.sample_mesh(V, 0.003, rng), dtype=torch.float32); G.gid = torch.zeros(len(G.local), dtype=torch.long); self.G = G

    def render(self, dist, dense):
        cam = look_at(np.array([0, -0.3 * dist, dist]), [0, 0, 0]); Ms = np.eye(4)[None]; P, ids = self.G.world(Ms), self.G.gid
        Pn, gn = self.G.near_points(Ms, cam)
        if dense:
            P, ids = self.torch.cat([P, Pn]), self.torch.cat([ids, gn])
        d = self.mesh.splat(P, ids, cam, dev="cpu")[0].numpy()
        m = np.zeros((480, 640), np.uint8); sq = np.array([[-0.02, -0.02, 0], [0.02, -0.02, 0], [0.02, 0.02, 0], [-0.02, 0.02, 0]])
        cv2.fillConvexPoly(m, cv2.convexHull(cam.project(sq)[0].astype(np.float32)).astype(np.int32), 1)
        return len(Pn), (np.isfinite(d) & (m > 0)).sum() / m.sum(), np.isfinite(d).sum() / m.sum()

    def test_close_surface_is_solid_far_surface_unchanged(self):
        _, c0, _ = self.render(0.09, False); n1, c1, over = self.render(0.09, True)
        self.assertLess(c0, 0.6); self.assertGreater(n1, 0); self.assertGreater(c1, 0.98); self.assertLess(over, 1.08)
        n_far, _, _ = self.render(1.2, True); self.assertEqual(n_far, 0)


class ToolPoseAlign(unittest.TestCase):
    """v3.6: measured tool poses in another world frame and with another tool-frame convention are mapped onto the FK tool
    frame (W, Y recovered), and the per-frame correction keeps the real tracking error (here a 2 cm lag on some frames)."""
    def test_recovers_world_and_tool_offsets(self):
        rng = np.random.default_rng(0); n = 120
        T = lambda R, t: np.r_[np.c_[R, t], [[0, 0, 0, 1.0]]]  # noqa: E731
        W = T(Rot.from_euler("z", -90, degrees=True).as_matrix(), [0.65, 0.0, -0.001])
        Y = {a: T(Rot.from_euler("xyz", [90, 0, -90 if a == "L" else 120], degrees=True).as_matrix(), rng.normal(0, 0.01, 3)) for a in "LR"}   # other axis convention
        F = {a: np.array([T(Rot.from_rotvec(rng.normal(0, 0.8, 3)).as_matrix(), rng.normal(0, 0.2, 3) + [0.4, 0.2 * (a == "L"), 0.9]) for _ in range(n)]) for a in "LR"}
        lag = {a: np.array([T(np.eye(3), [0.02, 0, 0] if 40 <= t < 50 else [0, 0, 0]) for t in range(n)]) for a in "LR"}   # true hand vs FK
        Em = {a: np.linalg.inv(W) @ lag[a] @ F[a] @ np.linalg.inv(Y[a]) for a in "LR"}
        from sfagen.recon import align_tool_poses
        Wf, Yf = align_tool_poses(F, Em)
        self.assertLess(np.abs(Wf[:3, :3] - W[:3, :3]).max(), 0.01); self.assertLess(np.linalg.norm(Wf[:3, 3] - W[:3, 3]), 0.004)
        for a in "LR":
            D = Wf @ Em[a] @ Yf[a] @ np.linalg.inv(F[a])           # correction applied to the FK hand
            err = np.linalg.norm(D[:, :3, 3] - lag[a][:, :3, 3], axis=1)
            self.assertLess(err.max(), 0.004)                         # lag frames corrected, others ~identity


class IlluminationChange(unittest.TestCase):
    """v3.7: frame-0 change detection ignores brightness-only changes (block shadow; the arm's shadow in the later frames)
    but keeps coloured and very dark objects."""
    def test_shadow_both_ways_vs_objects(self):
        from sfagen.recon import illumination_change
        bg = np.full((4, 6, 3), (200, 200, 210), np.uint8); img = bg.copy()
        img[0, :] = (bg[0, :] * 0.6).astype(np.uint8)          # cast shadow in frame 0
        bg2 = bg.copy(); bg2[1, :] = (bg[1, :] * 0.7).astype(np.uint8)   # arm shadow in the later reference
        img[2, :] = (40, 200, 40)                                # green cube
        img[3, :] = (10, 10, 12)                                 # black object
        m = illumination_change(img, bg2)
        self.assertTrue(m[0].all()); self.assertTrue(m[1].all()); self.assertFalse(m[2].any()); self.assertFalse(m[3].any())



class CarriedObjectToolFix(unittest.TestCase):
    """A measured-pose correction (R17 v3.6) must move carried objects in the planner/renderer too: FK tool @ _attach on the
    source joints reproduces the corrected tool @ X; without measured poses the attachment is unchanged."""
    def test_attach_uses_tool_frame_correction(self):
        from types import SimpleNamespace
        from sfagen.plan import _attach
        F = np.eye(4); F[:3, :3] = Rot.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix(); F[:3, 3] = [0.4, 0.1, 0.9]
        D = np.eye(4); D[:3, :3] = Rot.from_euler("z", 1.5, degrees=True).as_matrix(); D[:3, 3] = [0.004, -0.003, 0.006]
        X = np.eye(4); X[:3, 3] = [0, 0, 0.05]; o = {"holder": [("table", 0, 5), ("L", 5, 10), ("placed", 10, 12)], "X": [X]}
        C = np.linalg.inv(F) @ D @ F
        rec = SimpleNamespace(arms=["L"], tool_local=lambda s, t: C)
        np.testing.assert_allclose(F @ _attach(o, rec, "L", 7), D @ F @ X, atol=1e-12)
        rec0 = SimpleNamespace(arms=["L"], tool_local=lambda s, t: np.eye(4))
        np.testing.assert_array_equal(_attach(o, rec0, "L", 7), X)


if __name__ == "__main__":
    unittest.main()

    def r43(self, rec, base_cfg):
        """R43 as Recon._enclose_refit calls it: from the plain fit, height fixed, Tversky beta 20 on all views, yaw starts"""
        T, d, inf = object_fit.fit(rec, 0, np.ones(rec.T, bool), base_cfg)
        rec.z_table = T[2, 3]
        x0 = [T[0, 3], T[1, 3], float(np.arctan2(T[1, 0], T[0, 0])), d[0], d[1], d[2], T[2, 3]]
        cfg = {**base_cfg, "fixed_height_m": d[2], "warm_only": True, "settle_best_only": True, "enclose_all": True, "enclose_beta0": 20.0, "yaw_sweep_deg": 15.0}
        return (T, d), object_fit.fit(rec, 0, np.ones(rec.T, bool), cfg, x_init=x0)

    def test_r43_enclosure_takes_in_a_thin_handle(self):
        """R43: the IoU fit trims a 5 cm x 8 mm handle that is in every mask; the enclosure refit holds it (and C == Python)"""
        dims, hl = (0.08, 0.08, 0.06), 0.05
        (Tp, dp), b = self.r43(FakeRec(dims, self.T0, motion(), self.cam, handle=hl), {"native_loss": True, "procs": 1})
        _, a = self.r43(FakeRec(dims, self.T0, motion(), self.cam, handle=hl), {"native_loss": False, "procs": 1})
        np.testing.assert_array_equal(a[0], b[0]); self.assertEqual(a[1], b[1])
        tip = (self.T0 @ np.array([dims[0] / 2 + hl, 0.0, dims[2] - 0.012, 1.0]))[:3]
        gap = lambda T, d: max(abs(((tip - T[:3, 3]) @ T[:3, :3])[0]) - d[0] / 2, abs(((tip - T[:3, 3]) @ T[:3, :3])[1]) - d[1] / 2)
        self.assertGreater(gap(Tp, dp), 0.015, (dp,))                  # the plain fit leaves the handle tip out
        self.assertLessEqual(gap(b[0], b[1]), 0.008, (b[1],))          # R43 holds it (within the bar's half width)
        self.assertAlmostEqual(b[1][2], dp[2], places=9)                # height is kept

    def test_r43_leaves_a_plain_box_alone(self):
        """R43 control: on a block whose masks are exactly its box, the dims move by <= 3 mm"""
        (Tp, dp), b = self.r43(FakeRec((0.05, 0.05, 0.05), self.T0, motion(), self.cam), {"procs": 1})
        np.testing.assert_allclose(sorted(b[1][:2]), sorted(dp[:2]), atol=0.003, err_msg=str(b[1]))

