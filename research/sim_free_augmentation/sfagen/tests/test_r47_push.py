"""R47: the 3-DoF box pose (_pose3) recovers a turned box; detection needs both a pose change and a changed mask."""
import unittest
from types import SimpleNamespace
import cv2, numpy as np
from sfagen.recon import Recon
from test_r17_object_fit import look_at, box_px


def yawed(T, deg, dx=0.0):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); P = T.copy(); P[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ T[:3, :3]; P[0, 3] += dx; return P


class R47(unittest.TestCase):
    def setUp(self):
        self.cam = look_at(np.array([0.0, -0.6, 1.3]), [0.0, 0.0, 0.75]); self.T0 = np.eye(4); self.T0[2, 3] = 0.75; self.d = (0.14, 0.21, 0.12)
        self.r = SimpleNamespace(cam=self.cam, arms=["L"], objects=[{}], masks={"L": np.zeros((2, 480, 640), np.uint8)})

    def mask(self, P):
        m = np.zeros((480, 640), np.uint8); uv = box_px(self.cam, self.d, P)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1); return m > 0

    def test_pose3_recovers_a_turn(self):
        P, iou = Recon._pose3(self.r, self.T0, self.d, self.mask(yawed(self.T0, 15, 0.02)), 0, 0)
        self.assertGreater(iou, 0.95)
        self.assertAlmostEqual(float(np.degrees(np.arctan2(P[1, 0], P[0, 0]))), 15, delta=2)
        self.assertAlmostEqual(P[0, 3], 0.02, delta=0.005)

    def test_pose3_identity(self):
        P, iou = Recon._pose3(self.r, self.T0, self.d, self.mask(self.T0), 0, 0)
        self.assertGreater(iou, 0.97); self.assertLess(np.linalg.norm(P[:2, 3] - self.T0[:2, 3]), 0.003)

    def ecc_case(self, shift_m):
        rng = np.random.default_rng(0); img = np.full((480, 640, 3), 230, np.uint8)
        tex = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3)).astype(np.uint8), (0, 0), 3)   # textured object, plain table
        m0 = self.mask(self.T0); f0 = img.copy(); f0[m0] = tex[m0]
        P = self.T0.copy(); P[0, 3] += shift_m; m1 = self.mask(P)
        c = self.T0[:3, 3]; uv, _ = self.cam.project(np.array([c, c + [shift_m, 0, 0]])); dx = float(uv[1, 0] - uv[0, 0])
        tex1 = cv2.warpAffine(tex, np.float32([[1, 0, dx], [0, 1, 0]]), (640, 480)); f1 = img.copy(); f1[m1] = tex1[m1]
        r = SimpleNamespace(cam=self.cam, arms=["L"], objects=[{}], F=np.stack([f0, f1]), masks={"L": np.zeros((2, 480, 640), np.uint8), "obj0": np.stack([m0, m1]).astype(np.uint8)})
        return Recon._ecc_motion(r, 0, 1, m0, self.T0, self.d[2])

    def test_ecc_motion_shift(self):
        disp, gain = self.ecc_case(0.02)
        self.assertAlmostEqual(disp, 0.02, delta=0.004); self.assertGreater(gain, 0.1)

    def test_ecc_motion_static(self):
        disp, gain = self.ecc_case(0.0)
        self.assertLess(disp, 0.002); self.assertLess(gain, 0.05)


if __name__ == "__main__":
    unittest.main()
