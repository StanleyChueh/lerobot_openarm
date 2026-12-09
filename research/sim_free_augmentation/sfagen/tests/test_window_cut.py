import unittest
import numpy as np, cv2
from sfagen.recon import Recon


class WindowCut(unittest.TestCase):
    def test_cut_and_inside(self):
        far = np.zeros((240, 320), np.uint8); cv2.circle(far, (160, 120), 100, 1, -1)
        table = far > 0                                    # the whole disc = background cut by the window
        o8 = np.zeros((240, 320), np.uint8); cv2.circle(o8, (160, 120), 30, 1, -1); obj = o8 > 0
        self.assertTrue(Recon._window_cut(table, far > 0))
        self.assertFalse(Recon._window_cut(obj, far > 0))


class PressSignature(unittest.TestCase):
    def rec(self, z):
        r = Recon.__new__(Recon); r.T = len(z); r.ev = {"L": {"closes": [10], "opens": [len(z) - 5]}}
        def tcp(arm, t):
            T = np.eye(4); T[2, 3] = z[int(t)]; return T
        r.tcp = tcp; return r

    def test_press_vs_grasp(self):
        n = 120; z = np.full(n, 0.20)
        press = z.copy(); press[10:40] = np.linspace(0.20, 0.15, 30); press[40:] = 0.15 + np.linspace(0, 0.1, n - 40)
        grasp = z.copy(); grasp[10:] = 0.10 + np.linspace(0, 0.1, n - 10)     # lowest at the close, then lifted
        self.assertTrue(self.rec(press)._press_signature("L", 10))
        self.assertFalse(self.rec(grasp)._press_signature("L", 10))
        small = z.copy(); small[10:40] = np.linspace(0.20, 0.19, 30); small[40:] = 0.19
        self.assertFalse(self.rec(small)._press_signature("L", 10))      # 1 cm: below the 2 cm drop


if __name__ == "__main__":
    unittest.main()
