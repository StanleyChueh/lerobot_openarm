"""R16 `calibrate --tracks`: KLT tracks follow a moving patch; the track cost is ~0 at the true camera and larger at a wrong one."""
import unittest
import numpy as np
from scipy.spatial import cKDTree
from sfagen.camera import Camera
from sfagen.track_calib import TrackCost, tracks


def cam(pos, f=600.0):
    return Camera({"intrinsics": {"width": 640, "height": 480, "fx": f, "fy": f, "cx": 320, "cy": 240},
                   "extrinsics": {"position": pos, "quat_wxyz": [0.0, 1.0, 0.0, 0.0]}})   # looking down -z


class Tracks(unittest.TestCase):
    def test_klt_follows_moving_texture(self):
        rng = np.random.default_rng(0); tex = (rng.random((60, 60, 3)) * 255).astype(np.uint8); F = np.full((30, 240, 320, 3), 200, np.uint8)
        for t in range(30):
            F[t, 80:140, 40 + 3 * t:100 + 3 * t] = tex
        tr = tracks(F, step=8, horizon=24, min_len=8)
        self.assertGreater(len(tr), 10)
        d = np.median([(uv[-1, 0] - uv[0, 0]) / (fr[-1] - fr[0]) for fr, uv in tr])
        self.assertAlmostEqual(d, 3.0, delta=0.3)                      # 3 px / frame to the right


class Cost(unittest.TestCase):
    def test_truth_scores_best(self):
        rng = np.random.default_rng(1); T = cam([0.5, 0.0, 1.2]); L = 20
        surf = rng.uniform(-0.04, 0.04, (400, 3)); surf[:, 2] = 0.0                     # a flat 8 cm plate = the part's surface
        Ms = []
        for t in range(L):                                                             # part moves and turns under the camera
            M = np.eye(4); a = 0.05 * t; M[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
            M[:3, 3] = [0.4 + 0.01 * t, -0.1 + 0.01 * t, 0.8 + 0.004 * t]; Ms.append(M)
        Ms = np.stack(Ms); P = surf[rng.choice(len(surf), 60, replace=False)]
        C = TrackCost.__new__(TrackCost); C.reach = 0.3; C.px_per_m = 200.0; C.trees = [cKDTree(surf)]; C.n = len(P)
        C.M = np.repeat(Ms[None, :, None], len(P), 0); C.w = np.ones((len(P), L))
        C.U = np.stack([T.project((Ms[:, :3, :3] @ p) + Ms[:, :3, 3])[0] for p in P])
        good = C.residuals(T.R, T.t, T.K); W = cam([0.53, 0.02, 1.2]); bad = C.residuals(W.R, W.t, W.K)
        self.assertLess(np.median(good), 0.5)
        self.assertGreater(np.median(bad), 3 * max(np.median(good), 0.2))


if __name__ == "__main__":
    unittest.main()
