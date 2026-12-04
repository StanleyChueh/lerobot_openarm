"""R16: pose + focal solver used by `calibrate --refine` with calibration.intrinsics: fit."""
import unittest
import numpy as np
from sfagen.camera import Camera
from sfagen.calibrate import _pnp_focal


def cam(f, pos, quat):
    return Camera({"intrinsics": {"width": 640, "height": 480, "fx": f, "fy": f, "cx": 320, "cy": 240}, "extrinsics": {"position": pos, "quat_wxyz": quat}})


class PnPFocal(unittest.TestCase):
    def test_recovers_focal_and_pose(self):
        rng = np.random.default_rng(0); q = [-0.223607, 0.67082, -0.67082, 0.223607]
        T = cam(717.284, [0.2, 0.032, 1.35], q)
        X = np.c_[rng.uniform(0.4, 1.0, 600), rng.uniform(-0.35, 0.35, 600), rng.uniform(0.75, 1.15, 600)]   # arm-like depth spread
        U, _ = T.project(X); U = U + rng.normal(0, 1.0, U.shape)
        C = cam(717.284 * 0.9, [0.25, 0.0, 1.30], q)                                                          # focal -10 %, 7 cm off
        for _ in range(5):
            _pnp_focal(X, U, C, 5.0)
        self.assertLess(abs(C.K[0, 0] / T.K[0, 0] - 1), 0.01)
        self.assertLess(np.linalg.norm(C.t - T.t), 0.01)


if __name__ == "__main__":
    unittest.main()
