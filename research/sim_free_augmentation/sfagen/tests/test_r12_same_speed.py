"""R12: same speed as the source, longer episodes allowed; robot-pair certificate with source-derived margins."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from sfagen.checks import speed_ratios
from sfagen.robot import Robot
from sfagen.swept import SweptClearance


def line_robot():
    """TCP x position = state column 0 (metres)."""
    def tcp(S, arm):
        T = np.tile(np.eye(4), (len(S), 1, 1)); T[:, 0, 3] = S[:, 0]; return T
    return SimpleNamespace(tcp_from_state=tcp)


class SpeedTests(unittest.TestCase):
    def setUp(self):
        self.r = line_robot(); self.src = np.linspace(0, 1, 11)[:, None]  # 0.1 m per frame for 10 frames

    def ratios(self, S, tau):
        return speed_ratios(self.r, 1.0, S, self.src, np.ones(len(S), bool), ["arm"], tau)

    def test_longer_path_at_source_speed_is_one(self):
        S = np.linspace(0, 2, 21)[:, None]; tau = np.linspace(0, 10, 21)  # twice the distance in twice the frames
        pk, mn = self.ratios(S, tau)
        self.assertAlmostEqual(pk[0], 1.0, places=6); self.assertAlmostEqual(mn[0], 1.0, places=6)

    def test_slow_motion_is_below_one(self):
        S = np.linspace(0, 1, 21)[:, None]; tau = np.linspace(0, 10, 21)  # same distance stretched over twice the frames
        pk, mn = self.ratios(S, tau)
        self.assertAlmostEqual(mn[0], 0.5, places=6); self.assertAlmostEqual(pk[0], 0.5, places=6)

    def test_speed_up_is_above_one(self):
        S = np.linspace(0, 2, 11)[:, None]  # twice the distance in the source's frame count
        pk, mn = self.ratios(S, None)
        self.assertAlmostEqual(pk[0], 2.0, places=6); self.assertAlmostEqual(mn[0], 2.0, places=6)


class RobotPairsOnlyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        urdf = Path(tmp.name) / "t.urdf"; sphere = '<collision><geometry><sphere radius=".01"/></geometry></collision>'
        urdf.write_text('<robot name="s"><link name="body">' + sphere + '</link><link name="shoulder"/><joint name="fixed" type="fixed">'
                        '<parent link="body"/><child link="shoulder"/></joint><link name="tip">' + sphere + '</link><joint name="slide" '
                        'type="prismatic"><parent link="shoulder"/><child link="tip"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" '
                        'effort="1" velocity="1"/></joint></robot>')
        self.r = Robot(dict(urdf=str(urdf), arms={"arm": dict(joints=["slide"], state_indices=[0], tcp_frame="tip")}))
        self.obj = [dict(name="box", dims=[.05, .05, .05], proxy="box", holder=[("table", 0, 10)])]

    def test_object_pairs_off_drops_objects(self):
        on = SweptClearance(self.r, dict(free_m=.02, two_edge_m=.002), self.obj)
        off = SweptClearance(self.r, dict(free_m=.02, two_edge_m=.002, object_pairs=False), self.obj)
        self.assertEqual(len(on.object_pairs), 2); self.assertEqual(len(off.object_pairs), 0)

    def test_object_pairs_off_accepts_candidate_object_poses(self):
        off = SweptClearance(self.r, dict(free_m=.02, two_edge_m=.002, object_pairs=False), self.obj)
        c = dict(state=np.array([[.3], [.31]]), action=np.array([[.3], [.31]]), objects=np.tile(np.eye(4), (1, 2, 1, 1)))
        self.assertTrue(off.check(SimpleNamespace(holder_at=lambda k, t: "table"), c)["pass_"])

    def test_source_minimum_lowers_margin_never_raises(self):
        base = SweptClearance(self.r, dict(free_m=.02, two_edge_m=.002)).margins.copy()
        low = SweptClearance(self.r, dict(free_m=.02, two_edge_m=.002, _source_min_m={"body_0 | tip_0": .0015})).margins
        high = SweptClearance(self.r, dict(free_m=.02, two_edge_m=.002, _source_min_m={"body_0 | tip_0": .5})).margins
        self.assertAlmostEqual(low[0], .0005); np.testing.assert_allclose(high, base)


if __name__ == "__main__":
    unittest.main()
