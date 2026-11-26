import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from sfagen.plan import clearance_repair
from sfagen.robot import Robot
from sfagen.swept import SweptClearance


class SweptTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        urdf = Path(tmp.name) / "test.urdf"
        sphere = '<collision><geometry><sphere radius=".01"/></geometry></collision>'
        urdf.write_text('<robot name="sweep"><link name="body">' + sphere +
                        '</link><link name="shoulder"/><joint name="fixed" type="fixed"><parent link="body"/>'
                        '<child link="shoulder"/></joint><link name="tip">' + sphere +
                        '</link><joint name="slide" type="prismatic"><parent link="shoulder"/><child link="tip"/>'
                        '<axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>')
        self.r = Robot(dict(urdf=str(urdf), arms={"arm": dict(joints=["slide"], state_indices=[0], tcp_frame="tip")}))
        self.policy = dict(free_m=.02, two_edge_m=.002)
        self.gate = SweptClearance(self.r, self.policy)
        self.rec = SimpleNamespace(holder_at=lambda k, t: "table")

    def verify(self, state, action, objects=(), pose=()):
        rec = self.rec
        ck = SweptClearance(self.r, self.policy, objects) if objects else self.gate
        c = dict(state=np.array(state)[:, None], action=np.array(action)[:, None], objects=pose)
        return ck.check(rec, c)

    def test_uncommanded_continuous_joint_is_static(self):
        """A joint the dataset never commands (e.g. a mobile-base wheel) is held at neutral: no motion, no error."""
        with TemporaryDirectory() as d:
            urdf = Path(d) / "wheel.urdf"
            sphere = '<collision><geometry><sphere radius=".01"/></geometry></collision>'
            urdf.write_text('<robot name="w"><link name="body">' + sphere + '</link><link name="wheel">' + sphere +
                            '</link><joint name="spin" type="continuous"><parent link="body"/><child link="wheel"/>'
                            '<origin xyz="0 .5 0"/><axis xyz="0 0 1"/></joint><link name="tip">' + sphere +
                            '</link><joint name="slide" type="prismatic"><parent link="body"/><child link="tip"/>'
                            '<axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>')
            r = Robot(dict(urdf=str(urdf), arms={"arm": dict(joints=["slide"], state_indices=[0], tcp_frame="tip")}))
            gate = SweptClearance(r, self.policy)
            spin = r.m.idx_qs[r.m.getJointId("spin")]
            self.assertTrue(np.all(gate.motion[:, spin:spin + 2] == 0))

    def test_inherited_overlap_rejected(self):
        self.assertEqual(self.gate.start_failure([0])["reason"], "fixed_start_below_margin")
        r = self.verify([0, .2], [.1, .2])
        self.assertFalse(r["pass_"])
        self.assertEqual(r["failure"]["stream"], "state")

    def test_command_sweeps_through_body_between_clear_frames(self):
        r = self.verify([.1, .1], [-.1, .1])
        self.assertFalse(r["pass_"])
        f = r["failure"]
        self.assertEqual(f["stream"], "action")
        self.assertEqual(f["pair"], ["body_0", "tip_0"])
        self.assertEqual(f["interval"], [0, 1])

    def test_pair_margin_and_positive_certificate(self):
        self.assertEqual(list(self.gate.margins), [.002])
        self.assertTrue(self.verify([.030, .04], [.05, .06])["pass_"])

    def test_planner_repairs_violation_of_positive_gap(self):
        state = np.full((3, 1), .021)
        q = self.r.split(state)
        settings = dict(checks=dict(collision_pairs="urdf_adjacent", swept_clearance=self.policy),
                        plan=dict(clearance_repair=True))
        rec = SimpleNamespace(state=state, action=state.copy(), robot=self.r, ctx=SimpleNamespace(cfg=settings))
        mask = np.ones(3, bool)
        clearance_repair(rec, q, ["arm"], mask, ~mask)
        self.assertGreater(np.min(q["arm"]), .022)

    def test_object_start_and_sweep(self):
        obj = dict(proxy="cylinder", dims=[.01, .02], name="can", holder=[])
        poses = np.tile(np.eye(4), (1, 2, 1, 1))
        poses[0, :, :3, 3] = [[-.1, 0., -.01], [.1, 0., -.01]]
        r = self.verify([.4, .4], [.4, .4], [obj], poses)
        self.assertFalse(r["pass_"])
        self.assertEqual(r["failure"]["pair"], ["body_0", "object:can"])
        poses[0, :, 1, 3] = .2
        self.assertTrue(self.verify([.4, .4], [.4, .4], [obj], poses)["pass_"])

    def test_held_payload_follows_commanded_tcp(self):
        obj = dict(proxy="cylinder", dims=[.01, .02], name="can", holder=[("arm", 0, 2)])
        self.rec.holder_at = lambda k, t: "arm"
        poses = np.tile(np.eye(4), (1, 2, 1, 1))
        poses[0, :, :3, 3] = [.1, 0., -.01]
        verdict = self.verify([.4, .4], [.4, .2], [obj], poses)
        self.assertEqual(verdict["failure"]["pair"], ["body_0", "object:can"])
        self.assertEqual(verdict["failure"]["stream"], "action")

    def test_pose_corruption_fails_closed(self):
        obj = dict(proxy="box", dims=[.03, .02, .015], name="payload", holder=[])
        poses = np.tile(np.eye(4), (1, 2, 1, 1))
        poses[0, 1, 0, 0] = 2
        self.assertEqual(self.verify([.4, .4], [.4, .4], [obj], poses)["reason"], "invalid_trajectory")
