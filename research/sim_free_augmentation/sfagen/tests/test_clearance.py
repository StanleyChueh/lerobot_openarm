"""Witness-point repair and absolute body gate on two redundant slides."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sfagen.clearance import Clearance
from sfagen.plan import ClearanceFailure, clearance_repair
from sfagen.robot import Robot


class ClearanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        urdf = Path(tmp.name) / "test.urdf"
        sphere = '<collision><geometry><sphere radius=".01"/></geometry></collision>'
        def slide(name, parent, child, x):
            return (f'<joint name="{name}" type="prismatic"><parent link="{parent}"/><child link="{child}"/>'
                    f'<origin xyz="{x} 0 0"/><axis xyz="1 0 0"/><limit lower="-.5" upper=".5" effort="1" velocity="1"/></joint>')
        urdf.write_text('<robot name="arm"><link name="body_link0">' + sphere +
                        '</link><link name="base"/><joint name="fixed" type="fixed"><parent link="body_link0"/>'
                        '<child link="base"/></joint><link name="elbow">' + sphere +
                        '</link><link name="tcp"/>' + slide('j1', 'base', 'elbow', .04) +
                        slide('j2', 'elbow', 'tcp', .2) + '</robot>')
        self.robot_cfg = dict(urdf=str(urdf), arms={"arm": dict(joints=["j1", "j2"], state_indices=[0,1], tcp_frame="tcp")})
        self.r = Robot(self.robot_cfg)
        self.ck = Clearance(self.r)
        self.S = np.zeros((12, 2))
        self.cfg = {"plan": {"clearance_repair": True}, "checks": {"collision_pairs":"urdf_adjacent", "body_clearance_m":.035}}
        self.rec = SimpleNamespace(robot=self.r, state=self.S, action=self.S, ctx=SimpleNamespace(cfg=self.cfg))

    def test_nonadjacent_link0_and_contact_nullspace(self):
        self.assertEqual(len(self.ck.groups["body"]), 1)
        q = self.r.split(self.S)
        tcp = self.r.tcp_traj(q, "arm")
        mask = np.ones(len(self.S), bool)
        clearance_repair(self.rec, q, ["arm"], mask, mask)
        self.assertGreaterEqual(self.ck.series(q["arm"])[0].min(), .035)
        self.assertLessEqual(np.linalg.norm((self.r.tcp_traj(q, "arm") - tcp)[:, :3, 3], axis=1).max(), .001)

    def test_retimed_command_with_unchanged_state_clock(self):
        from sfagen.timing import replay_reference
        rec = self.rec
        rec.arms, rec.T = self.r.arms, len(self.S)
        rec.state = self.S.copy()
        rec.state[5:7, 0] = [.05, -.025]
        rec.action = np.full_like(self.S, .08)
        tau = np.arange(rec.T, dtype=float)
        tau[5] = 5.95
        state, action = replay_reference(rec, tau, lead=2)
        self.assertEqual(tau[3], 3)
        self.assertLess(self.ck.series(action[3:4])[0].min(), .035)
        info = self.ck.body_gate(state, action, state.copy(), action.copy(),
                                 tau != np.arange(rec.T), .035, tau=tau, lead=2)
        self.assertEqual(info["action"]["below"], 1)
        self.assertFalse(info["pass"])

    def test_export_precision_respects_body_margin(self):
        state = self.S.copy()
        state[:, 0] = .100000002
        d = self.ck.series(state)[0].min()
        stored_d = self.ck.series(state.astype(np.float32))[0].min()
        self.assertLess(stored_d, d)
        result = self.ck.body_gate(state, state, self.S, self.S, np.ones(len(state), bool), (d + stored_d) / 2)
        self.assertEqual(result["action"]["below"], len(state))
        self.assertFalse(result["pass"])

    def test_signed_penetration_repair(self):
        # Start 5 mm inside the body sphere. The contact-preserving motion increases joint 1.
        p = Path(self.robot_cfg["urdf"])
        p.write_text(p.read_text().replace('xyz="0.04 0 0"', 'xyz="0.015 0 0"').replace('lower="-.5"', 'lower="0"', 1))
        self.r = self.rec.robot = Robot(self.robot_cfg)
        ck = Clearance(self.r)
        self.assertAlmostEqual(ck.series(self.S)[0].min(), -.005)
        q = self.r.split(self.S)
        tcp = self.r.tcp_traj(q, "arm")
        mask = np.ones(len(self.S), bool)
        clearance_repair(self.rec, q, ["arm"], mask, mask)
        self.assertGreaterEqual(ck.series(q["arm"])[0].min(), .035)
        self.assertLess(np.linalg.norm((self.r.tcp_traj(q, "arm") - tcp)[:, :3, 3], axis=1).max(), .001)

    def test_command_only_outside_state_edit_window(self):
        S = self.S + .08
        A = S.copy()
        A[1, 0] = 0
        info = self.ck.body_gate(S, A, S, S, np.zeros(len(S), bool), .035)
        self.assertFalse(info["pass"])
        self.assertEqual(info["action"]["below"], 1)
        self.assertEqual(info["state"]["edited_frames"], 0)

    def test_fail_unreachable_without_clipping(self):
        self.cfg["checks"]["body_clearance_m"] = 2.
        with self.assertRaises(ClearanceFailure):
            clearance_repair(self.rec, self.r.split(self.S), ["arm"], np.ones(len(self.S), bool), np.zeros(len(self.S), bool))

    def test_joint_offsets_in_fk_only(self):
        self.robot_cfg["arms"]["arm"]["joint_offsets"] = [.025, -.015]
        r = Robot(self.robot_cfg)
        sp = r.split(self.S)
        np.testing.assert_allclose(sp["arm"][0], [.025, -.015])
        self.assertEqual(self.S.max(), 0)
        self.assertAlmostEqual(r.tcp_traj(sp, "arm")[0, 0, 3], .25)
