"""R08 general clearance rules on toy robots (no OpenArm names): gripper-internal pairs, holder hand assembly,
copied source rows, and invalid collision add-ons."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from sfagen.clearance import Clearance
from sfagen.preflight import attachment_contacts, invalid_gated, pairs_below_margin
from sfagen.robot import Robot
from sfagen.swept import SweptClearance

SPHERE = '<collision><geometry><sphere radius=".01"/></geometry></collision>'
RULES = dict(free_m=.02, two_edge_m=.002, skip_gripper_internal=True, holder_hand=True, sources_collision_free=True)


def gripper_urdf(path):
    """Body sphere at the origin; a hand on an x slide; two fingers sliding apart along y (touching when closed)."""
    finger = lambda name, y, axis: (  # noqa: E731
        f'<link name="{name}">{SPHERE}</link><joint name="{name}_joint" type="prismatic"><parent link="hand"/>'
        f'<child link="{name}"/><origin xyz="0 {y} 0"/><axis xyz="0 {axis} 0"/>'
        '<limit lower="0" upper=".04" effort="1" velocity="1"/></joint>')
    path.write_text('<robot name="toy"><link name="body">' + SPHERE + '</link><link name="shoulder"/>'
                    '<joint name="fixed" type="fixed"><parent link="body"/><child link="shoulder"/></joint>'
                    '<link name="hand">' + SPHERE + '</link><joint name="slide" type="prismatic"><parent link="shoulder"/>'
                    '<child link="hand"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
                    + finger("f1", .01, 1) + finger("f2", -.01, -1) + '</robot>')
    grip = dict(state_index=1, open_raw=1.0, closed_raw=0.0, finger_joints=["f1_joint", "f2_joint"], finger_open=.04)
    return dict(urdf=str(path), arms={"arm": dict(joints=["slide"], state_indices=[0], tcp_frame="hand", gripper=grip)})


class GeneralClearanceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.cfg = gripper_urdf(self.dir / "toy.urdf")
        self.r = Robot(self.cfg)

    def check(self, rules, state, action, objects=(), poses=(), rec_state=None, tau=None):
        state, action = np.asarray(state, float), np.asarray(action, float)
        rec = SimpleNamespace(state=state if rec_state is None else rec_state, action=action if rec_state is None else rec_state,
                              holder_at=lambda k, t: "arm" if objects and objects[0]["holder"] else "table")
        c = dict(state=state, action=action, objects=poses)
        if tau is not None:
            c["tau"] = np.asarray(tau, float)
        return SweptClearance(self.r, rules, objects).check(rec, c)

    def test_commanded_gripper_closure_is_mechanical_not_collision(self):
        state = [[.5, 1.], [.5, 1.]]
        closed = [[.5, 0.], [.5, 0.]]
        strict = dict(free_m=.02, two_edge_m=.002)
        failure = self.check(strict, state, closed, rec_state=np.array([[.4, 1.], [.4, 1.]]))["failure"]
        self.assertEqual(sorted(failure["pair"]), ["f1_0", "f2_0"])
        self.assertTrue(self.check({**strict, "skip_gripper_internal": True}, state, closed,
                                   rec_state=np.array([[.4, 1.], [.4, 1.]]))["pass_"])

    def test_body_hit_still_rejected_with_all_rules(self):
        edited = [[.5, 0.], [.025, 0.]]  # closed fingers end 6.9 mm from the body: a 20 mm free pair
        r = self.check(RULES, edited, edited, rec_state=np.array([[.5, 0.], [.5, 0.]]))
        self.assertFalse(r["pass_"])
        self.assertEqual(r["failure"]["margin_m"], .02)
        self.assertIn("body_0", r["failure"]["pair"])

    def held_poses(self, x_obj):
        poses = np.tile(np.eye(4), (1, 2, 1, 1))
        poses[0, :, :3, 3] = [x_obj, 0., -.01]
        return poses

    def test_held_object_may_touch_holder_hand_but_not_body(self):
        obj = dict(proxy="cylinder", dims=[.01, .02], name="can", holder=[("arm", 0, 2)])
        far = [[.5, 1.], [.5, 1.]]
        src = np.array([[.6, 1.], [.6, 1.]])
        inside_hand = self.held_poses(.5)
        fingers_only = {**RULES, "holder_hand": False}
        self.assertEqual(self.check(fingers_only, far, far, [obj], inside_hand, src)["failure"]["pair"], ["hand_0", "object:can"])
        self.assertTrue(self.check(RULES, far, far, [obj], inside_hand, src)["pass_"])
        near_body = [[.03, 1.], [.03, 1.]]
        r = self.check(RULES, near_body, near_body, [obj], self.held_poses(.03), src)
        self.assertFalse(r["pass_"])
        self.assertIn("body_0", r["failure"]["pair"])

    def test_copied_source_rows_are_certified_edited_rows_are_not(self):
        src = np.array([[.021, 1.], [.021, 1.], [.021, 1.]])  # recorded 1 mm from the body: model error, demo was safe
        strict = {**RULES, "sources_collision_free": False}
        self.assertFalse(self.check(strict, src, src, rec_state=src)["pass_"])
        r = self.check(RULES, src, src, rec_state=src)
        self.assertTrue(r["pass_"])
        self.assertEqual(r["copied_intervals"], {"state": 2, "action": 2})
        edited = src.copy()
        edited[2, 0] = .0212
        self.assertEqual(self.check(RULES, edited, edited, rec_state=src)["failure"]["interval"], [1, 2])
        self.assertFalse(self.check(RULES, src, src, rec_state=src, tau=[0, .5, 1])["pass_"])  # retimed rows are edited
        self.assertFalse(self.check(RULES, src, src, rec_state=src, tau=[0, 2, 1])["pass_"])  # non-consecutive source rows

    def test_copied_rows_still_check_the_carried_object(self):
        obj = dict(proxy="cylinder", dims=[.01, .02], name="can", holder=[])
        src = np.array([[.5, 1.], [.5, 1.]])
        poses = np.tile(np.eye(4), (1, 2, 1, 1))
        poses[0, :, :3, 3] = [0., .025, -.01]  # moved next to the body
        r = self.check(RULES, src, src, [obj], poses, src)
        self.assertFalse(r["pass_"])
        self.assertEqual(r["failure"]["pair"], ["body_0", "object:can"])

    def test_approach_window_follows_source_approach(self):
        """The hand reaches 1 cm from the can at frame 33 and grasps at 60; ±15 around the hold alone misses 33-44."""
        T = 70
        x = np.maximum(.5 - .005 * np.arange(T), .33)
        src = np.stack([x, np.ones(T)], 1)
        obj = dict(proxy="cylinder", dims=[.01, .02], name="can", holder=[("table", 0, 60), ("arm", 60, T)])
        pose = np.eye(4); pose[:3, 3] = [.3, 0., -.01]
        rec = SimpleNamespace(state=src, action=src, holder_at=lambda k, t: "arm" if t >= 60 else "table",
                              obj_pose=lambda k, t: pose)
        c = dict(state=src, action=src, objects=np.tile(pose, (1, T, 1, 1)))
        hold_only = SweptClearance(self.r, RULES, [obj]).check(rec, c)
        self.assertEqual(hold_only["failure"]["pair"], ["hand_0", "object:can"])
        self.assertLess(hold_only["failure"]["interval"][0], 45)
        gate = SweptClearance(self.r, {**RULES, "approach_window": True}, [obj])
        self.assertTrue(gate.check(rec, c)["pass_"])
        self.assertEqual(gate.contact_windows(rec)[(0, 1)], (33, 70))
        body = c["objects"].copy(); body[0, :, :3, 3] = [0., .025, -.01]  # the object next to the body still fails
        self.assertFalse(gate.check(rec, {**c, "objects": body})["pass_"])

    def test_start_short_circuit_respects_certified_sources(self):
        self.assertIsNotNone(SweptClearance(self.r, {**RULES, "sources_collision_free": False}).start_failure([.021, 1.]))
        self.assertIsNone(SweptClearance(self.r, RULES).start_failure([.021, 1.]))

    def test_penetrating_attachment_is_invalid_until_ungated(self):
        obj = self.dir / "cube.obj"
        h = .005
        v = [(x, y, z) for x in (-h, h) for y in (-h, h) for z in (-h, h)]
        faces = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
        obj.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join("f " + " ".join(map(str, f)) + "\n" for f in faces))
        for gate in (True, False):
            cfg = {**self.cfg, "collision_attachments": [dict(name="clip", link="hand", mesh=str(obj), xyz=[-.03, 0, 0], rpy=[0, 0, 0],
                                                              **({} if gate else {"gate": False}))]}
            r = Robot(cfg)
            contacts = attachment_contacts(r, [(0, np.array([[.04, 1.], [.5, 1.]]))], RULES)
            self.assertLessEqual(contacts["clip"]["min_m"], 0)
            self.assertEqual(bool(invalid_gated(contacts)), gate)
            names = [o.name for o in Clearance(r).cm.geometryObjects]
            in_pairs = any("clip" in (names[i], names[j]) for i, j in Clearance(r).pairs)
            self.assertEqual(in_pairs, gate)

    def test_preflight_lists_source_pairs_below_margin(self):
        rows = np.array([[.021, 1.], [.5, 0.]])
        hits = pairs_below_margin(self.r, [(3, (rows, rows))], RULES)
        self.assertEqual(list(hits), ["body_0 | hand_0"])
        self.assertEqual(hits["body_0 | hand_0"]["episodes"], [3])


if __name__ == "__main__":
    unittest.main()
