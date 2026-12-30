"""hand_camera.py's virtual-Quest packets map to the intended robot motion. No hardware, no mediapipe.

    env -u PYTHONPATH LD_LIBRARY_PATH=/usr/local/cuda/lib64 python plugins/tests/test_hand_camera.py
"""

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot_teleoperator_openarm_quest.hand_camera import (
    INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST, assign_sides, build_packet, camera_to_operator, solve_translation)
from lerobot_teleoperator_openarm_quest.quest_input import mapped_controller_poses

# A right hand 0.6 m in front of the camera, fingers pointing at it, thumb up (camera frame: y down, z away).
hand = np.zeros((21, 3))
hand[WRIST] = [0.0, 0.0, 0.05]
hand[MIDDLE_MCP] = [0.0, 0.0, -0.04]
hand[INDEX_MCP] = [0.0, -0.03, -0.03]
hand[PINKY_MCP] = [0.0, 0.03, -0.03]
for i in range(21):  # the remaining joints anywhere on the hand, so the projection has 21 distinct points
    if not hand[i].any():
        hand[i] = np.random.default_rng(i).uniform(-0.05, 0.05, 3)

# Translation solve recovers a known offset.
t_true, f, c = np.array([0.08, -0.05, 0.6]), 450.0, (320.0, 240.0)
cam = hand + t_true
px = np.column_stack([f * cam[:, 0] / cam[:, 2] + c[0], f * cam[:, 1] / cam[:, 2] + c[1]])
assert np.allclose(solve_translation(hand, px, f, c), t_true, atol=1e-6)


def robot_pose(t_cam, rot=Rotation.identity()):
    msg = build_packet(0.0, {"right": camera_to_operator(rot.apply(hand), np.asarray(t_cam, dtype=float))}, {})
    assert msg["vl"] == 2 and "lc" not in msg  # the missing hand is reported untracked
    return mapped_controller_poses(msg)[0]


base = robot_pose([0, 0, 0.6])
step = lambda t: robot_pose(t)[:3] - base[:3]  # noqa: E731
assert np.allclose(step([0, 0, 0.55]), [0.05, 0, 0], atol=1e-6)  # hand toward the robot -> gripper forward
assert np.allclose(step([-0.05, 0, 0.6]), [0, -0.05, 0], atol=1e-6)  # your right (image left) -> robot right
assert np.allclose(step([0, -0.05, 0.6]), [0, 0, 0.05], atol=1e-6)  # up -> up

# Twisting the hand about the forearm (wrist -> knuckles) twists the gripper about its own axis (EE local z),
# which is what the IK driver's anchored pose applies (R_anchor^-1 R_ctrl).
axis = hand[MIDDLE_MCP] - hand[WRIST]
twisted = robot_pose([0, 0, 0.6], Rotation.from_rotvec(0.5 * axis / np.linalg.norm(axis)))
q0, q1 = (Rotation.from_quat([p[4], p[5], p[6], p[3]]) for p in (base, twisted))
local = (q0.inv() * q1).as_rotvec()
assert abs(abs(local[2]) - 0.5) < 1e-6 and np.allclose(local[:2], 0, atol=1e-6), local

assert assign_sides([0.3]) == ["right"] and assign_sides([0.8, 0.2]) == ["left", "right"]
print("PASS  hand camera packets")

# ── Quest hand tracking (quest_hands.py): WebXR points -> the same controller mapping ──
from lerobot_teleoperator_openarm_quest.quest_hands import JOINTS, to_packet  # noqa: E402
from lerobot_teleoperator_openarm_quest.quest_input import reference_pose  # noqa: E402

assert len(JOINTS) == 21 and JOINTS[MIDDLE_MCP] == "middle-finger-phalanx-proximal"
# WebXR: x right, y up, z back. Right hand ahead at chest height, fingers forward (-z), thumb up.
xr = np.random.default_rng(0).uniform(-0.05, 0.05, (21, 3))
xr[WRIST], xr[MIDDLE_MCP], xr[INDEX_MCP], xr[PINKY_MCP] = [0, 0, 0.09], [0, 0, 0], [0, 0.03, 0.01], [0, -0.03, 0.02]


def quest_pose(offset, head_rot):
    head = [0.0, 1.6, 0.0, *head_rot.as_quat()]
    msg = to_packet({"t": 0.0, "head": head, "right": (xr + [0, 1.2, -0.3] + offset).ravel().tolist(), "left": None}, {})
    return mapped_controller_poses(msg, reference_pose(msg))[0]


for head_rot, fwd, right in (
    (Rotation.from_euler("x", -40, degrees=True), [0, 0, -1], [1, 0, 0]),  # looking down at the table: no tilt
    (Rotation.from_euler("y", 90, degrees=True), [-1, 0, 0], [0, 0, -1]),  # turned left: forward is WebXR -x
):
    b = quest_pose(np.zeros(3), head_rot)[:3]
    assert np.allclose(quest_pose(0.05 * np.array(fwd), head_rot)[:3] - b, [0.05, 0, 0], atol=1e-6)
    assert np.allclose(quest_pose(0.05 * np.array(right), head_rot)[:3] - b, [0, -0.05, 0], atol=1e-6)
    assert np.allclose(quest_pose([0, 0.05, 0], head_rot)[:3] - b, [0, 0, 0.05], atol=1e-6)
print("PASS  quest hand-tracking packets")

# ── rigid rotation (bare hands): the gripper turns with the hand in the world, whatever the hand's axes ──
from lerobot_teleoperator_openarm_quest.hand_camera import HoldGesture, thumbs_up  # noqa: E402
from lerobot_teleoperator_openarm_quest.ik_driver import _anchored_pose  # noqa: E402


def wxyz(r):
    x, y, z, w = r.as_quat()
    return np.array([0, 0, 0, w, x, y, z])


base_r = Rotation.from_euler("y", 180, degrees=True)  # gripper pointing down
anchor_r = Rotation.from_euler("xyz", [20, -70, 35], degrees=True)  # the hand, any way it was held at X
turn = Rotation.from_euler("z", 30, degrees=True)  # the hand then turns 30 deg about the vertical
out = _anchored_pose(wxyz(base_r), wxyz(anchor_r), wxyz(turn * anchor_r), rigid=True)
got = Rotation.from_quat([out[4], out[5], out[6], out[3]])
assert (got * (turn * base_r).inv()).magnitude() < 1e-6  # = the same world turn applied to the gripper
# ... and screw lock keeps that turn: about the vertical = the down-pointing gripper's own axis
out = _anchored_pose(wxyz(base_r), wxyz(anchor_r), wxyz(turn * anchor_r), screw=True, rigid=True)
assert (Rotation.from_quat([out[4], out[5], out[6], out[3]]) * (turn * base_r).inv()).magnitude() < 1e-6

# ── thumbs-up gesture ──
fist = np.zeros((21, 3))
fist[MIDDLE_MCP], fist[INDEX_MCP], fist[PINKY_MCP] = [0, 0, 0.09], [0, 0.025, 0.085], [0, -0.03, 0.08]
for tip in (8, 12, 16, 20):
    fist[tip] = [0.02, 0, 0.05]  # curled back toward the palm
fist[4] = [0.02, 0.02, 0.07]  # thumb lying on the fingers
up = fist.copy()
up[4] = [0, 0.09, 0.06]  # thumb out
open_hand = up.copy()
for tip in (8, 12, 16, 20):
    open_hand[tip] = [0, 0, 0.18]
assert thumbs_up(up) and not thumbs_up(fist) and not thumbs_up(open_hand)
g = HoldGesture(1.0)
assert [g.update(t, True) for t in (0.0, 0.5, 1.0, 1.5)] == [False, False, True, False]  # once per hold
assert not g.update(2.0, False) and [g.update(t, True) for t in (3.0, 4.0)] == [False, True]  # again after release
assert build_packet(0.0, {}, {})["rigid"] == 1
print("PASS  rigid rotation + thumbs-up gesture")

# ── guide readout (quest_hands --guide): the right hand's motion since the step started, in the robot frame ──
from lerobot_teleoperator_openarm_quest.quest_hands import hand_motion, start_pose  # noqa: E402


def xr_packet(off=(0, 0, 0), rot=Rotation.identity()):
    pts = rot.apply(xr - xr[WRIST]) + xr[WRIST] + [0, 1.2, -0.3] + np.array(off)
    head = [0, 1.6, 0, *Rotation.from_euler("x", -30, degrees=True).as_quat()]
    return to_packet({"t": 0.0, "head": head, "right": pts.ravel().tolist(), "left": None}, {})


st0 = start_pose(xr_packet())
dp, rv = hand_motion(xr_packet((0, 0, -0.10)), st0)  # 10 cm forward (WebXR -z)
assert np.allclose(dp, [10, 0, 0], atol=1e-4) and np.allclose(rv, 0, atol=1e-4)
dp, rv = hand_motion(xr_packet(rot=Rotation.from_rotvec([0, 0, np.radians(40)])), st0)  # twist about the forearm
assert np.allclose(dp, 0, atol=1e-4) and abs(abs(rv[0]) - 40) < 1e-3 and np.allclose(rv[1:], 0, atol=1e-3)
print("PASS  guide motion readout")
