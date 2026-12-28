"""A person steps in while GR00T drives: robot_client.py --residual=explore --takeover_port=5006 (residual_run.py sets both).

Press the right grip of the Quest and hold it: the robot's right hand stands still, then follows the controller, SCALE times its
motion. GR00T keeps the left arm and both grippers. Let go: the hand glides back to GR00T's plan. A press counts once the right
gripper has closed, with the hands at most REACH apart; before that the terminal says why not, and it takes a new press. What
the arm was told is recorded, and which frames the person drove, so residual_train.py can copy it.

Limits, whatever the controller does:
  - the command moves at most MAX_SPEED / MAX_TURN;
  - it is never more than LEAD / LEAD_TURN ahead of the measured hand, so this is also the hardest it can press (95 % of the
    battery demonstrations' presses stay below 33 mm). Beyond that the controller slips: turning back works at once;
  - no packet for GAP_S, tracking lost, or a jump of the controller: the hand stands still and goes on from there. No packet
    for LOST_S: as if the grip had been let go;
  - on top of the robot's own step limit and safety hold (openarm_umeow.py).

Quest buttons, while the grip is not held: A, B, X = the keys 1, 2, 3 (how the episode ended).

Try it first without GR00T and without a battery. The arms go to the start pose and stand still; the grip moves the right hand,
anywhere, with the same limits; it stays where you let go. Ctrl-C ends it, and the arms go back to rest:

    python -m lerobot_robot_openarm_umeow.takeover --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1
"""
import math
import threading
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .common import MOTOR_KEYS
from .residual import CLOSED, RIGHT, RIGHT_GRIPPER, RIGHT_HAND, hands, solve

SCALE = 0.5
MAX_SPEED, MAX_TURN = 0.08, math.radians(60)  # per second
LEAD, LEAD_TURN = 0.030, math.radians(15)
REACH = 0.15  # m between the hands
GAP_S = 0.3  # as the Quest teleop: shorter holes are normal on this Wi-Fi
LOST_S = 1.0
SNAP, SNAP_TURN = 0.10, math.radians(30)  # between two packets
BACK_S, BACK_SPEED = 0.3, 0.10  # the glide back takes at least this long, and is at most this fast (m/s)
LEVER = 0.10  # m per rad
MAX_JOINT_STEP = 0.06  # rad per tick: 1.8 rad/s, below the robot's own limit
MOVED, MOVED_TURN = 0.003, math.radians(2)  # of the controller: before that the person has not corrected anything yet
TELEOP_FRAME = np.diag([1.0, -1.0, -1.0])  # the teleop model's hand frame, seen from the URDF's (measured, both arms)
BUTTONS = {"a": "1", "b": "2", "x": "3"}


def limited(pose: np.ndarray, around: np.ndarray, metres: float, radians: float) -> tuple[np.ndarray, bool]:
    """`pose` (4x4) pulled back to at most this far from `around`, and whether it had to be."""
    shift = pose[:3, 3] - around[:3, 3]
    turn = Rotation.from_matrix(around[:3, :3].T @ pose[:3, :3]).as_rotvec()
    a, b = (min(1.0, most / max(float(np.linalg.norm(v)), 1e-12)) for v, most in ((shift, metres), (turn, radians)))
    out = np.eye(4)
    out[:3, 3] = around[:3, 3] + a * shift
    out[:3, :3] = around[:3, :3] @ Rotation.from_rotvec(b * turn).as_matrix()
    return out, min(a, b) < 1


def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(m, rad) between two poses."""
    return np.array([np.linalg.norm(a[:3, 3] - b[:3, 3]), Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()])


def joints_for(pose: np.ndarray, start: np.ndarray) -> np.ndarray:
    """The right arm's joints that bring its hand to `pose`, near `start`, or as close as limits and one tick allow."""
    first = q = torch.as_tensor(start, dtype=torch.float64)
    # A joint already beyond its URDF limit stays (17 % of the battery runs' commands): pulling it back moved the hand by centimetres.
    low, high = torch.minimum(RIGHT_HAND.limits[:, 0], first), torch.maximum(RIGHT_HAND.limits[:, 1], first)
    for _ in range(4):
        now, jacobian = RIGHT_HAND.jacobian(q)
        turn = Rotation.from_matrix(pose[:3, :3] @ now[:3, :3].numpy().T).as_rotvec()
        # Where a limit allows only one of them, 1 deg counts as much as 1.7 mm. Unweighted, the hand kept its angle and went astray.
        missing = torch.as_tensor(np.concatenate([pose[:3, 3] - now[:3, 3].numpy(), LEVER * turn]))
        jacobian = torch.cat([jacobian[:3], LEVER * jacobian[3:]])
        wanted = q + solve(jacobian) @ missing
        free = (wanted >= low) & (wanted <= high)  # the others do the part of a joint that is at its limit
        q = (q + solve(jacobian * free) @ missing).clamp(low, high)
    step = q - first
    step = step * min(1.0, MAX_JOINT_STEP / max(float(step.abs().max()), 1e-12))
    # Whatever the limits did to the solution: the hand never moves further than it was asked to.
    here = RIGHT_HAND(first).numpy()
    asked, made = apart(here, pose) + (1e-4, 2e-3), apart(here, RIGHT_HAND(first + step).numpy())
    return (first + step * float(min(1.0, *(asked / np.maximum(made, 1e-12))))).numpy()


class Takeover:
    def __init__(self, receiver, scale: float = SCALE, dt: float = 1 / 30, anywhere: bool = False):
        """receiver: the Quest teleop's JsonUdpReceiver; dt: seconds per control tick; anywhere: also away from the insertion."""
        # Imported here: without --takeover_port nothing of the Quest is needed.
        from lerobot_teleoperator_openarm_quest.quest_input import (
            VALID_INVALID, mapped_controller_poses, reference_pose)

        self._mapped, self._reference_of, self._invalid = mapped_controller_poses, reference_pose, VALID_INVALID
        self.receiver, self.scale, self.dt, self.anywhere = receiver, scale, dt, anywhere
        self.running = True
        self.start()

    def start(self) -> None:
        """A new episode."""
        self.held: list[bool] = []  # per executed action: did the person drive the right hand?
        self.engaged = False
        self._closed = False
        self._gripped = True  # a grip held since before the start is no press
        self._back = 0  # ticks left of the glide back

    @staticmethod
    def _grip(msg: dict | None) -> bool:
        return msg is not None and float(msg.get("rg") or 0.0) > 0.5

    def __call__(self, action: dict, measured: dict, last: dict | None) -> dict:
        """GR00T's action for this tick -> the one to send. measured: the joints now; last: the command sent before."""
        msg, arrival, _ = self.receiver.latest()
        silent = math.inf if msg is None else time.perf_counter() - arrival
        fresh = silent < GAP_S
        self._closed |= action[MOTOR_KEYS[RIGHT_GRIPPER]] > CLOSED
        pressed = fresh and self._grip(msg) and not self._gripped
        self._gripped = self._grip(msg) if fresh else self._gripped
        if self.engaged and (silent > LOST_S or fresh and not self._gripped):
            self.engaged = False
            self._left_at, plan = self._joints(last), self._joints(action)
            metres = apart(*(RIGHT_HAND(torch.as_tensor(q)).numpy() for q in (self._left_at, plan)))[0]
            seconds = max(BACK_S, metres / BACK_SPEED, np.abs(plan - self._left_at).max() / MAX_JOINT_STEP * self.dt)
            self._back = self._glide = round(seconds / self.dt)
            print("[openarm] " + ("the right hand stays here" if self.anywhere else "GR00T has the right hand again") + ("." if fresh else
                  f": no packets from the Quest for {LOST_S:g} s. Press the grip anew."), flush=True)
        elif pressed and (why := self._not_now(measured, last)):
            print(f"[openarm] you cannot step in yet: {why}. Press the grip anew.", flush=True)
        elif pressed:
            self.engaged, self._moved, self._pose, self._base = True, False, None, None
            self._reference = self._reference_of(msg)  # latched: the headset's own motion must not move the arm
            print("[openarm] you have the right hand.", flush=True)
        if self.engaged:
            joints = self._follow(msg, fresh, self._joints(measured), self._joints(last))
        elif self._back:
            plan = self._joints(action)
            joints = plan + self._back / (self._glide + 1) * (self._left_at - plan)
            self._back -= 1
        else:
            joints = None
        self.held.append(self.engaged and self._moved)
        return action if joints is None else {**action, **{MOTOR_KEYS[i]: float(q) for i, q in zip(RIGHT, joints)}}

    @staticmethod
    def _joints(values: dict) -> np.ndarray:
        return np.array([values[MOTOR_KEYS[i]] for i in RIGHT], dtype=np.float64)

    def _not_now(self, measured: dict, last: dict | None) -> str | None:
        """Why a press does not count, or None."""
        if last is None:
            return "the arm has not moved in this episode"
        if self.anywhere:
            return None
        if not self._closed:
            return "the right gripper has not closed"
        apart_now = float(hands(torch.tensor([float(measured[k]) for k in MOTOR_KEYS]))[1])
        return f"the hands are {apart_now * 100:.0f} cm apart, more than {REACH * 100:.0f}" if apart_now > REACH else None

    def _follow(self, msg: dict, fresh: bool, measured: np.ndarray, last: np.ndarray) -> np.ndarray:
        pose = self._mapped(msg, self._reference)[0]
        if not fresh or pose is None or self._invalid in (int(msg.get("v", 0)), int(msg.get("vr", 0))):
            self._pose = None
            return last
        pose = np.asarray(pose, dtype=np.float64)
        now = np.eye(4)
        now[:3, 3], now[:3, :3] = pose[:3], Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        told = RIGHT_HAND(torch.as_tensor(last)).numpy()
        if self._pose is None or limited(now, self._pose, SNAP, SNAP_TURN)[1]:
            self._base, self._anchor = told, now  # go on from the last command: no jump
        self._pose = now
        shift = now[:3, 3] - self._anchor[:3, 3]
        turn = Rotation.from_matrix(self._anchor[:3, :3].T @ now[:3, :3]).as_rotvec()  # about the hand's axes, as the teleop
        self._moved |= bool(np.linalg.norm(shift) > MOVED or np.linalg.norm(turn) > MOVED_TURN)
        target = np.eye(4)
        target[:3, 3] = self._base[:3, 3] + self.scale * shift
        target[:3, :3] = self._base[:3, :3] @ Rotation.from_rotvec(self.scale * (TELEOP_FRAME @ turn)).as_matrix()
        target, slipped = limited(target, RIGHT_HAND(torch.as_tensor(measured)).numpy(), LEAD, LEAD_TURN)
        if slipped:
            self._base, self._anchor = target, now
        target, _ = limited(target, told, MAX_SPEED * self.dt, MAX_TURN * self.dt)
        return joints_for(target, last)

    def watch_buttons(self, press) -> None:
        """Call press("1" / "2" / "3") when A / B / X goes down, from a thread, until close()."""
        def watch():
            down = set(BUTTONS)  # one held since before counts only after it was let go
            while self.running:
                msg = self.receiver.latest()[0] or {}
                now = {b for b in BUTTONS if float(msg.get(b) or 0) > 0.5}
                for b in now - down:
                    if not self._grip(msg):
                        press(BUTTONS[b])
                down = now
                time.sleep(0.02)

        threading.Thread(target=watch, daemon=True, name="openarm-quest-buttons").start()

    def close(self) -> None:
        self.running = False
        self.receiver.close()


def ranges(held: list[bool]) -> list[list[int]]:
    """[[first, last], ...] of the frames a person drove."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(held, dtype=int), [0]])))
    return [[int(a), int(b) - 1] for a, b in zip(edges[::2], edges[1::2])]


def client_class(base, takeover: Takeover | None = None):
    """`base` that tells the policy server what the correction needs to know, and lets the person take over.

    With every observation goes the command that stood when its joints were read: how far it is ahead of the hand is the only
    force signal this robot has. Below the recorder and the timing log, so both see the action really sent."""

    class ResidualClient(base):
        residual_mode = "on"  # what a server started with --residual does in this episode: "on", "explore" or "off"
        _last = _before = None  # the action sent last, and the one before it

        def new_episode(self, services_pb2) -> None:
            self._last = self._before = None  # the arm went back to the start pose since
            if takeover is not None:
                takeover.start()
            super().new_episode(services_pb2)

        def actions_available(self):
            available = super().actions_available()
            if not available:
                self._before = self._last  # nothing sent this tick: the joints are read under the last command
            return available

        def _action_tensor_to_action_dict(self, action_tensor):
            action = super()._action_tensor_to_action_dict(action_tensor)
            if takeover is not None:
                action = takeover(action, self.tick_observation[1], self._last)  # read by the recorder for this tick
            self._before, self._last = self._last, action
            return action

        def _post_observation(self, observation) -> None:
            observation._openarm = {
                "mode": self.residual_mode, "held": takeover is not None and takeover.engaged,
                "sent": None if self._before is None else [float(self._before[k]) for k in MOTOR_KEYS]}
            super()._post_observation(observation)

    return ResidualClient


def main() -> None:
    from dataclasses import dataclass

    import draccus
    from lerobot.robots import RobotConfig, make_robot_from_config
    from lerobot_teleoperator_openarm_quest.quest_input import JsonUdpReceiver

    @dataclass
    class Trial:
        robot: RobotConfig
        takeover_port: int = 5006
        takeover_scale: float = SCALE

    cfg = draccus.parse(Trial)
    helper = Takeover(JsonUdpReceiver("0.0.0.0", cfg.takeover_port), cfg.takeover_scale, anywhere=True)  # a taken port shows first
    robot = make_robot_from_config(cfg.robot)
    robot.connect()
    print("[openarm] the arms stand still. Hold the right grip to move the right hand; Ctrl-C ends it.", flush=True)
    try:
        last = {k: float(robot.start_action[k]) for k in MOTOR_KEYS}
        while True:
            began = time.perf_counter()
            last = helper(last, robot.get_observation(), last)
            robot.send_action(last)
            time.sleep(max(0.0, helper.dt - (time.perf_counter() - began)))
    except KeyboardInterrupt:
        pass
    finally:
        helper.close()
        robot.disconnect()


if __name__ == "__main__":
    main()
