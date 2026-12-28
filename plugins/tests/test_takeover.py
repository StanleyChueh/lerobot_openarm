"""A person steps in with the Quest: directions as in the teleop, no jumps, limits, lost packets, what is recorded. No robot,
no headset. The comparison with the teleop's MuJoCo model needs an environment without ROS:

    env -i HOME=$HOME PATH=$PATH .venv/bin/python plugins/tests/test_takeover.py
"""
import math
import time
import types
from unittest import mock

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from lerobot_robot_openarm_umeow import episode_keys as keys
from lerobot_robot_openarm_umeow import takeover as t
from lerobot_robot_openarm_umeow.common import MOTOR_KEYS
from lerobot_robot_openarm_umeow.residual import LEFT, RIGHT, RIGHT_GRIPPER, RIGHT_HAND, hands
from lerobot_teleoperator_openarm_quest.quest_input import mapped_controller_poses, reference_pose

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


near = np.zeros(16)
near[RIGHT] = [0.10, 0.10, -0.60, 1.60, 0.0, 0.0, 0.0]
near[LEFT] = [-0.10, -0.10, 0.60, 1.60, 0.0, 0.0, 0.0]
t.REACH = float(hands(torch.tensor(near))[1]) + 0.01  # the made-up pose counts as "hands together"
far = near.copy()
far[RIGHT[0]] -= 0.5
as_dict = lambda q: dict(zip(MOTOR_KEYS, map(float, q)))  # noqa: E731
hand = lambda a: RIGHT_HAND(torch.tensor([a[MOTOR_KEYS[i]] for i in RIGHT])).numpy()  # noqa: E731


class Quest:
    """Stands in for JsonUdpReceiver: the newest packet, and when it came."""

    def __init__(self):
        self.msg, self.at = None, 0.0

    def send(self, place=(0, 0, 0), turn=(0, 0, 0), grip=1.0, **more):  # Unity's left-handed axes
        q = Rotation.from_rotvec(turn).as_quat()
        self.msg = {"rc": dict(zip(("x", "y", "z", "qx", "qy", "qz", "qw"), [*map(float, place), *map(float, q)])),
                    "rf": {"x": 0.1, "y": 0.2, "z": 0.3, "qx": 0, "qy": 0.0998334, "qz": 0, "qw": 0.9950042}, "rg": grip, **more}
        self.at = time.perf_counter()

    def latest(self):
        return self.msg, self.at, 0

    @staticmethod
    def packet():
        quest = Quest()
        quest.send()
        return quest.msg


class Rig:
    """The arm between two ticks: it follows its command at once, or not at all when blocked."""

    def __init__(self, start=near, blocked=False):
        self.quest = Quest()
        self.help = t.Takeover(self.quest)
        self.state, self.last, self.blocked, self.plan = start.copy(), as_dict(start), blocked, as_dict(start)
        self.sent = []

    def tick(self, plan=None):
        out = self.help(plan or self.plan, as_dict(self.state), self.last)
        if not self.blocked:
            self.state = np.array([out[k] for k in MOTOR_KEYS])
        self.last = out
        self.sent.append(out)
        return out

    def take(self):
        """A person presses the grip: a packet without it, then one with it."""
        self.quest.send(grip=0)
        self.tick()
        self.quest.send()
        return self.tick()


def steps(rig):
    q = np.array([[a[k] for k in MOTOR_KEYS] for a in rig.sent])
    return np.abs(np.diff(q[:, RIGHT], axis=0)).max()


# --- when it starts
rig = Rig()
check("without the Quest GR00T's action passes untouched", rig.tick() is rig.plan)
rig.quest.send(grip=0)
check("without the grip too", rig.tick() is rig.plan)
rig = Rig()
open_hand = rig.plan | {MOTOR_KEYS[RIGHT_GRIPPER]: -1.2}
rig.tick(open_hand)
rig.quest.send(grip=0)
rig.tick(open_hand)
rig.quest.send()
check("not before the right gripper has closed", rig.tick(open_hand) is open_hand and not rig.help.engaged)
rig.quest.send()
check("nor later with the same press: the hand would stop in the middle of a motion", rig.tick() is rig.plan and not rig.help.engaged)
rig.take()
check("a new press counts", rig.help.engaged)
rig = Rig(start=far)
rig.take()
check("not while the hands are far apart", rig.sent[-1] is rig.plan and not rig.help.engaged)
rig.help.anywhere = True
rig.take()
check("except in the trial without GR00T", rig.help.engaged)
rig = Rig()
rig.tick()
for _ in range(3):
    rig.quest.send()
    rig.tick()
check("a grip held since before the episode is no press", rig.sent[-1] is rig.plan and not rig.help.engaged)

# --- it holds still first, then follows, in the teleop's directions
rig = Rig()
rig.quest.send(grip=0)
rig.tick()
rig.quest.send()
ahead = rig.last = as_dict(near + np.isin(np.arange(16), RIGHT) * 0.01)  # the last command, a little ahead of the hand
moving = as_dict(near + 0.05)
out = rig.tick(moving)
check("on the grip the command stays where it was: no jump, no release of the push",
      np.abs(hand(out) - hand(ahead)).max() < 1e-4 and rig.help.engaged, f"{np.abs(hand(out) - hand(ahead)).max():.1e}")
others = [k for i, k in enumerate(MOTOR_KEYS) if i not in RIGHT]
check("GR00T keeps the left arm and both grippers", all(out[k] == moving[k] for k in others))
check("frames before the person moves are not called corrections", rig.help.held == [False, False])
start = hand(out)
for _ in range(30):
    rig.quest.send(place=(0, 0, 0.02))  # 2 cm forward, in the headset's direction
    rig.tick()
moved = (hand(rig.last) - start)[:3, 3]
packet = mapped_controller_poses(rig.quest.msg, reference_pose(rig.quest.msg))[0][:3]
rig.quest.send()
wanted = t.SCALE * (packet - mapped_controller_poses(rig.quest.msg, reference_pose(rig.quest.msg))[0][:3])
check("the hand follows at the scale, straight", np.abs(moved - wanted).max() < 2e-4 and np.linalg.norm(wanted) > 0.0099,
      f"{(moved * 1e3).round(2)} mm, wanted {(wanted * 1e3).round(2)}")
check("it moves at most at the speed limit", max(np.linalg.norm((hand(b) - hand(a))[:3, 3]) for a, b in zip(rig.sent[1:], rig.sent[2:]))
      <= t.MAX_SPEED / 30 * 1.02)
check("those frames are recorded as the person's", t.ranges(rig.help.held) == [[2, 31]], str(t.ranges(rig.help.held)))

try:
    import mujoco

    from lerobot_teleoperator_openarm_quest.config_openarm_quest import OpenArmQuestConfig
    from lerobot_teleoperator_openarm_quest.ik_driver import _anchored_pose, build_kinematics
    config = OpenArmQuestConfig()
    model = build_kinematics(config.ik_xml if hasattr(config, "ik_xml") else t.__dict__.get("XML", None) or
                             __import__("lerobot_robot_openarm_umeow.common", fromlist=["x"]).DEFAULT_IK_XML, "home", config.ik_args).setup.model
except ImportError as e:
    print(f"SKIP  the same motion as the teleop ({e})")
else:
    data, worst = mujoco.MjData(model), [0.0, 0.0]
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_ee_control_point")

    def teleop_hand(q):
        for i, v in enumerate(q):
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"openarm_right_joint{i + 1}")
            data.qpos[model.jnt_qposadr[j]] = v
        mujoco.mj_forward(model, data)
        return data.site_xpos[site].copy(), Rotation.from_matrix(data.site_xmat[site].reshape(3, 3))

    rng = np.random.default_rng(0)
    for _ in range(6):
        rig = Rig()
        rig.take()
        place, turn = rng.uniform(-0.02, 0.02, 3), rng.uniform(-0.15, 0.15, 3)
        first, reference = rig.quest.msg, reference_pose(rig.quest.msg)
        for _ in range(40):
            rig.quest.send(place, turn)
            rig.tick()
        p0, r0 = teleop_hand(near[RIGHT])
        base = np.array([*p0, *r0.as_quat()[[3, 0, 1, 2]]])
        goal = _anchored_pose(base, mapped_controller_poses(first, reference)[0], mapped_controller_poses(rig.quest.msg, reference)[0], t.SCALE)
        p1, r1 = teleop_hand([rig.last[MOTOR_KEYS[i]] for i in RIGHT])
        worst[1] = max(worst[1], math.degrees((Rotation.from_quat(goal[[4, 5, 6, 3]]).inv() * r1).magnitude()))
        # The teleop turns about its own point of the hand, this about the fingertips; so compare how the fingertips moved.
        tip = r0.inv().apply(RIGHT_HAND(torch.tensor(near[RIGHT])).numpy()[:3, 3] - p0)
        shift = r1.apply(tip) + p1 - r0.apply(tip) - p0
        worst[0] = max(worst[0], float(np.abs(shift - (goal[:3] - p0)).max()) * 1e3)
    check("same directions and turns as the Quest teleop", worst[0] < 0.3 and worst[1] < 0.3, f"{worst[0]:.2f} mm, {worst[1]:.2f} deg off")

# --- pushing against something
rig = Rig(blocked=True)
rig.take()
for i in range(60):
    rig.quest.send(place=(0, -0.005 * i, 0))
    rig.tick()
lead = np.linalg.norm((hand(rig.last) - RIGHT_HAND(torch.tensor(near[RIGHT])).numpy())[:3, 3])
check("a blocked hand is pushed at most LEAD ahead", 0.029 < lead < 0.0305, f"{lead * 1e3:.1f} mm after 30 cm of controller motion")
rig.quest.send(place=(0, -0.295 + 0.01, 0))
rig.tick(), rig.tick()
less = np.linalg.norm((hand(rig.last) - RIGHT_HAND(torch.tensor(near[RIGHT])).numpy())[:3, 3])
check("turning back works at once", abs(lead - less - 0.005) < 5e-4, f"{less * 1e3:.1f} mm after 1 cm back")

# --- trouble
rig = Rig()
rig.take()
for _ in range(10):
    rig.quest.send(place=(0, 0, 0.01))
    rig.tick()
still = hand(rig.last)
rig.quest.at -= 0.5  # no packet for half a second
rig.tick()
check("no packets: the hand stands still", np.array_equal(hand(rig.last), still) and rig.help.engaged)
rig.quest.send(place=(0, 0, 0.09))
rig.tick()
check("packets again: it goes on from there, without the motion in between", np.abs(hand(rig.last) - still).max() < 1e-6)
rig.quest.send(place=(0, 0.2, 0.09))
rig.tick(), rig.tick()
check("a jump of the controller is ignored", np.abs(hand(rig.last) - still).max() < 1e-6)
rig.quest.send(place=(0.05, 0.2, 0.09), vr=2)
rig.tick()
check("lost tracking: it stands still", np.abs(hand(rig.last) - still).max() < 1e-6)
plan = as_dict(near + 0.02)
rig.quest.at -= 1.1
for _ in range(20):
    rig.tick(plan)
check("no packets for over a second: GR00T drives again", rig.sent[-1] is plan and not rig.help.engaged)
rig.quest.send()
rig.tick(plan)
check("and the grip, still held, is no new press", rig.sent[-1] is plan)

# --- joints at or beyond their limits, as GR00T commands them in the battery runs (joint 3, 6 and 7)
low, high = RIGHT_HAND.limits.numpy().T
pose = lambda q: RIGHT_HAND(torch.tensor(q)).numpy()  # noqa: E731
starts = []
for beyond in (0.0, 0.1):
    for changed in ({2: low[2] - beyond}, {2: high[2] + beyond}, {5: low[5] - beyond}, {5: high[5] + beyond}, {6: low[6] - beyond},
                    {2: low[2] - beyond, 5: high[5] + beyond}):
        starts.append(near[RIGHT].copy())
        starts[-1][list(changed)] = list(changed.values())
worst, least, fastest, turned = 0.0, 1.0, 0.0, 0.0
for start in starts:
    whole = near.copy()
    whole[RIGHT] = start
    rig = Rig(start=whole)
    rig.help.anywhere = True
    for _ in range(5):
        rig.take() if not rig.sent else (rig.quest.send(), rig.tick())
    worst = max(worst, 1e3 * t.apart(pose(start), hand(rig.last))[0])
    for direction in np.vstack([np.eye(3), -np.eye(3)]):
        q, goal = start, pose(start)
        goal[:3, 3] += 0.015 * direction
        for _ in range(8):
            here = pose(q)
            q = t.joints_for(t.limited(goal, here, t.MAX_SPEED / 30, t.MAX_TURN / 30)[0], q)
            fastest = max(fastest, t.apart(here, pose(q))[0] * 30)
        least = min(least, float((pose(q) - pose(start))[:3, 3] @ direction / 0.015))
        turned = max(turned, math.degrees(t.apart(pose(start), pose(q))[1]))
check("a still controller does not move the hand", worst < 0.1, f"at most {worst:.2f} mm")
check("at a limit it still goes where the controller goes", least > 0.6 and turned < 3, f"at least {least:.0%} of the way, turned by {turned:.1f} deg")
check("and no faster than allowed", fastest < t.MAX_SPEED * 1.05, f"{fastest * 1e3:.0f} mm/s")

# --- giving it back
rig = Rig()
rig.take()
for _ in range(20):
    rig.quest.send(place=(0, 0.02, 0))
    rig.tick()
n = len(rig.sent)
plan = as_dict(near + 0.03)
rig.quest.send(grip=0)
for _ in range(12):
    rig.tick(plan)
gap = np.abs(np.array([[a[MOTOR_KEYS[i]] - plan[MOTOR_KEYS[i]] for i in RIGHT] for a in rig.sent[n - 1:]])).max(1)
check("let go: it glides to GR00T's plan in 0.3 s", all(a >= b for a, b in zip(gap, gap[1:])) and gap[8] > 0 and gap[10] == 0,
      str(gap.round(3)))
check("then GR00T's action passes untouched", rig.sent[-1] is plan)
check("the glide is not called the person's", t.ranges(rig.help.held)[-1][1] == n - 1, str(t.ranges(rig.help.held)))
check("no joint ever jumped", steps(rig) < 0.061, f"largest step {steps(rig):.3f} rad per tick")
rig = Rig()
rig.take()
away = near.copy()
away[RIGHT[0]] += 0.3
rig.quest.send(grip=0)
for _ in range(80):
    rig.quest.send(grip=0)
    rig.tick(as_dict(away))
path = np.stack([hand(a)[:3, 3] for a in rig.sent])
speed = np.linalg.norm(np.diff(path, axis=0), axis=1).max() * 30
check("GR00T's plan is far away: it glides there slowly", speed < t.BACK_SPEED * 1.1 and np.abs(path[-1] - hand(as_dict(away))[:3, 3]).max() < 1e-9,
      f"{speed * 1e3:.0f} mm/s over {np.linalg.norm(path[-1] - path[0]) * 1e3:.0f} mm")
rig.take()
rig.help.start()
rig.tick(open_hand)
check("a new episode starts with GR00T", not rig.help.engaged and rig.help.held == [False])
rig = Rig()
rig.take()
began = time.perf_counter()
for i in range(50):
    rig.quest.send(place=(0, 0, 0.0005 * i))
    rig.tick()
check("fast enough for a 33 ms tick", (each := (time.perf_counter() - began) / 50) < 0.012, f"{each * 1e3:.1f} ms")
check("ranges", t.ranges([0, 1, 1, 0, 0, 1]) == [[1, 2], [5, 5]] and t.ranges([]) == [])

# --- the buttons
rig, pressed = Rig(), []
rig.quest.send(grip=0, a=1)
rig.help.watch_buttons(pressed.append)
for more in ({"a": 1}, {}, {"a": 1}, {"a": 1}, {}, {"b": True}, {"rg": 1.0}, {"rg": 1.0, "x": 1}, {}, {"x": 1.0}):
    rig.quest.msg = {"rg": 0.0, **more}
    time.sleep(0.05)
rig.help.running = False
check("A, B, X answer once per press, not while the grip is held", pressed == ["1", "2", "3"], str(pressed))


# --- how an episode ended: 1, 2, 3
flat, not_flat, never = keys.LABELS.values()
listener, events = keys.init_keyboard_listener(labels=True)
written, press = [], events["press"]
press("1")
with keys.episode(events):
    press("2")
    check("a label pressed before or just after the start is not the new episode's", events["label"] is None and not events["exit_early"])
    events["_since"] -= keys.JUST_BEGUN_S
    press("3")
    check("later it ends the episode", events["label"] == never and events["exit_early"])
press("2")
check("it can be changed until it is written", events["label"] == not_flat)
events["relabel"] = written.append
press("1")
with keys.episode(events):
    press("3")
    check("and corrected after that, until the next episode has run for 3 s", written == [flat, never] and events["label"] is None
          and not events["exit_early"])
    events["_since"] -= keys.JUST_BEGUN_S
    press("1")
press("2")
check("then the new episode has its own", written == [flat, never] and events["label"] == not_flat)
if listener is not None:
    listener.stop()


# With a display there are two listeners: lerobot's hears every window, ours only this terminal. Each key must count in one of them.
class Here:
    def __init__(self, on_key):
        self.press, self.start, self.stop = on_key, lambda: None, lambda: None


anywhere = mock.Mock()
with mock.patch.multiple("lerobot.utils.keyboard_input", TerminalKeyListener=Here,
                         create_key_listener=lambda on_key, **_: setattr(anywhere, "press", on_key) or anywhere), \
        mock.patch("sys.stdin", mock.Mock(isatty=lambda: True)):
    both, events = keys.init_keyboard_listener(labels=True)
here = both._listeners[1]
with keys.episode(events):
    events["_since"] -= keys.JUST_BEGUN_S
    anywhere.press("1"), anywhere.press("enter"), here.press("right")
    quiet = events["label"] is None and not events["exit_early"]
    here.press("1")
    check("with a display, 1, 2, 3 and Enter count only in this terminal, the arrows only in the other listener",
          quiet and events["label"] == flat and events["exit_early"])


# --- what the client tells the server
class Base:
    def __init__(self):
        self.tick_observation, self.queue, self.posted = None, [], []

    def new_episode(self, services):
        pass

    def actions_available(self):
        return bool(self.queue)

    def _action_tensor_to_action_dict(self, tensor):
        return as_dict(tensor)

    def _post_observation(self, observation):
        self.posted.append(observation)

    def loop(self, observe=True):  # lerobot's control loop, one tick, with the recorder's reading before it sends
        if self.actions_available():
            self.tick_observation = (0.0, as_dict(near))
            self._action_tensor_to_action_dict(self.queue.pop(0))
        if observe:
            self._post_observation(types.SimpleNamespace())


client = t.client_class(Base)()
client.new_episode(None)
client.loop()
client.queue = [near + 1, near + 2, near + 3]
client.loop(), client.loop(observe=False), client.loop(), client.loop()
told = [None if o._openarm["sent"] is None else round(o._openarm["sent"][0] - near[0]) for o in client.posted]
check("an observation brings the command that stood when it was read", told == [None, None, 2, 3], str(told))
client.new_episode(None)
client.loop()
check("a new episode forgets the last command", client.posted[-1]._openarm == {"mode": "on", "held": False, "sent": None})
rig = Rig()
client = t.client_class(Base, rig.help)()
client.new_episode(None)
client.queue = [near] * 40
rig.quest.send(grip=0)
client.loop(), client.loop()
for i in range(20):
    rig.quest.send(place=(0, 0, 0.001 * i))
    client.loop()
check("while the person drives, the server is told", client.posted[-1]._openarm["held"] and not client.posted[0]._openarm["held"])
check("and gets the command really sent", client.posted[-1]._openarm["sent"][RIGHT[3]] != near[RIGHT[3]])

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
raise SystemExit(bool(FAILS))
