"""Quest packets -> mink IK -> float[16] joint command, on a background thread, with safety states.

The IK is the dora pipeline's (openarm_control, configured from the dora ik node's own arguments),
ticked at a fixed rate (ik_hz) on the newest packet like the dora graph. What surrounds it is NOT a
copy of the dora ik node: the dora output was low-passed by Isaac Sim's physics and a 0.3 rad/s cap
before it reached the real arm, and without that filter its weak points move the arm directly. This
driver therefore runs an explicit state machine:

  HELD       at the home pose, grippers open, waiting for X. The command is constant.
  LIVE       the arms follow the controllers.
  RETURNING  a slow, linear ramp to the home pose (every joint <= return_speed rad/s), starting from
             the command the robot last actually executed; the grippers open on arrival -> HELD.
  PAUSED     frozen where the robot last was, after a safety trip. X returns home slowly and the episode
             KEEPS RECORDING (grippers kept, so a held object stays held), then waits at home (HELD, "in
             episode") for X to continue it from there. Y discards and returns home.

Buttons:
  X  HELD -> LIVE (anchor), when x_allowed() (lerobot-record: only while it waits for X, not while it
     resets the scene). LIVE -> RETURNING with "save on arrival": the return is part of the episode, the
     "save" decision is sent when the arms reach home, and the grippers open only after that (at once
     without a recorder; when the recorder says the episode has ended with one -- release_grippers()).
     PAUSED -> RETURNING home, still recording, grippers kept -> HELD in episode. HELD in episode -> LIVE
     (re-anchored at home; the episode continues). Ignored while RETURNING.
     Every return ends only when the ROBOT measures every arm joint within HOME_TOL_RAD of home (up to
     SETTLE_S to get there). If one is not, the terminal and rerun name it and X is refused until it
     is: no episode starts from a wrong pose, whatever the previous one did.
  Y  LIVE / PAUSED / HELD in episode: "discard the episode" at once, then RETURNING (or, already home, the
     grippers open). Ignored otherwise.
  A  LIVE: PRECISION mode -- hand motion (position and rotation) is scaled by precision_scale and the hand
     pose filtered harder (precision_min_cutoff), for fine, contact-rich work (insertion). A again: SCREW
     lock -- on top of that, only the twist about and the push along each gripper's own axis are followed.
     B: back to normal (1:1). Each switch re-anchors both hands where they are, so the arm does not jump.
     Every X -> LIVE starts at normal.
  Grip (middle finger) held, LIVE: CLUTCH -- that arm holds still while the hand moves; on release it follows
     on from where the hand is then. Ratchet a screw: twist, grip, twist back, release, twist again.
  Thumbstick left / right, LIVE: SCREWDRIVER -- that gripper twists about its own axis (the IK moves whatever
     joints that needs), its position held, the hand free meanwhile (as in the clutch); right = clockwise seen
     from behind the gripper (from above when it points down), speed by how far it is pushed, stopping where a
     joint limit stops it. On release the arm follows on from where the hand is.
  Triggers drive the grippers, LIVE only.

Safety, and why each is needed:

  - The reference pose is latched on X. The packets' rf is the headset's LIVE pose, and the headset
    hangs at the operator's neck: in the dora mapping every swing, tilt or re-localisation of it
    moves every target even when the hands are still (5 degrees at 0.5 m is 4 cm). From X to the
    next reset, targets are relative to the headset pose at that X only.
  - X anchors only on FRESH, VALID poses of both controllers, from the current packet -- never from
    a pose remembered from before (a controller that had gone to sleep or lost tracking).
  - A controller that loses tracking and gets it back is re-anchored (clutched) where it reappears,
    so the hand's untracked motion is not replayed as a jump.
  - A tracked pose moving faster than glitch_speed_mps / glitch_rot_speed_dps is never followed. One or
    two such jumps within 2 s are a tracking SNAP (the Quest re-locating a controller it had lost sight
    of, while still reporting it tracked: 49 cm / 78 deg in one 15 ms frame was seen): the jump is ignored,
    the arm holds still and the hand is re-anchored where the controller now is. glitch_pause_count of
    them within 2 s (sustained glitching, or a motion too fast to follow safely) PAUSE both arms. The speed is the change since the previous packet over the time between them, by the
    headset's own clock (packet field "t"; arrival time if absent) -- NOT a distance per processed packet:
    if this thread is delayed for a moment (e.g. the video encoders starting at the first recorded frame),
    an ordinary hand movement over that gap must not look like a jump. A gap longer than pose_fresh_s
    re-anchors the hand where it is instead (as after lost tracking): no catch-up rush either.
  - The IK follows a target step completely in a single solve, so any discontinuity becomes a joint
    jump. A raw solution that moves more than ik_jump_rad in one solve PAUSES; the shipped command is
    additionally rate-limited to max_joint_speed, and if the solution runs more than max_lead_rad
    ahead of it, that PAUSES too.
  - If the robot's own guard refuses a command (shared.ROBOT_STATE), the teleop PAUSES at the pose
    the robot holds, so the two agree and X can resume without a jump.

Output: openarm_control's driver vector, right[7 joints, finger] + left[7 joints, finger], in the IK
model's (sim) joint convention. Mapping to motor radians is the teleoperator's job.
"""

import argparse
import shlex
import threading
import time

import mujoco
import numpy as np
from openarm_control import (
    Kinematics,
    ik_params_from_args,
    register_common_args,
    register_ik_args,
    setup_from_args,
)
from lerobot_robot_openarm_umeow.diag_log import DIAG
from lerobot_robot_openarm_umeow.shared import ROBOT_STATE, TELEOP_STATE
from scipy.spatial.transform import Rotation

from .quest_input import (
    VALID_INVALID,
    VALID_OK,
    JsonUdpReceiver,
    OneEuroPoseSmoother,
    PoseDelayBuffer,
    mapped_controller_poses,
    reference_pose,
)

HELD, LIVE, RETURNING, PAUSED = "HELD", "LIVE", "RETURNING", "PAUSED"
SIDES = ("right", "left")
HOME_TOL_RAD = 0.1  # measured arm joints this close to home = at home
SETTLE_S = 3.0  # how long a return may take to settle at home before the arm is reported not there
RETURN_LEAD_RAD = 0.05  # a return waits while its command leads what the robot last executed by more than this
RETURN_LAG_WAIT_S = 1.0  # ... but only this long: a robot that runs and still cannot follow (blocked arm, guard hold)
ARM = np.r_[0:7, 8:15]  # driver-vector indices of the 14 arm joints (7 and 15 are the fingers)
GRIP = {"right": 7, "left": 15}
VALID_KEY = {"right": "vr", "left": "vl"}
GRIP_KEY = {"right": "rg", "left": "lg"}
STICK_KEY = {"right": "rsx", "left": "lsx"}  # thumbstick left/right -> screwdriver
STICK_DEADZONE = 0.15
RIGHT_GRIP_HALF_OPEN = 0.022  # temporary A-button mode: right single-finger max open (m) -> 0.044 m total jaw width
STATE_CODE = {HELD: 0, LIVE: 1, RETURNING: 2, PAUSED: 3}
_POSE = ("x", "y", "z", "qw", "qx", "qy", "qz")
_JOINTS = [f"{s}{i}" for s in ("r", "l") for i in (*range(1, 8), "g")]  # driver16 order
DIAG_COLUMNS = (["t", "tick_s", "step_s", "state", "new_packet"]
                + [f"raw_{s}_{k}" for s in ("r", "l") for k in _POSE]  # the EE target before the 1-Euro filter
                + [f"target_{s}_{k}" for s in ("r", "l") for k in _POSE]
                + [f"ik_{j}" for j in _JOINTS] + [f"cmd_{j}" for j in _JOINTS])


def _joint_name(driver_index: int) -> str:
    """Driver-vector index -> 'right J5' / 'left J2' (the dataset's RJ5 / LJ2)."""
    return f"{'right' if driver_index < 8 else 'left'} J{driver_index % 8 + 1}"


def _gripper_endpoints(model: mujoco.MjModel, side: str) -> tuple[float, float]:
    """(open, closed) finger command for one arm, read off the model (ik.py)."""
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_finger1_ctrl")
    if aid < 0:
        raise RuntimeError(f"Actuator '{side}_finger1_ctrl' not found in the IK model")
    lo, hi = (float(v) for v in model.actuator_ctrlrange[aid])
    return (lo, hi) if abs(lo) > abs(hi) else (hi, lo)


def _anchored_pose(base: np.ndarray, anchor: np.ndarray, current: np.ndarray, scale: float = 1.0,
                   screw: bool = False, rigid: bool = False) -> np.ndarray:
    """p = p_base + s (p_ctrl - p_anchor), R = R_base * (R_anchor^-1 * R_ctrl)^s (ik.py; s = motion scale).
    screw: keep only the motion along, and the twist about, the gripper axis (EE local z).
    rigid (tracked bare hands): R = (R_ctrl * R_anchor^-1)^s * R_base -- the gripper turns as if held rigidly in
    the hand as it was at the anchor, whatever the hand's own axes are (a controller's are made to match the EE's)."""
    delta_quat, inv_anchor, quat = np.empty(4), np.empty(4), np.empty(4)
    mujoco.mju_negQuat(inv_anchor, np.asarray(anchor[3:7], dtype=np.float64))
    if rigid:  # the world-frame turn, expressed in the base EE frame: R_base^-1 (R_ctrl R_anchor^-1) R_base
        world, inv_base, b = np.empty(4), np.empty(4), np.asarray(base[3:7], dtype=np.float64)
        mujoco.mju_mulQuat(world, np.asarray(current[3:7], dtype=np.float64), inv_anchor)
        mujoco.mju_negQuat(inv_base, b)
        mujoco.mju_mulQuat(quat, inv_base, world)
        mujoco.mju_mulQuat(delta_quat, quat, b)
    else:
        mujoco.mju_mulQuat(delta_quat, inv_anchor, np.asarray(current[3:7], dtype=np.float64))
    delta_p = np.asarray(current[:3], dtype=np.float64) - np.asarray(anchor[:3])
    if screw:
        # shortcut: openarm's fingers lie on the EE site's local z (measured, both arms); derive it from the
        # model if another gripper is used.
        mat = np.empty(9)
        mujoco.mju_quat2Mat(mat, np.asarray(base[3:7], dtype=np.float64))
        axis = mat.reshape(3, 3)[:, 2]
        delta_p = (delta_p @ axis) * axis
        delta_quat[1:3] = 0.0  # swing-twist: (w, 0, 0, z) is the twist about local z
        mujoco.mju_normalize4(delta_quat)
    if scale != 1.0:  # same axis, angle * scale
        rotvec = np.empty(3)
        mujoco.mju_quat2Vel(rotvec, delta_quat, 1.0)
        delta_quat[:] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mju_quatIntegrate(delta_quat, rotvec, scale)
    mujoco.mju_mulQuat(quat, np.asarray(base[3:7], dtype=np.float64), delta_quat)
    mujoco.mju_normalize4(quat)
    pose = np.empty(7, dtype=np.float32)
    pose[:3] = np.asarray(base[:3]) + scale * delta_p
    pose[3:7] = quat
    return pose


def _twisted(pose: np.ndarray, angle: float) -> np.ndarray:
    """`pose` turned by `angle` (rad) about its own tool direction (EE local -z, wrist -> tip)."""
    out = np.asarray(pose, dtype=np.float64).copy()
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, out[3:7], np.array([np.cos(angle / 2), 0.0, 0.0, -np.sin(angle / 2)]))
    out[3:7] = quat
    return out.astype(np.float32)


def _twist_angle(start: np.ndarray, pose: np.ndarray) -> float:
    """How far `pose` is twisted about `start`'s tool direction (the inverse of _twisted), in (-pi, pi]."""
    inv, rel = np.empty(4), np.empty(4)
    mujoco.mju_negQuat(inv, np.asarray(start[3:7], dtype=np.float64))
    mujoco.mju_mulQuat(rel, inv, np.asarray(pose[3:7], dtype=np.float64))
    return float(-2.0 * np.arctan2(rel[3] * np.sign(rel[0] or 1.0), abs(rel[0])))  # q ~ -q: keep w >= 0


def _pose_jump(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(position distance m, rotation angle deg) between two [x y z qw qx qy qz] poses."""
    ra = Rotation.from_quat([a[4], a[5], a[6], a[3]])
    rb = Rotation.from_quat([b[4], b[5], b[6], b[3]])
    return float(np.linalg.norm(a[:3] - b[:3])), float(np.degrees((ra.inv() * rb).magnitude()))


def build_kinematics(xml: str, keyframe: str, ik_args: str) -> Kinematics:
    """Kinematics configured from the dora ik node's own argument string, through openarm_control's
    own parsers -- so every IK parameter means exactly what it means in dataflow-vr-mujoco-ros2.yaml."""
    parser = argparse.ArgumentParser(add_help=False)
    register_common_args(parser)
    register_ik_args(parser)
    args = parser.parse_args(shlex.split(ik_args) + ["--xml", xml, "--keyframe", keyframe])
    return Kinematics(setup_from_args(args), ik_params_from_args(args))


class QuestIKDriver:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        xml: str,
        keyframe: str,
        ik_args: str,
        ik_hz: float,
        smoothing: tuple[float, float, float],
        smoothing_delay_s: float = 0.0,
        max_joint_speed: float,
        return_speed: float,
        glitch_speed_mps: float,
        glitch_rot_speed_dps: float,
        ik_jump_rad: float,
        glitch_pause_count: int = 3,
        max_lead_rad: float,
        pose_fresh_s: float,
        precision_scale: float = 0.25,
        precision_min_cutoff: float = 1.0,
        stick_twist_speed: float = 0.0,
        held_command=None,
        robot_fault=None,
        on_episode_key=None,
    ):
        self.kin = build_kinematics(xml, keyframe, ik_args)
        self.port = port
        self.keyframe = keyframe
        self.ik_hz = ik_hz
        self.max_joint_speed = max_joint_speed
        self.return_speed = return_speed
        self.glitch_speed_mps = glitch_speed_mps
        self.glitch_rot_speed_dps = glitch_rot_speed_dps
        self.glitch_pause_count = max(1, int(glitch_pause_count))
        self._glitch_times: list[float] = []  # recent jumps (perf_counter), for glitch_pause_count
        self.ik_jump_rad = ik_jump_rad
        self.max_lead_rad = max_lead_rad
        self.pose_fresh_s = pose_fresh_s
        self.precision_scale = precision_scale
        self.precision_min_cutoff = precision_min_cutoff
        self.stick_twist_speed = stick_twist_speed
        self._stick: dict[str, dict | None] = {s: None for s in SIDES}  # stick twist in progress, per arm
        self._smoothing = smoothing
        self._scale = 1.0  # hand-to-EE motion scale: 1.0 normal
        self._screw = False  # screw lock (temporarily unused while A/B control right gripper range)
        self._right_grip_half = False  # A: right gripper single-side 0..0.022 m (total 0..0.044 m); B: normal 0..0.044 m
        self._last_trigger = {s: 0.0 for s in SIDES}
        self._rigid = False  # the packets are tracked bare hands ("rigid"), latched on X (see _anchored_pose)
        self._clutched = {s: False for s in SIDES}  # grip held: that arm holds still
        # held_command() -> driver16 the robot last executed (or None); robot_fault() -> str | None;
        # on_episode_key("right" | "left"). All optional, so the driver also runs without a robot.
        self._held_command = held_command or (lambda: None)
        self._robot_fault = robot_fault or (lambda: None)
        episode_key = on_episode_key or (lambda key: None)

        def on_key(key: str) -> None:
            TELEOP_STATE.episode_key(key)
            episode_key(key)

        self._on_episode_key = on_key

        setup = self.kin.setup
        self.grip = {s: _gripper_endpoints(setup.model, s) for s in SIDES}
        home_qpos = setup.data.qpos.copy()  # ArmSetup leaves data at the keyframe
        jr, fr = setup.joint_resolver.get_driver(home_qpos, "right")
        jl, fl = setup.joint_resolver.get_driver(home_qpos, "left")
        self.home_driver = np.concatenate([np.append(jr, float(fr)), np.append(jl, float(fl))]).astype(np.float32)
        # Home always has the grippers OPEN: the robot squeezes a gripper commanded closed, and holding
        # that against its own stop while waiting for X is a sustained stall.
        for s in SIDES:
            self.home_driver[GRIP[s]] = self.grip[s][0]

        self._smoothers = {s: OneEuroPoseSmoother(*smoothing) for s in SIDES}
        self._delays = {s: PoseDelayBuffer(smoothing_delay_s) for s in SIDES}
        self._state = HELD
        self._reason = ""
        TELEOP_STATE.publish(HELD, "")
        self._ref = None  # reference pose latched on X
        self._base: dict[str, np.ndarray] = {}  # EE pose per arm at anchoring
        self._anchor: dict[str, np.ndarray] = {}  # controller pose per arm at anchoring
        self._last_raw: dict[str, np.ndarray | None] = {s: None for s in SIDES}
        self._last_raw_t: dict[str, float | None] = {s: None for s in SIDES}  # packet time of _last_raw
        self._reach = {s: {"since": None, "told": False} for s in SIDES}  # target-out-of-reach notices
        self._reach_check_t = 0.0
        self._last_target: dict[str, np.ndarray] = {}
        self._lost = {s: False for s in SIDES}
        self._gripper = {s: self.grip[s][0] for s in SIDES}
        self._ik_prev: np.ndarray | None = None
        self._return: tuple[np.ndarray, float, float, float] | None = None  # (start, progress 0..1, last tick, duration)
        self._return_robot = False  # a robot was executing commands when the return started
        self._return_lag_t0: float | None = None  # since when a running robot has lagged the return ramp
        self._buttons_prev = {"x": False, "y": False, "a": False, "b": False}
        self._last_count = 0
        self._last_t = time.perf_counter()
        self._stale_warned = False
        self._started_t = time.perf_counter()
        self._packet_warn_t = 0.0
        self._return_request: tuple[str, bool] | None = None  # (source, save), set from other threads
        self._release_request = False  # open the grippers held closed after a save (release_grippers)
        self._save_on_arrival = False
        self._recover = False  # the current return is a mid-episode recovery from PAUSED (X)
        self._episode_hold = False  # HELD at home after a recovery, the episode still recording
        self._settle_t0: float | None = None  # when the return's command reached home
        self._not_home: str | None = None  # why the arm is not verified at home (X refused meanwhile)
        # Hooks for a recorder (record_gate.py): whether X may start driving now, and whether the grippers
        # must stay as they are until the recorder confirms the saved episode has ended.
        self.x_allowed = lambda: True
        self.defer_gripper_open = False

        self._lock = threading.Lock()
        self._command = self.home_driver.copy()
        self._solves = 0
        self._failed_solves = 0
        self._diag_ik = np.full(16, np.nan)  # this tick's raw IK solution (nan: none), for diag_log.py
        self._diag_raw = {s: np.full(7, np.nan) for s in SIDES}  # this tick's unfiltered EE target
        self._diag_new_packet = False

        self.receiver = JsonUdpReceiver(host, port)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="quest-ik")
        self._thread.start()
        self._log(f"HELD at '{keyframe}' with grippers open -- press X to anchor and start driving.")

    # ── public ────────────────────────────────────────────────────────────────

    def command(self) -> np.ndarray:
        with self._lock:
            return self._command.copy()

    def request_return(self, source: str, save: bool = False) -> None:
        """Ask for the slow return home; with save=True the "save" decision is sent on arrival (as for the
        2nd X). Served on the IK thread; ignored unless LIVE or PAUSED."""
        self._return_request = (source, save)

    def release_grippers(self) -> None:
        """Open grippers held closed after a save, once the recorder has ended the episode."""
        self._release_request = True

    def status(self) -> dict:
        _, packet_t, packets = self.receiver.latest()
        with self._lock:
            return {
                "state": self._state,
                "reason": self._reason,
                "live": self._state == LIVE,
                "packets": packets,
                "packet_age_s": None if packet_t is None else time.perf_counter() - packet_t,
                "solves": self._solves,
                "failed_solves": self._failed_solves,
            }

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        self.receiver.close()
        TELEOP_STATE.publish(None, "")

    # ── loop ──────────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        period = 1.0 / self.ik_hz
        next_t = time.perf_counter()
        prev_t = next_t
        while self._running:
            t0 = time.perf_counter()
            try:
                self._step()
            except Exception as e:
                self._pause(f"internal error {e!r}")
            if DIAG.enabled and self._state != HELD:
                self._diag_tick(t0, t0 - prev_t, time.perf_counter() - t0)
            prev_t = t0
            next_t += period
            remaining = next_t - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            elif remaining < -period:
                next_t = time.perf_counter()

    def _step(self) -> None:
        msg, msg_t, count = self.receiver.latest()
        now = time.perf_counter()
        dt = min(max(now - self._last_t, 0.0), 0.05)
        self._last_t = now
        new_packet = count != self._last_count
        self._last_count = count
        self._diag_new_packet = new_packet
        self._diag_ik[:] = np.nan
        fresh = msg is not None and msg_t is not None and now - msg_t < self.pose_fresh_s
        if new_packet:
            self._publish_quest(msg, msg_t, count)
        self._warn_if_no_packets(now, msg_t)

        request, self._return_request = self._return_request, None
        if request and self._state in (LIVE, PAUSED):
            self._start_return(request[0], save=request[1] and self._state == LIVE)
        if self._release_request:
            self._release_request = False
            self._episode_hold = False  # the episode has ended
            if self._state == HELD:
                with self._lock:
                    for s in SIDES:
                        self._command[GRIP[s]] = self.home_driver[GRIP[s]]
                self._log("grippers opened -- press X for the next episode.")

        fault = self._robot_fault()
        if fault and self._state != PAUSED:
            self._pause(f"the robot refused a command ({fault})")

        if msg is not None and new_packet:
            for name in ("x", "y", "a", "b"):
                pressed = bool(msg.get(name, False))
                if pressed and not self._buttons_prev[name]:
                    self._on_press(name, msg, fresh, now)
                self._buttons_prev[name] = pressed

        if self._state == RETURNING:
            self._advance_return(now)
        elif self._state == HELD and self._not_home is not None and self._home_error() is None:
            self._not_home = None
            self._log("the arm is at home now (measured) -- X can start.")
        if self._state != LIVE:
            return

        if not fresh:
            if not self._stale_warned:
                self._log("no fresh Quest packets -- holding the arms where they are.")
                self._stale_warned = True
            return
        self._stale_warned = False

        for side, key in (("right", "rt"), ("left", "lt")):
            if key in msg:
                open_v, closed_v = self._grip_range(side)
                t = min(max(float(msg[key]), 0.0), 1.0)
                self._last_trigger[side] = t
                self._gripper[side] = open_v + t * (closed_v - open_v)

        raw = dict(zip(SIDES, mapped_controller_poses(msg, self._ref)))
        packet_t = float(msg["t"]) if isinstance(msg.get("t"), (int, float)) else msg_t  # headset clock if sent
        headset_lost = int(msg.get("v", VALID_OK)) == VALID_INVALID  # controllers are tracked by it
        for side in SIDES:
            pose = raw[side]
            if headset_lost or int(msg.get(VALID_KEY[side], VALID_OK)) == VALID_INVALID or pose is None:
                if not self._lost[side]:
                    self._log(f"{side} controller lost tracking -- that arm holds its last target.")
                self._lost[side] = True
                self.kin.set_target(side, self._last_target[side])  # the solver needs both arms' targets
                continue
            if float(msg.get(GRIP_KEY[side], 0.0) or 0.0) > 0.5:  # clutch: the arm holds, the hand moves freely
                if not self._clutched[side]:
                    self._clutched[side] = True
                    self._log(f"{side} grip: CLUTCH -- that arm holds; release the grip to follow on from there.")
                self.kin.set_target(side, self._last_target[side])
                continue
            if self._stick_turn(side, msg, dt):
                continue
            if self._clutched[side]:
                self._clutched[side] = False
                self._clutch(side, pose, now, base=self._last_target[side])
            elif self._lost[side]:
                # Onto the target the IK is already tracking for this arm, so the solver sees no step.
                self._clutch(side, pose, now, base=self._last_target[side])
                self._log(f"{side} controller tracked again -- re-anchored where it reappeared, no jump.")
            elif new_packet and self._last_raw_t[side] is not None and packet_t - self._last_raw_t[side] > self.pose_fresh_s:
                # A gap in packets (or in this thread): the hand's motion meanwhile is not replayed as a
                # catch-up rush -- re-anchor where it is now, as after lost tracking.
                gap_ms = (packet_t - self._last_raw_t[side]) * 1000
                self._clutch(side, pose, now, base=self._last_target[side])
                self._log(f"{side}: {gap_ms:.0f} ms without Quest packets -- re-anchored where the hand is now, no jump.")
            elif new_packet and self._last_raw[side] is not None and self._last_raw_t[side] is not None:
                dp, dr = _pose_jump(self._last_raw[side], pose)
                dt = max(packet_t - self._last_raw_t[side], 1.0 / 90.0)  # at least one headset frame
                if dp / dt > self.glitch_speed_mps or dr / dt > self.glitch_rot_speed_dps:
                    what = (f"{side} controller moved {dp * 100:.0f} cm / {dr:.0f} deg in {dt * 1000:.0f} ms"
                            f" ({dp / dt:.1f} m/s, {dr / dt:.0f} deg/s)")
                    self._glitch_times = [t for t in self._glitch_times if now - t < 2.0] + [now]
                    if len(self._glitch_times) >= self.glitch_pause_count:
                        self._pause(f"{what}: tracking glitch or too fast"
                                    + (f" ({len(self._glitch_times)} jumps in 2 s)" if len(self._glitch_times) > 1 else ""))
                        return
                    # A tracking snap: never followed. Re-anchor onto the target the IK already tracks.
                    self._clutch(side, pose, now, base=self._last_target[side])
                    self._log(f"{what}: a tracking snap -- IGNORED, the arm held still and follows on from here."
                              " Keep the controllers in the headset's view.")
            if new_packet:
                self._last_raw[side] = pose
                self._last_raw_t[side] = packet_t
                self._delays[side].push(packet_t, msg_t, pose)
            smoothed = self._smoothers[side].smooth(now, self._delays[side].sample(now, pose))
            if DIAG.enabled:
                self._diag_raw[side] = _anchored_pose(self._base[side], self._anchor[side], pose, self._scale, self._screw,
                                                      self._rigid)
            self._last_target[side] = _anchored_pose(self._base[side], self._anchor[side], smoothed, self._scale,
                                                    self._screw, self._rigid)
            self.kin.set_target(side, self._last_target[side])

        if not self.kin.ready():
            return
        result = self.kin.solve()
        if result is None:
            self._failed_solves += 1
            return
        if self._ik_prev is not None:
            steps = np.abs(result[ARM] - self._ik_prev[ARM])
            jump = float(steps.max())
            if jump > self.ik_jump_rad:
                self._pause(f"IK solution jumped {jump:.2f} rad in one solve on {_joint_name(int(ARM[np.argmax(steps)]))}"
                            " (usually the arm stretched out or the wrist aligned: a pose the IK cannot hold)")
                return
        self._ik_prev = result.copy()
        self._diag_ik[:] = result
        self._check_reach(result, now)

        with self._lock:
            cmd = self._command.copy()
        step = self.max_joint_speed * dt
        cmd[ARM] += np.clip(result[ARM] - cmd[ARM], -step, step)
        for s in SIDES:
            cmd[GRIP[s]] = self._gripper[s]
        leads = np.abs(result[ARM] - cmd[ARM])
        lead = float(leads.max())
        if lead > self.max_lead_rad:
            self._pause(f"you moved faster than the arm may follow: {_joint_name(int(ARM[np.argmax(leads)]))} fell"
                        f" {lead:.2f} rad behind (limit {self.max_joint_speed:g} rad/s per joint). Move slower, or"
                        " raise --teleop.max_joint_speed (and --robot.max_joint_speed above it)")
            return
        with self._lock:
            self._command = cmd
            self._solves += 1

    def _diag_tick(self, t0: float, tick_s: float, step_s: float) -> None:
        nan7 = np.full(7, np.nan)
        live = self._state == LIVE
        targets = [self._diag_raw[s] if live else nan7 for s in SIDES]
        targets += [self._last_target.get(s, nan7) if live else nan7 for s in SIDES]
        with self._lock:
            cmd = self._command.copy()
        DIAG.row("ik", DIAG_COLUMNS, np.concatenate([
            [t0, tick_s, step_s, STATE_CODE[self._state], float(self._diag_new_packet)],
            *targets, self._diag_ik, cmd]))

    def _stick_turn(self, side: str, msg: dict, dt: float) -> bool:
        """Thumbstick left / right: twist this gripper about its own axis like an electric screwdriver; the IK
        moves whatever joints that needs. The arm's position holds and the hand is free meanwhile (re-anchored
        on release, as after the grip clutch). True while it turns."""
        x = float(msg.get(STICK_KEY[side], 0.0) or 0.0)
        if abs(x) <= STICK_DEADZONE or not self.stick_twist_speed or self._ik_prev is None:
            self._stick[side] = None
            return False
        step = self.stick_twist_speed * np.sign(x) * min((abs(x) - STICK_DEADZONE) / (1.0 - STICK_DEADZONE), 1.0) * dt
        st = self._stick[side]
        if st is None:
            st = self._stick[side] = {"start": self._last_target[side].copy(), "theta": 0.0, "stuck": 0}
            done = 0.0
        else:
            # Twist from how far the arm HAS turned (IK result), not from the last target: at a joint limit
            # the target stays one step ahead instead of winding up past it.
            right, left = self.kin.fk_bimanual(self._ik_prev[0:8], self._ik_prev[8:16])
            raw = _twist_angle(st["start"], right if side == "right" else left)
            done = st["theta"] + (raw - st["theta"] + np.pi) % (2 * np.pi) - np.pi  # unwrapped
            st["stuck"] = st["stuck"] + 1 if abs(done - st.get("done", done - step)) < 0.25 * abs(step) else 0
            if st["stuck"] == int(0.2 * self.ik_hz):
                self._log(f"{side} stick: the gripper cannot twist further this way (joint limit) -- twist back,"
                          " or ratchet: open, twist back, close.")
        st["done"], st["theta"] = done, done + step
        self._last_target[side] = _twisted(st["start"], st["theta"])
        self.kin.set_target(side, self._last_target[side])
        self._clutched[side] = True  # on release: re-anchor where the hand is then
        return True

    def _check_reach(self, result: np.ndarray, now: float) -> None:
        """Say so (terminal + rerun panel) when an arm cannot follow its target: the IK stops short at a
        joint limit, or slows at a straight-arm / aligned-wrist (singular) pose. Display only."""
        if now - self._reach_check_t < 0.2:
            return
        self._reach_check_t = now
        right, left = self.kin.fk_bimanual(result[0:8], result[8:16])
        for side, ee in (("right", right), ("left", left)):
            gap = float(np.linalg.norm(np.asarray(ee[:3]) - np.asarray(self._last_target[side][:3])))
            r = self._reach[side]
            if gap > 0.03:
                r["since"] = r["since"] or now
                if not r["told"] and now - r["since"] > 0.5:
                    r["told"] = True
                    self._log(f"{side} arm cannot reach the target ({gap * 100:.0f} cm short): a joint limit or a"
                              " straight-arm / aligned-wrist pose -- move that hand back toward the robot.")
            else:
                if r["told"]:
                    self._log(f"{side} arm is following again.")
                r["since"], r["told"] = None, False

    # ── state changes ─────────────────────────────────────────────────────────

    def _on_press(self, name: str, msg: dict, fresh: bool, now: float) -> None:
        if name == "y":
            if self._state in (LIVE, PAUSED) or (self._state == HELD and self._episode_hold):
                self._log("Y: DISCARD the episode.")
                self._on_episode_key("left")
                if self._state == HELD:  # already home: just end the hold and open the grippers
                    self._episode_hold = False
                    with self._lock:
                        for s in SIDES:
                            self._command[GRIP[s]] = self.home_driver[GRIP[s]]
                    self._set_state(HELD, "")
                else:
                    self._start_return("Y", save=False)
            else:
                self._log(f"Y ignored: nothing to discard while {self._state}.")
        elif name in ("a", "b"):
            # Temporary override (replaces A: normal -> precision -> screw lock; B: normal):
            # A: limit right gripper single-side range to 0..0.022 m (total jaw opening 0.044..0 m across rt 0..1).
            # B: restore normal right gripper range (single-side 0..0.044 m, total jaw opening 0.088..0 m).
            half = name == "a"
            if self._state != LIVE or half == self._right_grip_half:
                return
            self._right_grip_half = half
            if "rt" in msg:
                self._last_trigger["right"] = min(max(float(msg["rt"]), 0.0), 1.0)
            open_v, closed_v = self._grip_range("right")
            self._gripper["right"] = open_v + self._last_trigger["right"] * (closed_v - open_v)
            self._set_state(LIVE, "right grip 0..0.022m" if half else "")
            self._log(
                "A: RIGHT GRIPPER half range -- single side 0..0.022 m (jaw 0.044..0 m on right trigger); B = normal."
                if half
                else "B: RIGHT GRIPPER normal range -- single side 0..0.044 m (jaw 0.088..0 m)."
            )
        elif name != "x":
            return
        elif self._state == HELD:
            if self._episode_hold or self.x_allowed():
                self._go_live(msg, fresh, now)
            else:
                self._log("X ignored: lerobot is resetting the scene -- wait for WAITING for X.")
        elif self._state == LIVE:
            self._start_return("X", save=True)
        elif self._state == PAUSED:
            self._start_return("X (recover)", save=False, recover=True)
        else:  # RETURNING
            self._log("X ignored: still returning home -- wait for HELD.")

    def _grip_range(self, side: str) -> tuple[float, float]:
        open_v, closed_v = self.grip[side]
        if side == "right" and self._right_grip_half:
            open_v = min(open_v, RIGHT_GRIP_HALF_OPEN)
        return open_v, closed_v

    def _mode(self) -> str:
        return "normal" if self._scale == 1.0 else "screw" if self._screw else "precision"

    def _set_mode(self, mode: str) -> None:
        """Motion scale, screw lock and pose filter for a mode; the caller re-anchors the hands."""
        self._scale = 1.0 if mode == "normal" else self.precision_scale
        self._screw = mode == "screw"
        min_cutoff, beta, d_cutoff = self._smoothing
        if mode != "normal":
            min_cutoff = self.precision_min_cutoff
        self._smoothers = {s: OneEuroPoseSmoother(min_cutoff, beta, d_cutoff) for s in SIDES}

    def _home_error(self) -> str | None:
        """Why the MEASURED arm is not at its commanded (home) pose, or None (also None without a robot)."""
        worst = ROBOT_STATE.tracking()
        if worst is None:
            return None
        key, commanded, measured = worst
        off = measured - commanded
        if abs(off) <= HOME_TOL_RAD:
            return None
        return f"{key} is {off:+.2f} rad from home (commanded {commanded:+.2f}, measured {measured:+.2f})"

    def _go_live(self, msg: dict, fresh: bool, now: float) -> None:
        if self._not_home is not None:
            why = self._home_error()
            if why is not None:
                self._log(f"X ignored: the arm is NOT at the reset pose -- {why}. Check that joint (a MOTOR FAULT"
                          " above? blocked? cable twisted?); X works once it is home.")
                return
            self._not_home = None
        if ROBOT_STATE.connecting:
            self._log("X ignored: the robot is still starting up (moving to home) -- press X when it is done.")
            return
        if not fresh:
            self._log("X ignored: no fresh Quest packet to anchor on.")
            return
        if self._robot_fault():
            self._log("X ignored: the robot is still holding after a refused command -- press X again.")
            return
        if int(msg.get("v", VALID_OK)) == VALID_INVALID:
            self._log("X ignored: the headset reports lost tracking.")
            return
        for side in SIDES:
            if int(msg.get(VALID_KEY[side], VALID_OK)) == VALID_INVALID:
                self._log(f"X ignored: the {side} controller is not tracked -- wake it / bring it into view.")
                return
        # Latch the reference from THIS packet; every pose until the next reset is relative to it.
        self._ref = reference_pose(msg)
        self._rigid = bool(msg.get("rigid"))
        raw = dict(zip(SIDES, mapped_controller_poses(msg, self._ref)))
        if any(raw[s] is None for s in SIDES):
            self._log("X ignored: a controller pose is missing from the packet.")
            return
        with self._lock:
            cmd = self._command.copy()
        self.kin.sync(cmd)  # the IK starts exactly at the joints being shipped
        self._set_mode("normal")  # every start is at normal
        if not self._episode_hold:
            self._right_grip_half = False
        self._last_trigger = {
            "right": min(max(float(msg.get("rt", 0.0) or 0.0), 0.0), 1.0),
            "left": min(max(float(msg.get("lt", 0.0) or 0.0), 0.0), 1.0),
        }
        self._clutched = {s: False for s in SIDES}
        for side in SIDES:
            self._clutch(side, raw[side], now, cmd)
            self._gripper[side] = float(cmd[GRIP[side]])
        self._ik_prev = None
        self._glitch_times = []
        prev = self._state
        resumed = self._episode_hold
        self._episode_hold = False
        self._set_state(LIVE, "right grip 0..0.022m" if self._right_grip_half else "")
        self._log("X: anchored " + ("at home -- the episode continues." if resumed else "from home -- the arms follow the controllers."))

    def _clutch(self, side: str, pose: np.ndarray, now: float, cmd: np.ndarray | None = None,
                base: np.ndarray | None = None) -> None:
        """Anchor one arm: from now on its EE target is `base` (default: the EE pose of `cmd`, or of the
        current command) moved by this controller's motion away from `pose`."""
        if base is None:
            if cmd is None:
                with self._lock:
                    cmd = self._command.copy()
            right, left = self.kin.fk_bimanual(cmd[0:8], cmd[8:16])
            base = right if side == "right" else left
        self._base[side] = np.asarray(base, dtype=np.float64)
        self._anchor[side] = np.asarray(pose, dtype=np.float64)
        self._smoothers[side].reset()
        self._smoothers[side].smooth(now, pose)
        self._delays[side].reset()  # playback restarts at this pose, so the anchor sees no step
        self._last_raw[side] = pose
        self._last_raw_t[side] = None  # no speed check against the packet before the anchor
        self._last_target[side] = self._base[side].astype(np.float32)
        self._lost[side] = False

    def _pause(self, reason: str) -> None:
        if self._state == PAUSED and self._reason == reason:
            return  # already paused for this; do not re-log it every tick
        held = self._held_command()
        with self._lock:
            if held is not None:
                self._command[ARM] = held[ARM]  # freeze exactly where the robot is commanded to be
            cmd = self._command.copy()
        self.kin.sync(cmd)
        self._ik_prev = None
        self._return = None
        self._set_state(PAUSED, reason)
        self._log(f"PAUSED: {reason}. X = return home and keep recording, Y = discard the episode.")

    def _start_return(self, source: str, save: bool = False, recover: bool = False) -> None:
        held = self._held_command()
        with self._lock:
            start = self._command.copy()
        if held is not None:
            start[ARM] = held[ARM]  # start from what the robot actually executed
        dist = float(np.abs(self.home_driver[ARM] - start[ARM]).max())
        duration = max(dist / self.return_speed, 0.5)
        with self._lock:
            self._command = start.copy()
        self._return = (start, 0.0, time.perf_counter(), duration)
        self._return_robot = held is not None
        self._return_lag_t0 = None
        self._settle_t0 = None
        self._save_on_arrival = save
        self._recover = recover
        self._set_state(RETURNING, source)
        self._log(f"{source}: returning home slowly ({dist:.2f} rad over {duration:.1f} s,"
                  f" <= {self.return_speed:g} rad/s)"
                  + ("; the episode is SAVED on arrival, return included." if save
                     else "; the episode keeps recording, grippers kept -- then X to continue." if recover
                     else "; grippers open on arrival."))

    def _advance_return(self, now: float) -> None:
        start, a, last_t, duration = self._return
        # The ramp advances only while the robot executes it. lerobot stops sending commands between phases --
        # after a discarded (Y) episode, its clear_episode_buffer and the next scene reset took >1 s -- and a ramp
        # that ran on by the clock meanwhile arrived as one 0.4 rad jump: the robot's guard refused it, the
        # teleop paused, and the arm stayed where Y was pressed.
        # A robot that IS running but cannot follow (an arm blocked by the can or the other arm, a guard hold) is
        # waited for only RETURN_LAG_WAIT_S: waiting on it for good left the teleop in RETURNING forever, where X and
        # Y are ignored -- the session looked frozen. The ramp then carries on and ends in the "NOT at the reset pose"
        # report below, as before.
        if a < 1.0:
            held = self._held_command()
            with self._lock:
                lead = None if held is None else float(np.abs(self._command[ARM] - held[ARM]).max())
            stalled = held is None if self._return_robot else False
            lagging = lead is not None and lead > RETURN_LEAD_RAD
            if lagging and not stalled:
                self._return_lag_t0 = now if self._return_lag_t0 is None else self._return_lag_t0
                lagging = now - self._return_lag_t0 < RETURN_LAG_WAIT_S
            else:
                self._return_lag_t0 = None
            if not stalled and not lagging:
                a = min(a + (now - last_t) / duration, 1.0)
        self._return = (start, a, now, duration)
        cmd = start.copy()
        cmd[ARM] = start[ARM] + a * (self.home_driver[ARM] - start[ARM])
        if a >= 1.0:
            cmd = self.home_driver.copy()
            keep_grippers = (self._save_on_arrival and self.defer_gripper_open) or self._recover
            if keep_grippers:  # a saved episode ends, or a recovered one waits, with the grippers as they were
                for s in SIDES:
                    cmd[GRIP[s]] = start[GRIP[s]]
                    self._gripper[s] = float(start[GRIP[s]])
            # Commanded home; arrived only once the robot MEASURES it there (or SETTLE_S has passed).
            if self._settle_t0 is None:
                self._settle_t0 = now
            why = self._home_error()
            if why is not None and now - self._settle_t0 < SETTLE_S:
                with self._lock:
                    self._command = cmd
                return
            self._settle_t0 = None
            self._not_home = why
            if why is not None:
                self._log(f"NOT at the reset pose after the return: {why}. That joint did not follow -- X is refused"
                          " until it is home.")
            self.kin.sync(cmd)
            self._return = None
            if self._recover:
                self._recover = False
                self._episode_hold = True
                self._set_state(HELD, "in episode")
                self._log("home -- the episode is still RECORDING: X = continue from here, Y = discard.")
                with self._lock:
                    self._command = cmd
                return
            self._set_state(HELD, "")
            if self._save_on_arrival:
                self._save_on_arrival = False
                self._log("home: SAVE the episode.")
                self._on_episode_key("right")
            self._log("HELD at home" + (" -- grippers open once the episode is saved." if keep_grippers
                                        else ", grippers open -- press X for the next episode."))
        with self._lock:
            self._command = cmd

    def _publish_quest(self, msg: dict, msg_t: float, count: int) -> None:
        """Summarise the newest packet for the rerun status panel."""

        def pos(key: str):
            c = msg.get(key)
            return None if c is None else tuple(round(float(c[a]), 3) for a in ("x", "y", "z"))

        def f(key: str) -> float:
            return float(msg.get(key, 0.0) or 0.0)

        quest = {
            "v": int(msg.get("v", VALID_OK)), "vr": int(msg.get("vr", VALID_OK)), "vl": int(msg.get("vl", VALID_OK)),
            "buttons": [b.upper() for b in ("x", "y", "a", "b") if msg.get(b)],
            "rt": f("rt"), "lt": f("lt"), "rg": f("rg"), "lg": f("lg"),
            "rstick": (f("rsx"), f("rsy")), "lstick": (f("lsx"), f("lsy")),
            "rc": pos("rc"), "lc": pos("lc"), "rf": pos("rf"),
            "net": self.receiver.net_stats(),
        }
        TELEOP_STATE.publish_quest(quest, count, msg_t, self.receiver.sender)

    def _warn_if_no_packets(self, now: float, msg_t: float | None) -> None:
        """Say so in the terminal, every 5 s, while the Quest is silent or its packets arrive late."""
        if now - self._packet_warn_t < 5.0:
            return
        net = self.receiver.net_stats()
        if msg_t is not None and now - msg_t <= 2.0 and (net["extra_ms"] or 0) > 150:
            self._log(f"Wi-Fi: Quest packets arrive {net['extra_ms']:.0f} ms later than at best"
                      f" ({net['gaps_10s']} gaps > 100 ms in the last 10 s) -- the arms lag by that much.")
            self._packet_warn_t = now
            return
        if msg_t is None and now - self._started_t > 3.0:
            self._log(f"NO packets from the Quest on UDP port {self.port} yet: is the Quest app running and"
                      " sending to this PC's IP and port, and is the dora dataflow stopped?")
            self._packet_warn_t = now
        elif msg_t is not None and now - msg_t > 2.0:
            self._log(f"Quest packets STOPPED {now - msg_t:.0f} s ago -- the arms hold. Headset asleep or app closed?")
            self._packet_warn_t = now

    def _set_state(self, state: str, reason: str) -> None:
        with self._lock:
            self._state, self._reason = state, reason
        TELEOP_STATE.publish(state, reason)
        DIAG.event("state", state=state, reason=reason)

    @staticmethod
    def _log(text: str) -> None:
        print(f"[openarm_quest] {text}", flush=True)
        TELEOP_STATE.log(text)
        DIAG.event(text)
