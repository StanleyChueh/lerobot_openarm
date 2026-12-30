"""Live view: read one OpenArm arm torque-free (motors enabled at zero gain, as safe_probe.py does) and show the URDF at
those joint angles. Move the limp arm by hand; the model follows. Ctrl-C to stop (zero-gain hold, then disable, exactly
as safe_probe.py). Per-joint min/max is printed (hand-sweep a joint to its stops) and every reading goes to a CSV.
Viewers:
  default      Rerun window: free 3D + fixed front/side/top views + joint plots
  --web 8765   browser page with a SolidWorks-style view cube (click a face = orthographic view of it): http://127.0.0.1:8765
Run in your own terminal:
  cd ~/Stanley_ws/lerobot_openarm && env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/live_urdf_sync.py \
    --urdf outputs/model_replay/openarm_v1_bimanual.urdf --package-dir /home/csl/Stanley_ws --web 8765
--side both: read both arms (right on can0, left on can1), both limp; move either by hand.
Web page extras:
  body camera with the model's outline drawn on it (body_cam.json holds the lens and pose; --compare-urdf adds a blue outline)
  "raise arms" button (needs --side both): after a typed YES the lerobot driver (OpenArmUmeow) ramps to the pose every
  episode starts from and holds it; "back to rest" ramps down and lets the arms go limp again. Ctrl-C while raised also
  ramps down first; Ctrl-C DURING the way up lets the arms drop, exactly as in lerobot-record.
--fake: no CAN at all; synthetic joint motion (to check a viewer without the robot). The button moves only the model.
--replay SOURCE [--replay-frame N]: no CAN; plays recorded joints with their body-camera video (episode list, pause, frame slider
in the page; N starts paused there). SOURCE: LeRobot dataset id, Hub link or folder, or one RGB-D episode folder (recording.py).
--robot-replay SOURCE: MOVES THE REAL ARMS. After Raise the page can play an episode's recorded joints on the robot, with the live
camera picture (robot_replay.py). Rest and the first Ctrl-C go back the way the arms came; a second Ctrl-C cuts the motors at once."""
import argparse, json, math, queue, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_bridge_common import load_calibration, motor_action_to_sim_joints

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True); ap.add_argument("--package-dir", required=True)
ap.add_argument("--side", choices=["left", "right", "both"], default="right"); ap.add_argument("--port", default=None, help="one side only")
ap.add_argument("--hz", type=float, default=30.0); ap.add_argument("--calibration", default=str(ROOT / "calibration.json"))
ap.add_argument("--web", type=int, metavar="PORT"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--replay", help="web only: a recorded LeRobot dataset (id, link or folder) or RGB-D episode folder instead of the robot"); ap.add_argument("--replay-frame", type=int)
ap.add_argument("--robot-replay", help="web only: the raised REAL arms play episodes of this recording")
ap.add_argument("--camera-config", type=Path, default=Path(__file__).with_name("body_cam.json"))
ap.add_argument("--compare-urdf", help="web only: a second URDF (e.g. the uncalibrated one) drawn as a translucent ghost with the same joints")
a = ap.parse_args()
SIDES = ["right", "left"] if a.side == "both" else [a.side]  # right first: the page's offset sliders follow the first arm
assert not (a.port and len(SIDES) > 1), "--port is for one side; --side both uses can0 (right) and can1 (left)"
assert not a.replay or (a.web and a.side == "both"), "--replay needs --web and --side both"
assert not a.robot_replay or (a.web and a.side == "both" and not a.replay), "--robot-replay needs --web and --side both, and no --replay"
PRE = [s[0].upper() for s in SIDES]
NO_ROBOT = a.fake or a.replay is not None
state = {"mode": "limp", "note": "", "silent": []}  # mode: limp / moving / raised; silent: channels that stopped answering
requests = queue.Queue()  # the page only asks; the main loop alone talks to the motors
calib = load_calibration(a.calibration)
if a.replay:
    from recording import Player, Recording
    player = Player(Recording(a.replay), a.replay_frame)
if a.robot_replay:
    from recording import Recording
    from robot_replay import RobotReplay
    episodes = Recording(a.robot_replay)
run = None  # RobotReplay while the arms are raised

if a.web:  # ---- browser viewer: static page + URDF + meshes, joints pushed as server-sent events ----
    PAGE, URDF = Path(__file__).with_name("web") / "index.html", Path(a.urdf).resolve()
    PKG = (Path(a.package_dir) / "openarm_description").resolve()
    CMP = Path(a.compare_urdf).resolve() if a.compare_urdf else None
    from body_cam import BodyCam
    cam = BodyCam(a.camera_config, player.rec if a.replay else None)
    latest, cond = {"seq": 0, "msg": b""}, threading.Condition()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _file(self, p: Path, ctype: str):
            if not p.is_file():
                return self.send_error(404)
            b = p.read_bytes(); self.send_response(200); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def _bytes(self, b: bytes, ctype: str, code: int = 200):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def _recorded(self):  # /cam.jpg?ep=0&i=12: the picture that belongs to the joints the page is showing
            try:
                q = {k: int(v[0]) for k, v in parse_qs(urlsplit(self.path).query).items()}; return player.rec.picture(q["ep"], q["i"]) if min(q.values()) >= 0 else None
            except (KeyError, ValueError, IndexError):
                return None

        def do_POST(self):  # moves the robot: accept it only from this very page, never from another site open in the browser
            host = self.headers.get("Host", ""); n = int(self.headers.get("Content-Length") or 0)
            if host not in (f"127.0.0.1:{a.web}", f"localhost:{a.web}") or self.headers.get("Origin") != f"http://{host}":
                return self.send_error(403)
            body = self.rfile.read(min(n, 200)).decode(errors="replace")
            if self.path == "/replay" and a.replay:
                try:
                    player.set(json.loads(body)); return self._bytes(b"ok", "text/plain")
                except (AssertionError, ValueError, TypeError, AttributeError) as e:
                    return self._bytes(str(e).encode(), "text/plain", 400)
            if self.path == "/robot" and a.robot_replay:
                r = run
                if r is None or state["mode"] != "raised":
                    return self._bytes(b"raise the arms first", "text/plain", 409)
                try:
                    want = json.loads(body); why = r.check(want)
                except (ValueError, TypeError, AttributeError):
                    why = "unknown request"
                if why:
                    return self._bytes(why.encode(), "text/plain", 400)
                r.inbox.put(want); return self._bytes(b"ok", "text/plain", 202)
            if self.path == "/raise" and body != "YES":
                return self._bytes(b"type YES", "text/plain", 400)
            if self.path not in ("/raise", "/rest"):
                return self.send_error(404)
            if state["mode"] != {"/raise": "limp", "/rest": "raised"}[self.path] or not requests.empty():
                return self._bytes(b"busy", "text/plain", 409)
            requests.put(self.path[1:]); self._bytes(b"ok", "text/plain", 202)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/cam.jpg":
                jpg = self._recorded() if a.replay else cam.jpg; return self._bytes(jpg, "image/jpeg") if jpg else self.send_error(503)
            if path == "/info.json":
                return self._bytes(json.dumps({"urdf": URDF.name, "compare": CMP and CMP.name, "cam": cam.info()}).encode(), "application/json")
            if path == "/":
                return self._file(PAGE, "text/html; charset=utf-8")
            if path == "/robot.urdf":
                return self._file(URDF, "application/xml")
            if path.startswith("/cmp/"):  # the comparison URDF and the meshes it references relative to itself
                if CMP is None:
                    return self.send_error(404)
                if path == "/cmp/robot.urdf":
                    return self._file(CMP, "application/xml")
                p = (CMP.parent / path[5:]).resolve()
                return self._file(p, "application/octet-stream") if p.is_relative_to(CMP.parent) else self.send_error(403)
            if path.startswith("/pkg/"):
                p = (PKG / path[5:]).resolve()
                return self._file(p, "application/octet-stream") if p.is_relative_to(PKG) else self.send_error(403)
            if path != "/stream":  # anything else: a mesh referenced relative to the URDF (e.g. meshes/link1.stl)
                p = (URDF.parent / path.lstrip("/")).resolve()
                return self._file(p, "application/octet-stream") if p.is_relative_to(URDF.parent) else self.send_error(403)
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.end_headers()
            seen = 0
            try:
                while True:
                    with cond:
                        cond.wait_for(lambda: latest["seq"] > seen, timeout=2.0); seq, msg = latest["seq"], latest["msg"]
                    self.wfile.write(b"data: " + msg + b"\n\n" if seq > seen else b": keepalive\n\n"); self.wfile.flush(); seen = seq
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", a.web), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[live] open http://127.0.0.1:{a.web} in a browser", flush=True)

    def show(pos: dict, sj: dict, t: float):
        msg = json.dumps({"t": round(t, 3), "fake": NO_ROBOT, "raw": pos, "joints": sj, **state}).encode()
        with cond:
            latest["seq"] += 1; latest["msg"] = msg; cond.notify_all()
else:  # ---- Rerun viewer ----
    import pinocchio as pin, rerun as rr, rerun.blueprint as rrb

    model = pin.buildModelFromUrdf(a.urdf); data = model.createData()
    geom = pin.buildGeomFromUrdf(model, a.urdf, pin.GeometryType.VISUAL, package_dirs=[a.package_dir]); gdata = geom.createData()
    # Fixed standard views: narrow-angle virtual cameras far away (near-orthographic). Rerun 0.26 cannot place the
    # 3D eye from code; double-click a camera in the 3D view to snap to it.
    TARGET, DIST, W, H_, FOV = np.array([0.15, -0.15, 0.45]), 6.0, 1000, 800, np.radians(10)
    VIEWS = {"front": ([1, 0, 0], [0, 0, 1]), "right_side": ([0, -1, 0], [0, 0, 1]), "top": ([0, 0, 1], [1, 0, 0])}
    rr.init("openarm_live_urdf_sync")
    rr.spawn(default_blueprint=rrb.Blueprint(rrb.Horizontal(
        rrb.Vertical(rrb.Spatial3DView(origin="/world", name="free 3D"), rrb.TimeSeriesView(origin="/joints", name="joints (rad)")),
        rrb.Vertical(*[rrb.Spatial2DView(origin=f"/world/views/{v}", name=v) for v in VIEWS]))))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for v, (d, up) in VIEWS.items():  # camera axes in world: right, down, forward (RDF)
        eye = TARGET + DIST * np.array(d, float); f = (TARGET - eye) / DIST
        r = np.cross(f, up); r /= np.linalg.norm(r)
        rr.log(f"world/views/{v}", rr.Transform3D(translation=eye, mat3x3=np.column_stack([r, np.cross(f, r), f])),
               rr.Pinhole(width=W, height=H_, focal_length=W / 2 / np.tan(FOV / 2), camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.3), static=True)
    for g in geom.geometryObjects:
        b = g.geometry; tri = np.array([[(x := b.tri_indices(k))[0], x[1], x[2]] for k in range(b.num_tris)])
        c = [230, 60, 60] if any(g.name.startswith(f"openarm_{s}") for s in SIDES) else [90, 140, 220] if "body" in g.name else [170, 170, 170]
        rr.log(f"world/{g.name}", rr.Mesh3D(vertex_positions=np.asarray(b.vertices()), triangle_indices=tri, albedo_factor=c), static=True)

    def show(pos: dict, sj: dict, t: float):
        q = pin.neutral(model)
        for k, v in sj.items():
            q[model.joints[model.getJointId(k)].idx_q] = v
        pin.forwardKinematics(model, data, q); pin.updateGeometryPlacements(model, data, geom, gdata)
        rr.set_time("time", duration=t)
        for g, M in zip(geom.geometryObjects, gdata.oMg):
            rr.log(f"world/{g.name}", rr.Transform3D(translation=M.translation, mat3x3=M.rotation))
        for k, v in pos.items():
            rr.log(f"joints/{k}", rr.Scalars(v))

def to_urdf(pos: dict) -> dict:  # an unread arm is drawn at the model's zero
    return motor_action_to_sim_joints({**{f"{x}J{i}.pos": 0.0 for x in "RL" for i in range(1, 9)}, **pos}, calib)

REST = [-0.036, -0.0113, -0.1448, -0.0212, 0.0784, -0.0242, -0.173, -1.3056]  # right-arm rest read, 2026-12-01 20:06
arms = []  # limp arms: (side, prefix, arm, tap)
robot = None  # the lerobot driver while the arms are raised; it and `arms` are never live together
seen = {}  # channel -> last time it answered
SILENT_S = 1.0  # a channel quiet for this long is shown as "no answer": its last position (0.0 if it never spoke) is not a reading
NEAR_REST = 0.4  # rad; "back to rest" returns to where the arms were when raised, so only start from hanging arms
t0 = time.perf_counter(); now = lambda: time.perf_counter() - t0


class FakeRobot:  # same calls as OpenArmUmeow, no hardware
    is_connected = False

    def connect(self):
        self.pos = {f"{p}J{i}.pos": v for p in "RL" for i, v in enumerate(REST[:7] + [0.0], 1)}; self.rest = dict(self.pos)
        self.start_action = {**{k: 0.0 for k in self.pos}, "RJ4.pos": math.pi / 2, "LJ4.pos": math.pi / 2, "RJ8.pos": -1.298, "LJ8.pos": 1.2121}
        self._ramp(self.start_action); self.is_connected = True

    def _ramp(self, goal):
        a0 = dict(self.pos)
        for i in range(1, 61):
            self.pos = {k: a0[k] + i / 60 * (goal[k] - a0[k]) for k in a0}; draw(self.pos, now()); time.sleep(1 / 30)

    def get_observation(self):
        return dict(self.pos)

    def send_action(self, action):
        self.pos = dict(action)

    def disconnect(self):
        self._ramp(self.rest); self.is_connected = False


def make_robot():
    if a.fake:
        return FakeRobot()
    from lerobot_robot_openarm_umeow.openarm_umeow import OpenArmUmeow, OpenArmUmeowConfig

    class Raised(OpenArmUmeow):  # the unchanged driver; it only also shows the joints while it ramps
        ticks = 0

        def _hw_send_action(self, action, target_vel):
            out = super()._hw_send_action(action, target_vel); self.ticks += 1
            if state["mode"] == "moving" and self.ticks % 5 == 0:
                try:
                    draw({k: float(v) for k, v in self._hw_get_observation().items()}, now())
                except Exception:  # a glitched read or a closed page must never interrupt the ramp
                    pass
            return out

    import safe_probe as sp
    return Raised(OpenArmUmeowConfig(id="live_urdf_sync", right_port=sp.DEFAULT_PORT_FOR_SIDE["right"], left_port=sp.DEFAULT_PORT_FOR_SIDE["left"],
                                     assume_yes=True))  # the YES was typed in the page


def limp_connect():
    if NO_ROBOT:
        return
    import openarm_can as oa
    import safe_probe as sp  # reuse its torque-free connect / read / shutdown unchanged
    seen.clear()
    for side, p in zip(SIDES, PRE):
        port = a.port or sp.DEFAULT_PORT_FOR_SIDE[side]; tap = None
        if sp.can_monitor is not None:
            ch = {rid: f"{p}J{i + 1}" for i, rid in enumerate(sp.RECV_IDS)}; ch[sp.GRIPPER_RECV_ID] = f"{p}J8"
            tap = sp.can_monitor.CanFeedbackMonitor(port, ch); seen.update({c: now() for c in ch.values()} if tap.available else {})
        arms.append((side, p, oa.OpenArm(port, True), tap)); sp.safe_connect(arms[-1][2], write_ctrl_mode=False)  # listed first: a half-done connect still gets disabled
        print(f"[live] {side} arm on {port}: motors at zero gain (limp). Move it by hand.", flush=True)


def limp_release():
    while arms:
        import safe_probe as sp
        side, _, arm, tap = arms.pop()
        try:
            sp.hold_neutral(arm); time.sleep(0.1)
        except Exception:
            print(f"WARNING: {side} neutral hold failed -- verify motor power manually.")
        try:
            arm.disable_all(); print(f"[live] {side} motors disabled.")
        except Exception:
            print(f"WARNING: {side} disable_all() failed -- verify motor power manually / cut power at the source.")
        if tap is not None:
            tap.close()


def read_limp(t: float) -> dict:
    if a.replay:
        pos = player.step(t); state["replay"] = player.now
        return pos
    if a.fake:
        v = list(REST); v[3] = 0.2 + 0.15 * math.sin(t); v[5] = 0.3 * math.sin(0.7 * t); v[0] = 0.2 * math.sin(0.4 * t)
        return {f"{p}J{i}.pos": x for p in PRE for i, x in enumerate(v, 1)}
    import safe_probe as sp
    pos = {}
    for _, p, arm, tap in arms:
        pos.update(sp.read_positions(arm, p, tap=tap))
        if tap is not None and tap.available:
            quiet = tap.pending(); seen.update({c: t for c in tap.channels.values() if c not in quiet})
    state["silent"] = [c for c, last in seen.items() if t - last > SILENT_S]
    return pos


def draw(pos: dict, t: float):
    pos = {k: v for k, v in pos.items() if k in keys}; show(pos, to_urdf(pos), t)


def raise_arms(pos: dict):
    global robot, run
    far = max((k for k in pos if not k.endswith("8.pos")), key=lambda k: abs(pos[k]))
    why = ("start the tool with --side both" if a.side != "both" else "a replay cannot move the robot" if a.replay
           else f"no answer from {', '.join(state['silent'])}: check that arm's power and CAN cable" if state["silent"]
           else f"{far[:3]} is {math.degrees(pos[far]):+.0f} deg from hanging; let both arms hang down first" if abs(pos[far]) > NEAR_REST else None)
    if why:
        state["note"] = f"Not raised: {why}."; print(f"[live] {state['note']}", flush=True); return
    state.update(mode="moving", note="Raising both arms..."); draw(pos, now()); limp_release(); robot = make_robot()
    try:
        robot.connect()
    except Exception as e:  # the driver has already disabled whatever it enabled
        print(f"[live] raise failed: {e}", flush=True); robot = None
        state.update(mode="limp", note=f"Not raised: {str(e).splitlines()[0]}"); limp_connect(); return
    try:
        run = RobotReplay(episodes, robot.start_action) if a.robot_replay else None
    except Exception as e:  # the arms are up and powered: ramp down, never just let go
        print(f"[live] cannot play {a.robot_replay}: {e}", flush=True); lower_arms(); state["note"] = f"Lowered again: {e}"; return
    state.update(mode="raised", note="Raised and holding.")


def hold(dt: float) -> dict:
    """One tick with the arms up: read, send the next target, return the measured joints."""
    global misses
    pos = None
    try:
        pos = {k: float(v) for k, v in robot.get_observation().items() if k in keys}; misses = 0
    except RuntimeError as e:  # one unsettled read: keep holding; a lasting failure ends the session
        misses += 1; print(f"[live] read failed while holding ({misses}/10): {e}", flush=True)
    robot.send_action(run.step(dt, pos, getattr(robot, "_fault", None)) if run else robot.start_action)
    if run:
        state["robot"] = run.info(); state["note"] = run.note or "Raised and holding."
    return pos


def way_back():
    """After Ctrl-C in the middle of an episode: back to the raised pose first. If something blocks it, hold until the second Ctrl-C."""
    print("[live] going back to the raised pose first. A second Ctrl-C cuts the motors at once (the arms drop).", flush=True)
    run.back(); told, last = "", now()
    while not run.home:
        t = now(); pos = hold(t - last); last = t
        if pos:
            draw(pos, t)
        why = "the joints cannot be read" if misses >= 10 else run.note
        if (run.mode == "hold" or misses >= 10) and not run.home and why != told:
            told = why; print(f"[live] {told}. Holding. Support both arms, then press Ctrl-C again to cut the motors.", flush=True)
        time.sleep(max(0.0, t + 1 / a.hz - now()))


def lower_arms():
    global robot, run
    if run and not run.home:  # the main loop calls again once the arms are back at the raised pose
        run.back(then_rest=True); return
    run = None; state.pop("robot", None)
    state.update(mode="moving", note="Going back to rest..."); robot.disconnect(); robot = None
    state.update(mode="limp", note=""); limp_connect()


PLAUSIBLE = 3.2  # rad; same bound as safe_probe.PLAUSIBLE_ARM_JOINT_RANGE (the ~-12.47 rad read glitch is far outside)
lo, hi = {}, {}  # per-joint min/max over the session
keys = [f"{p}J{i}.pos" for p in PRE for i in range(1, 9)]
try:
    limp_connect()
    print("[live] Ctrl-C to stop." + (" No CAN: nothing is sent to the robot." if NO_ROBOT else ""), flush=True)
    out = ROOT / "outputs/model_gap_probe" / f"live_{a.side}_{time.strftime('%Y%m%d_%H%M%S')}{'_fake' if a.fake else ''}.csv"
    out = Path("/dev/null") if a.replay else out  # a replay is no new reading
    out.parent.mkdir(parents=True, exist_ok=True)
    log = open(out, "w"); log.write("t," + ",".join(keys) + (",episode,frame,moving," + ",".join(f"target_{k}" for k in keys) if a.robot_replay else "") + "\n")
    n = bad = misses = 0; last = now()
    while True:
        t = now()
        if robot is None:
            pos = read_limp(t)
        else:
            pos = hold(t - last) or pos
            if misses >= 10:
                raise RuntimeError("the arms' joints could not be read 10 times in a row")
            if run and run.home and run.then_rest:
                lower_arms(); last = now(); continue
        last = t
        if all(abs(pos[f"{p}J{i}.pos"]) < PLAUSIBLE for p in PRE for i in range(1, 8)):
            draw(pos, t); n += 1
            good = {k: pos[k] for k in keys if k[:3] not in state["silent"]}  # never log a silent channel's 0.0 as a reading
            log.write(f"{t:.4f}," + ",".join(f"{good[k]:.5f}" if k in good else "nan" for k in keys)
                      + (f",{run.ep},{run.info()['frame']},{int(run.mode != 'hold')}," + ",".join(f"{v:.5f}" for v in map(dict(zip(run.rec.keys, run.at(run.u))).get, keys)) if run else "," * (3 + len(keys)) if a.robot_replay else "") + "\n")
            for k, v in good.items():
                lo[k] = min(lo.get(k, v), v); hi[k] = max(hi.get(k, v), v)
        else:
            bad += 1  # skip the frame, never draw it
        if (n + bad) % int(5 * a.hz) == 0:
            print(f"[live] {n} frames, {bad} glitched skipped" + (f" | NO ANSWER: {' '.join(state['silent'])}" if state["silent"] else "") + " | min/max deg: " + "  ".join(
                f"{k[:3]} {np.degrees(lo[k]):+.1f}/{np.degrees(hi[k]):+.1f}" for k in keys if k in lo and not k.startswith(("RJ8", "LJ8"))), flush=True)
        if not requests.empty():
            {"raise": lambda: raise_arms(pos), "rest": lower_arms}[requests.get()]()
        time.sleep(max(0.0, t + 1 / a.hz - now()))
except KeyboardInterrupt:
    print("\n[live] stopping")
    if lo:
        print("[live] session min / max (rad):"); [print(f"  {k}: {lo[k]:+.4f} / {hi[k]:+.4f}") for k in lo]
        print(f"[live] every reading saved to {out}")
finally:
    if robot is not None:  # raised, or interrupted on the way: the driver ramps down and disables
        try:
            if robot.is_connected:
                if run and not run.home:
                    way_back()
                robot.disconnect()
            elif hasattr(robot, "_disable_arms"):
                robot._report_disable_failures(robot._disable_arms())
        except BaseException:  # a second Ctrl-C: skip the ramp, but never leave the motors on
            if hasattr(robot, "_disable_arms"):
                robot._report_disable_failures(robot._disable_arms())
            raise
    limp_release()
    if a.web:
        cam.stop()
