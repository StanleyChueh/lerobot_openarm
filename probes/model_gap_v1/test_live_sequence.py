"""Robot-free check of live_urdf_sync.py's motor sequence: CAN, motors and the lerobot driver are stand-ins that only
record what was asked of them. Run: env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/test_live_sequence.py [--mid-ramp | --robot-replay | --wrong-start]"""
import json, os, runpy, signal, sys, tempfile, threading, time, types, urllib.error, urllib.request
from pathlib import Path

HERE, PORT = Path(__file__).resolve().parent, 8797
URL, events, sim = f"http://127.0.0.1:{PORT}", [], types.SimpleNamespace(silent=set(), fail=False, bent=0.0, slow=False, pos=None, sent=[], fault=None)
KEYS = [f"{p}J{i}.pos" for p in "RL" for i in range(1, 9)]


class Arm:
    def __init__(self, port, fd): self.port = port
    def disable_all(self): events.append(f"disable {self.port}")


class Tap:
    available = True
    def __init__(self, port, channels): self.channels = channels
    def pending(self): return [c for c in self.channels.values() if c[0] in sim.silent]
    def close(self): pass


class Driver:
    is_connected = False
    _fault = property(lambda self: sim.fault)
    def __init__(self, cfg): self.start_action = {k: 0.0 for k in KEYS}; sim.pos = dict(self.start_action)
    def _hw_send_action(self, a, v): pass
    def _hw_get_observation(self): return {k: 0.1 for k in KEYS}
    def connect(self):
        events.append("driver connect")
        if sim.fail: raise RuntimeError("channel never answered")
        for _ in range(100 if sim.slow else 10): self._hw_send_action({}, {}); time.sleep(0.03 if sim.slow else 0)  # the ramp, which also refreshes the page
        self.is_connected = True
    def get_observation(self): return dict(sim.pos)
    def send_action(self, a):
        sim.sent.append(dict(a)); sim.pos = dict(a); what = "hold" if not any(a.values()) else "away"
        if events[-1] != what: events.append(what)
    def disconnect(self): events.append("driver down"); self.is_connected = False
    def _disable_arms(self): events.append("driver disable"); return []
    def _report_disable_failures(self, f): pass


sp = types.ModuleType("safe_probe"); sp.DEFAULT_PORT_FOR_SIDE = {"left": "can1", "right": "can0"}; sp.RECV_IDS = list(range(0x11, 0x18)); sp.GRIPPER_RECV_ID = 0x18
sp.can_monitor = types.SimpleNamespace(CanFeedbackMonitor=Tap); sp.safe_connect = lambda arm, write_ctrl_mode: events.append(f"limp {arm.port}")
sp.hold_neutral = lambda arm: None; sp.read_positions = lambda arm, p, tap=None: {k: (sim.bent if k == "RJ4.pos" else 0.0) for k in KEYS if k[0] == p}
oa = types.ModuleType("openarm_can"); oa.OpenArm = Arm
drv = types.ModuleType("lerobot_robot_openarm_umeow.openarm_umeow"); drv.OpenArmUmeow = Driver; drv.OpenArmUmeowConfig = lambda **k: k
sys.modules.update({"safe_probe": sp, "openarm_can": oa, "lerobot_robot_openarm_umeow": types.ModuleType("lerobot_robot_openarm_umeow"), drv.__name__: drv})


def post(path, body="", origin="same"):
    origin = URL if origin == "same" else origin
    try:
        return urllib.request.urlopen(urllib.request.Request(URL + path, body.encode(), {"Origin": origin} if origin else {}), timeout=3).status
    except urllib.error.HTTPError as e:
        return e.code


def status():
    with urllib.request.urlopen(URL + "/stream", timeout=5) as r:
        while not (line := r.readline()).startswith(b"data: "):
            pass
        return json.loads(line[6:])


def wait(cond, what):
    end = time.time() + 6
    while time.time() < end:
        if cond(m := status()):
            return m
    raise AssertionError(f"timed out: {what}; last {m['mode']} / {m['note']} / {events}")


def client():
    try:
        if MID_RAMP:  # second run of this file: stop on the way up
            time.sleep(1.0); sim.slow = True; post("/raise", "YES"); wait(lambda m: m["mode"] == "moving" and m["raw"]["RJ1.pos"] == 0.1, "page follows the ramp")
            events.append("Ctrl-C"); os.kill(os.getpid(), signal.SIGINT); return
        time.sleep(1.0); wait(lambda m: m["mode"] == "limp", "start")
        if WRONG:
            i = len(events); post("/raise", "YES"); wait(lambda m: "Lowered again" in m["note"] and m["mode"] == "limp", "unusable recording lowers the arms"); e = events[i:]; assert e.index("driver connect") < e.index("driver down") < e.index("limp can0"), e
            events.append("Ctrl-C"); return os.kill(os.getpid(), signal.SIGINT)
        if ROBOT:
            play = lambda **k: post("/robot", json.dumps({"cmd": "play", "episode": 0, "speed": 0.5, "yes": "YES", **k})); cmd = lambda c: post("/robot", json.dumps({"cmd": c}))
            assert play() == 409, "played with limp arms"
            post("/raise", "YES"); wait(lambda m: m["mode"] == "raised", "raised"); body = json.dumps({"cmd": "play", "episode": 0, "speed": 0.5, "yes": "YES"})
            assert post("/robot", body, None) == 403 and post("/robot", body, "http://evil.example") == 403, "another site could move the robot"
            assert play(yes="") == 400 and play(speed=1.0) == 400 and play(episode=1) == 400 and "away" not in events
            assert play() == 202; wait(lambda m: m["robot"]["frame"] > 10, "arms play"); assert cmd("stop") == 202; m = wait(lambda m: m["robot"]["mode"] == "hold", "stop"); time.sleep(.3); assert status()["robot"]["frame"] == m["robot"]["frame"]
            play(); wait(lambda m: m["robot"]["mode"] == "play", "goes on"); sim.fault = "motor fault"; wait(lambda m: "motor fault" in m["note"], "fault stops it"); sim.fault = None; time.sleep(.3); assert status()["robot"]["mode"] == "hold", "went on by itself after the fault"
            i = len(events); assert post("/rest") == 202; wait(lambda m: m["mode"] == "limp", "rest from the middle"); e = events[i:]; assert e.index("hold") < e.index("driver down"), e
            post("/raise", "YES"); wait(lambda m: m["mode"] == "raised", "raised again"); play(); wait(lambda m: m["robot"]["frame"] > 10, "plays again"); events.append("Ctrl-C"); return os.kill(os.getpid(), signal.SIGINT)
        assert post("/raise", "YES", None) == 403 and post("/raise", "YES", "http://evil.example") == 403, "another site could move the robot"
        assert post("/raise", "yes") == 400 and post("/rest") == 409 and "driver connect" not in events
        sim.silent = {"L"}; m = wait(lambda m: len(m["silent"]) == 8, "left arm reported silent")
        post("/raise", "YES"); wait(lambda m: "no answer from LJ1" in m["note"], "raise refused: silent arm"); sim.silent = set(); wait(lambda m: not m["silent"], "arm back")
        sim.bent = 1.0; time.sleep(.2); post("/raise", "YES"); wait(lambda m: "RJ4 is +57 deg from hanging" in m["note"], "raise refused: arm not hanging"); sim.bent = 0.0; time.sleep(.2)
        assert "driver connect" not in events, events
        sim.fail = True; post("/raise", "YES"); wait(lambda m: "never answered" in m["note"] and m["mode"] == "limp", "failed raise goes back to limp"); sim.fail = False
        i = len(events); assert post("/raise", "YES") == 202; wait(lambda m: m["mode"] == "raised", "raised"); assert post("/raise", "YES") == 409
        assert events[i:i + 3] == ["disable can1", "disable can0", "driver connect"], events[i:]
        i = len(events); assert post("/rest") == 202; wait(lambda m: m["mode"] == "limp", "lowered"); assert [e for e in events[i:] if e != "hold"] == ["driver down", "limp can0", "limp can1"], events[i:]
        post("/raise", "YES"); wait(lambda m: m["mode"] == "raised", "raised again"); events.append("Ctrl-C")
    except BaseException as e:
        failure.append(e)
    os.kill(os.getpid(), signal.SIGINT)


WRONG = "--wrong-start" in sys.argv; ROBOT = "--robot-replay" in sys.argv; MID_RAMP = "--mid-ramp" in sys.argv; PORT += MID_RAMP + 2 * ROBOT + 3 * WRONG; URL = f"http://127.0.0.1:{PORT}"; failure = []; cfg = Path(tempfile.mkdtemp()) / "cam.json"  # a camera that does not exist: the page must work without it
cfg.write_text(json.dumps({**json.loads((HERE / "body_cam.json").read_text()), "device": "/dev/none"}))
sys.argv = ["live_urdf_sync.py", "--urdf", __file__, "--package-dir", str(HERE), "--side", "both", "--web", str(PORT), "--camera-config", str(cfg)]
if ROBOT or WRONG:  # one made-up episode: 3 s, 0.4 rad out
    import numpy as np
    ep = cfg.parent / "ep"; ep.mkdir(); t = np.arange(90) / 30; np.savez(ep / "robot_state.npz", lerobot_motor_keys=KEYS, cam_host_perf_counter_s=t, motor_host_perf_counter_s=t, observation_state_16d=0.02 + 0.5 * WRONG + 0.4 * np.sin(t)[:, None] * np.ones(16)); sys.argv += ["--robot-replay", str(ep)]
threading.Thread(target=client, daemon=True).start(); ran = runpy.run_path(str(HERE / "live_urdf_sync.py"), run_name="__main__")
ran["log"].close(); ran["out"].unlink(missing_ok=True)  # stand-in numbers must not sit among the real robot logs
if failure:
    raise failure[0]
tail = [e for e in events[events.index("Ctrl-C") + 1:] if ROBOT or e != "hold"]; assert (tail[-2:] == ["hold", "driver down"]) if ROBOT else tail == (["disable can1", "disable can0"] if WRONG else ["driver disable"] if MID_RAMP else ["driver down"]), tail
jump = max((abs(b[k] - c[k]) for b, c in zip(sim.sent, sim.sent[1:]) for k in KEYS), default=0.0); assert jump < 0.03, f"a target jumped {jump:.3f} rad"
print("OK: a recording that starts elsewhere: arms ramp down before going limp" if WRONG else "OK: robot replay: YES and own page only, stop and fault hold, Rest and Ctrl-C go back the way they came first" if ROBOT else "OK: Ctrl-C on the way up disables the motors" if MID_RAMP else "OK: silent or bent arm refused, foreign page refused, failed raise recovers, raise -> rest -> raise -> Ctrl-C ramps down")
