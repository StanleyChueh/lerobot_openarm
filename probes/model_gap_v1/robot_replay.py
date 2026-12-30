"""Moves the raised real arms along a recorded episode for live_urdf_sync.py --robot-replay. Only decides the next target;
the caller sends it. Rules: starts only from the raised pose, never loops or jumps, and leaves only by going back the way it came
(straight down from the middle of an episode could cross the table). Self-check: python robot_replay.py"""
import queue

import numpy as np

SPEEDS = (0.1, 0.25, 0.5)  # of the recorded speed
SLOW = 0.3  # rad/s: way in and way back, the driver's own approach speed
STUCK = 0.12  # rad between target and measured arm joint; the recordings never passed 0.09 at full speed


class RobotReplay:
    def __init__(self, rec, start: dict):
        self.rec, self.start, self.inbox = rec, dict(start), queue.Queue()  # the page writes the inbox, the main loop empties it
        self.arm = np.array([not k.endswith("8.pos") for k in rec.keys]); self.mode, self.note, self.speed, self.then_rest = "hold", "", SPEEDS[1], False; self.limit = STUCK
        self._load(0)

    def _load(self, ep: int):
        """Start pose, a slow lead-in, then the joints the arms really had (not the commands: on the way down to the
        table those were up to 17 mm lower than the arms got, and slow playback could reach them)."""
        rows = self.rec.joints[ep]; a = np.array([self.start[k] for k in self.rec.keys]); gap = np.abs(rows[0] - a)
        assert self.starts_raised(ep), f"episode {ep} does not start at the raised pose"
        n = int(np.ceil(gap.max() / SLOW * self.rec.fps)) + 1; self.lead = n
        self.ep, self.u, self.path = ep, 0.0, np.vstack([a + (rows[0] - a) * i / n for i in range(n)] + [rows])

    def starts_raised(self, ep: int) -> bool:
        return bool(np.abs(self.rec.joints[ep][0] - [self.start[k] for k in self.rec.keys])[self.arm].max() < 0.25)

    @property
    def home(self) -> bool:
        return self.u == 0.0

    def at(self, u: float) -> np.ndarray:
        i = min(int(u), len(self.path) - 2); return self.path[i] + (u - i) * (self.path[i + 1] - self.path[i])

    def back(self, then_rest=False):
        self.mode, self.note, self.then_rest, self.limit = "back", "", then_rest, None

    def _command(self, want: dict):
        cmd = want.get("cmd")
        if cmd == "stop":
            self.mode, self.then_rest = "hold", False
        elif cmd == "back":
            self.back()
        elif cmd == "play" and self.mode == "hold":
            if self.home:
                self._load(int(want["episode"]))
            self.mode, self.speed, self.note = "play", float(want["speed"]), ""

    def check(self, want: dict) -> str | None:
        """Why the page's request is refused, or None. Stop is never refused."""
        if want.get("cmd") in ("stop", "back"):
            return None
        if want.get("cmd") != "play":
            return "unknown request"
        if self.mode != "hold":
            return "already moving"
        if self.home and want.get("yes") != "YES":
            return "type YES"
        if want.get("speed") not in SPEEDS or type(want.get("episode")) is not int or not 0 <= want["episode"] < len(self.rec.joints):
            return "no such episode or speed"
        if not self.home and (want["episode"] != self.ep or self.u >= len(self.path) - 1):
            return "go back to the raised pose first"
        if self.home and not self.starts_raised(want["episode"]):
            return "this episode does not start at the raised pose"
        return None

    def step(self, dt: float, measured: dict | None, fault: str | None) -> dict:
        """The next target. measured None = the read failed: stand still this tick."""
        while not self.inbox.empty():
            self._command(self.inbox.get())
        dt = min(dt, 0.1)  # a stalled loop must not become a jump
        if fault and self.mode != "hold":
            self.mode, self.note, self.then_rest = "hold", f"Stopped by the driver: {fault}", False
        elif measured is not None and self.mode != "hold":
            off = np.abs(self.at(self.u) - [measured[k] for k in self.rec.keys]) * self.arm; j = int(off.argmax())
            self.limit = STUCK if self.mode == "play" else self.limit or max(STUCK, off[j] + 0.1)  # a stuck arm may back out: its gap must only not grow
            if off[j] > self.limit:
                self.mode, self.note, self.then_rest = "hold", f"Stopped: {self.rec.keys[j][:3]} is {np.degrees(off[j]):.0f} deg from its target (touching something?)", False
        if self.mode != "hold" and measured is not None:
            go = dt * self.rec.fps * (self.speed if self.mode == "play" else -1.0); here = self.at(self.u)
            slow = self.mode == "back" or self.u < self.lead
            for _ in range(12):  # halve the step until no arm joint is faster than allowed
                u = float(np.clip(self.u + go, 0.0, len(self.path) - 1))
                if not slow or np.abs(self.at(u) - here)[self.arm].max() <= SLOW * dt:
                    break
                go /= 2
            self.u = 0.0 if u < 1e-3 else u
            if self.u in (0.0, len(self.path) - 1.0):
                self.mode = "hold"
        return dict(zip(self.rec.keys, self.at(self.u).tolist()))

    def info(self) -> dict:
        return {"name": self.rec.name, "episodes": len(self.rec.joints), "episode": self.ep, "frame": max(0, int(self.u) - self.lead), "frames": len(self.rec.joints[self.ep]), "mode": self.mode,
                "home": self.home, "end": self.u >= len(self.path) - 1, "note": self.note}


if __name__ == "__main__":
    from types import SimpleNamespace as NS
    keys = [f"{p}J{i}.pos" for i in range(1, 9) for p in "RL"]; t = np.arange(90)[:, None] / 90; J = 0.03 + np.sin(3 * t) * np.linspace(-0.6, 0.6, 16)
    r = RobotReplay(NS(keys=keys, fps=30, joints=[J, J + 1.0], name="made up"), {k: 0.0 for k in keys}); arm = r.arm
    play = {"cmd": "play", "episode": 0, "speed": 0.5, "yes": "YES"}
    for bad in ({**play, "yes": "yes"}, {**play, "speed": 1.0}, {**play, "episode": 2}, {**play, "episode": 1}, {**play, "episode": True}, {**play, "episode": -1}, {}, {"cmd": "jump"}):
        assert r.check(bad), bad
    now = [r.step(1 / 30, dict.fromkeys(keys, 0.0), None)]; steps = []

    def run(n, dt=1 / 30, fault=None, off=0.0, read=True):
        for _ in range(n):
            m = {k: v + off for k, v in now[0].items()}; new = r.step(dt, m if read else None, fault)
            steps.append(max(abs(new[k] - now[0][k]) for k, a in zip(keys, arm) if a)); now[0] = new

    assert r.check(play) is None; r.inbox.put(play); run(40); assert r.mode == "play" and r.u > 5
    r.inbox.put({"cmd": "stop"}); run(3); u = r.u; run(20); assert r.u == u and r.mode == "hold", "stop did not hold"
    assert r.check({**play, "episode": 1}) and r.check({"cmd": "stop"}) is None
    r.inbox.put(play); run(1, dt=5.0); assert r.u - u < 2, "a stalled loop skipped frames"
    u = r.u; run(5, read=False); assert r.u == u, "moved without a reading"
    run(1, fault="motor fault"); u = r.u; run(30); assert r.u == u and "motor fault" in r.note, "went on after the fault cleared"
    r.inbox.put(play); run(2); run(1, off=0.3); u = r.u; run(10, off=0.3); assert r.u == u and "touching" in r.note
    r.inbox.put({"cmd": "back"}); run(20, off=0.3); assert r.u < u and r.mode == "back", "a stuck arm could not back out"
    u = r.u; run(3, off=0.45); assert r.mode == "hold" and u - r.u < 1, "went on backwards into something"
    r.inbox.put(play); run(600); assert r.info()["end"] and r.mode == "hold" and r.check(play), "must stay at the end, not start over"
    n = len(steps); r.back(); run(1200); assert r.home and r.mode == "hold" and all(abs(v) < 1e-9 for v in now[0].values())
    assert max(steps[n:]) <= SLOW / 30 + 1e-9 and max(steps) < 0.05, (max(steps[n:]), max(steps))
    try: r._load(1); raise SystemExit("accepted an episode that starts elsewhere")
    except AssertionError: pass
    print(f"OK: YES needed, no jump (largest step {max(steps):.3f} rad), stop, fault and contact hold, way back <= {SLOW} rad/s")
