"""A status panel in lerobot's rerun window: episode number, phase, teleop state and safety holds.

lerobot-record tells nobody but its log what it is doing, and draws rerun with a fixed layout (one
view per camera, an observation and an action plot) that would hide anything else logged. So, from
inside the same process:

  - the phase comes from lerobot's own announcements -- log_say() logs "Recording episode N",
    "Reset the environment", "Re-record episode", "Stop recording" -- read by a logging handler, and
    from thin wrappers around LeRobotDataset.save_episode / finalize;
  - the teleop state (HELD / LIVE / RETURNING / PAUSED) and the robot's SAFETY HOLD come from
    shared.py;
  - the layout gets a "status" text view on top: lerobot's blueprint builder is wrapped, keeping its
    views unchanged below.

Everything here is best-effort display: a failure is logged once and never reaches the control loop.
It only runs when rerun is active (--display_data=true); otherwise start() does nothing.
"""

import logging
import re
import sys
import threading
import time

from .shared import ROBOT_STATE, TELEOP_STATE

logger = logging.getLogger(__name__)

ENTITY = "status"
REFRESH_S = 0.5

_PHASE_STYLE = {
    "STARTING": ("⚪", "starting"),
    "WAITING": ("⏳", "WAITING for X (not recording yet)"),
    "RECORDING": ("🔴", "RECORDING"),
    "POLICY": ("🤖", "POLICY RUNNING (recorded)"),
    "RESETTING": ("🟡", "RESETTING the scene (not recorded)"),
    "SAVING": ("💾", "SAVING"),
    "STOPPING": ("⚫", "STOPPING"),
    "FINALIZING": ("💾", "FINALIZING the dataset"),
    "SHUTDOWN": ("⚫", "returning to rest, then motors off"),
    "TELEOP": ("🟢", "teleoperating (not recording)"),
    "ROLLOUT": ("🟢", "running the policy (lerobot-rollout)"),
    "CLIENT": ("🟢", "running the policy (async robot client)"),
    "ASYNC_POLICY": ("🤖", "POLICY RUNNING (async, not recorded)"),
    "RETURNING": ("↩", "returning to the start pose"),
}
_VALID = {0: "OK", 1: "STALE", 2: "LOST"}


def _quest_lines(t: dict) -> list[str]:
    """What the Quest is sending, so a dead link or an untracked controller is visible at a glance."""
    now = time.perf_counter()
    q, age = t["quest"], (None if t["packet_t"] is None else now - t["packet_t"])
    if q is None or age is None:
        return ["**Meta Quest:** ❌ NO PACKETS -- start the Quest app; it must send to this PC (UDP 5006),"
                " and the dora dataflow must be stopped"]
    if age > 1.0:
        head = f"**Meta Quest:** ❌ packets STOPPED {age:.0f} s ago (headset asleep / app closed?)"
    else:
        head = f"**Meta Quest:** ✅ connected ({t['sender']}, last packet {age * 1000:.0f} ms ago)"

    def track(v: int) -> str:
        return ("✅ " if v == 0 else "⚠️ " if v == 1 else "❌ ") + _VALID.get(v, str(v))

    def p(xyz) -> str:
        return "-" if xyz is None else f"({xyz[0]:+.2f}, {xyz[1]:+.2f}, {xyz[2]:+.2f})"

    return [
        head,
        f"headset {track(q['v'])} · right controller {track(q['vr'])} {p(q['rc'])} ·"
        f" left controller {track(q['vl'])} {p(q['lc'])}",
        f"buttons pressed: **{' '.join(q['buttons']) or 'none'}** · triggers R {q['rt']:.2f} L {q['lt']:.2f}"
        f" · grips R {q['rg']:.2f} L {q['lg']:.2f} · sticks R ({q['rstick'][0]:+.2f}, {q['rstick'][1]:+.2f})"
        f" L ({q['lstick'][0]:+.2f}, {q['lstick'][1]:+.2f})",
    ]


_TELEOP_STYLE = {
    "HELD": "⏸ HELD at home -- press **X** to start (when WAITING for X)",
    "LIVE": "▶ LIVE -- arms follow the controllers. **X** = return home, then save · **Y** = discard",
    "RETURNING": "↩ RETURNING home slowly -- wait (after a 2nd X: still recorded, saved on arrival)",
    "PAUSED": "⛔ PAUSED -- **X** = return home and keep recording · **Y** = discard the episode",
}


EVAL_VIEW = False  # set by eval_metrics.py: the rerun layout shows the evaluation timing


def _rerun_active() -> bool:
    try:
        import rerun as rr

        return rr.get_global_data_recording() is not None
    except Exception:
        return False


def _argv_int(flag: str) -> int | None:
    for i, a in enumerate(sys.argv):
        if a.startswith(flag + "="):
            value = a.split("=", 1)[1]
        elif a == flag and i + 1 < len(sys.argv):
            value = sys.argv[i + 1]
        else:
            continue
        try:
            return int(value)
        except ValueError:
            return None
    return None


class _LerobotLogHandler(logging.Handler):
    _RECORDING = re.compile(r"^Recording episode (\d+)")

    def __init__(self, board: "StatusBoard"):
        super().__init__(level=logging.INFO)
        self._board = board

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            m = self._RECORDING.match(msg)
            if m:
                self._board.on_recording(int(m.group(1)))
            elif msg.startswith("Reset the environment"):
                self._board.set_phase("RESETTING")
            elif msg.startswith("Re-record episode"):
                self._board.note(f"episode {self._board.episode} DISCARDED -- recording it again")
            elif msg.startswith("Stop recording"):
                self._board.set_phase("STOPPING")
        except Exception:
            pass


class NetworkMonitor:
    """The top-right "network" panel: ping to the Quest, the Quest packets' extra delay, and this PC's Wi-Fi.

    Once a second: a burst of 3 pings to the Quest's address (taken from its packets) -- reported as their
    median, with the burst's worst counted as a spike when it is far above: the Quest's Wi-Fi naps between
    packets (power saving), so a lone ping mostly measures the radio waking up (100-200 ms on this setup)
    rather than the path the teleop packets take, which keep it awake at 72 Hz --, the extra one-way delay of
    the Quest's packets measured from the headset clock (quest_input.py), the packet rate; every 5 s the
    PC's link from `iw dev <iface> link`. Logged as a text panel and as two plotted series (ms), so latency
    building up over a session shows as a rising line. Display only.
    """

    ENTITY = "network"
    PLOT = "network_plot"

    def __init__(self) -> None:
        self._running = False
        self._pings: list[tuple[float, float | None, float | None]] = []  # (time, median ms, max ms), last 30 s
        self._iface: dict[str, str | None] = {}
        self._link: dict = {}
        self._link_t = 0.0
        self._packets_prev: tuple[float, int] | None = None
        self._rate = 0.0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        threading.Thread(target=self._loop, daemon=True, name="rerun-network").start()

    def stop(self) -> None:
        self._running = False

    @staticmethod
    def _run(cmd: list[str], timeout: float = 2.0) -> str:
        import subprocess

        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
        except Exception:
            return ""

    def _ping(self, ip: str) -> tuple[float | None, float | None]:
        rtts = sorted(float(v) for v in re.findall(r"time[=<]([\d.]+) ms",
                                                   self._run(["ping", "-c", "3", "-i", "0.05", "-W", "1", ip])))
        return (rtts[len(rtts) // 2], rtts[-1]) if rtts else (None, None)

    def _wifi(self, ip: str) -> dict:
        if ip not in self._iface:
            m = re.search(r" dev (\S+)", self._run(["ip", "route", "get", ip]))
            self._iface[ip] = m.group(1) if m else None
        iface = self._iface[ip]
        if not iface:
            return {}
        out = self._run(["iw", "dev", iface, "link"])
        if not out or "Not connected" in out:
            return {"iface": iface, "wired": not out}
        get = lambda pat: (re.search(pat, out).group(1) if re.search(pat, out) else None)  # noqa: E731
        return {"iface": iface, "ssid": get(r"SSID: (.+)"), "freq": get(r"freq: ([\d.]+)"),
                "signal": get(r"signal: (-?\d+) dBm"), "tx": get(r"tx bitrate: ([\d.]+) MBit/s")}

    def _loop(self) -> None:
        while self._running:
            t0 = time.perf_counter()
            try:
                self._tick(t0)
            except Exception:
                logger.debug("network panel tick failed", exc_info=True)
            time.sleep(max(0.0, 1.0 - (time.perf_counter() - t0)))

    def _tick(self, now: float) -> None:
        import rerun as rr

        snap = TELEOP_STATE.snapshot()
        ip = snap["sender"].split(":")[0] if snap["sender"] else None
        if ip:
            self._pings.append((now, *self._ping(ip)))
            self._pings = [p for p in self._pings if now - p[0] <= 30.0]
            if now - self._link_t > 5.0:
                self._link, self._link_t = self._wifi(ip), now
        if self._packets_prev is not None and now > self._packets_prev[0]:
            self._rate = (snap["packets"] - self._packets_prev[1]) / (now - self._packets_prev[0])
        self._packets_prev = (now, snap["packets"])
        net = ((snap["quest"] or {}).get("net") or {})

        rr.log(self.ENTITY, rr.TextDocument(self._render(ip, net), media_type=rr.MediaType.MARKDOWN))
        last = self._pings[-1][1] if self._pings else None
        if last is not None:
            rr.log(f"{self.PLOT}/ping_ms", rr.Scalars(last))
        if net.get("extra_ms") is not None:
            rr.log(f"{self.PLOT}/quest_packet_delay_ms", rr.Scalars(net["extra_ms"]))

    def _render(self, ip: str | None, net: dict) -> str:
        lines = ["### 📶 Network"]
        if not ip:
            return "\n\n".join(lines + ["waiting for the Quest's first packet..."])
        rtts = [r for _, r, _ in self._pings if r is not None]
        lost = sum(1 for _, r, _ in self._pings if r is None)
        spikes = sum(1 for _, r, mx in self._pings if r is not None and mx is not None and mx > max(50.0, 3 * r))
        last = self._pings[-1][1] if self._pings else None
        if last is None:
            ping = "❌ no reply"
        else:
            ping = f"{'✅' if last < 30 else '⚠️' if last < 100 else '❌'} **{last:.0f} ms**"
        loss = 100.0 * lost / len(self._pings) if self._pings else 0.0
        stats = (f" (30 s: avg {sum(rtts) / len(rtts):.0f}, max {max(rtts):.0f}, loss {loss:.0f}%,"
                 f" {spikes} Wi-Fi wake-up spikes)") if rtts else ""
        lines.append(f"**Ping to Quest** {ip}: {ping}{stats}")
        extra = net.get("extra_ms")
        if extra is not None:
            lines.append(f"**Quest packets**: {'✅' if extra < 50 else '⚠️' if extra < 150 else '❌'} **+{extra:.0f} ms**"
                         f" late vs best · {self._rate:.0f} Hz · {net.get('gaps_10s', 0)} gaps > 100 ms / 10 s")
        else:
            lines.append(f"**Quest packets**: {self._rate:.0f} Hz · {net.get('gaps_10s', 0)} gaps > 100 ms / 10 s")
        w = self._link
        if w.get("ssid"):
            sig = int(w["signal"]) if w.get("signal") else None
            bar = "" if sig is None else ("✅" if sig > -60 else "⚠️" if sig > -70 else "❌")
            ghz = f"{float(w['freq']) / 1000:.1f} GHz" if w.get("freq") else ""
            lines.append(f"**PC Wi-Fi** {w['iface']}: {w['ssid']} · {ghz} · {bar} {w.get('signal')} dBm"
                         f" · {w.get('tx') or '?'} Mbit/s")
        elif w.get("wired"):
            lines.append(f"**PC link** {w['iface']}: wired")
        return "\n\n".join(lines)


class StatusBoard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.phase = "TELEOP"
        self.phase_t = time.perf_counter()
        self.episode: int | None = None
        self.retry = False
        self.saved: int | None = None
        self.total: int | None = None
        self.records = True  # False for the async robot client: nothing is saved, so no "saved" line
        self.run_info = ""  # evaluations: policy, model and mode (eval_metrics.py)
        self.last_note = ""
        # Set by the openarm_quest record gate: lerobot's "Recording episode N" then only means "waiting
        # for X"; the gate itself announces RECORDING when it really starts.
        self.gated = False
        self._running = False
        self._thread: threading.Thread | None = None
        self._handler: _LerobotLogHandler | None = None
        self._warned = False

    # ── lifecycle ───────────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._running or not _rerun_active():
            return
        from . import auto_resume  # on a resume it rewrote num_episodes to the episodes still to add

        self.total = auto_resume.TARGET_TOTAL or _argv_int("--dataset.num_episodes")
        self._install_hooks()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="rerun-status")
        self._thread.start()
        NETWORK.start()

    def stop(self, final_phase: str | None = None) -> None:
        if final_phase:
            self.set_phase(final_phase)
            self._log()
        self._running = False
        NETWORK.stop()
        if self._handler is not None:
            logging.getLogger().removeHandler(self._handler)
            self._handler = None

    # ── events ──────────────────────────────────────────────────────────────────

    def on_recording(self, episode: int) -> None:
        with self._lock:
            self.retry = self.episode == episode and self.phase in ("RESETTING", "RECORDING")
            self.episode = episode
            if self.saved is None:
                self.saved = episode  # episodes already in the dataset (non-zero with --resume)
        command = sys.argv[0].rsplit("/", 1)[-1] if sys.argv else ""
        self.set_phase("WAITING" if self.gated else "POLICY" if "rollout" in command else "RECORDING")

    def on_saved(self, total_saved: int) -> None:
        with self._lock:
            self.saved = total_saved
        self.note(f"episode {self.episode} SAVED ({total_saved} in the dataset)")

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase, self.phase_t = phase, time.perf_counter()
        self._log()

    def note(self, text: str) -> None:
        with self._lock:
            self.last_note = text
        self._log()

    # ── rendering ───────────────────────────────────────────────────────────────

    def _render(self) -> str:
        with self._lock:
            phase, since, episode, retry = self.phase, time.perf_counter() - self.phase_t, self.episode, self.retry
            saved, total, note, run_info = self.saved, self.total, self.last_note, self.run_info
        icon, label = _PHASE_STYLE.get(phase, ("", phase))
        lines = []
        if episode is not None:
            of = f" of {total}" if total else ""
            lines.append(f"# {icon} {label} · episode {episode}{of}{' (re-record)' if retry else ''} · {since:.0f} s")
            if self.records:
                lines.append(f"saved in the dataset: **{saved if saved is not None else 0}**{of}")
        else:
            lines.append(f"# {icon} {label} · {since:.0f} s")
        if run_info:
            lines.insert(1, run_info)

        teleop = TELEOP_STATE.snapshot()
        if teleop["state"]:
            lines.extend(_quest_lines(teleop))
            style = ("⏸ HELD at home, the episode still RECORDING -- **X** = continue · **Y** = discard"
                     if teleop["state"] == "HELD" and teleop["reason"] == "in episode"
                     else _TELEOP_STYLE.get(teleop["state"], teleop["state"]))
            line = f"**Quest:** {style}"
            if teleop["state"] == "PAUSED" and teleop["reason"]:
                line += f"  \n reason: {teleop['reason']}"
            elif teleop["state"] == "LIVE" and teleop["reason"]:  # "precision x0.25" (A); B = normal
                line += f" · **{teleop['reason'].upper()}**"
            lines.append(line)
            if teleop["message"]:
                lines.append(f"teleop says: *{teleop['message']}*")
            if phase == "RESETTING":
                pending = "DISCARDED" if (teleop["last_key"] == "left" and teleop["last_key_t"] > self.phase_t - 5) else "SAVED"
                lines.append(f"episode {episode} will be **{pending}** when the reset ends"
                             + (" (Y now = discard instead)" if pending == "SAVED" else ""))

        fault = ROBOT_STATE.fault()
        if fault:
            lines.append(f"**⛔ ROBOT SAFETY HOLD:** {fault}")
        if note:
            lines.append(f"last: {note}")
        return "\n\n".join(lines)

    def _log(self) -> None:
        if not self._running:
            return
        try:
            import rerun as rr

            rr.log(ENTITY, rr.TextDocument(self._render(), media_type=rr.MediaType.MARKDOWN))
        except Exception:
            if not self._warned:
                logger.exception("rerun status panel: logging failed (display only, recording unaffected)")
                self._warned = True

    def _loop(self) -> None:
        while self._running:
            self._log()
            time.sleep(REFRESH_S)

    # ── hooks into lerobot ──────────────────────────────────────────────────────

    def _install_hooks(self) -> None:
        self._handler = _LerobotLogHandler(self)
        logging.getLogger().addHandler(self._handler)
        command = sys.argv[0].rsplit("/", 1)[-1] if sys.argv else ""
        self.set_phase("STARTING" if "record" in command else "ROLLOUT" if "rollout" in command
                       else "CLIENT" if "robot_client" in command else "TELEOP")
        _wrap_dataset(self)
        _wrap_blueprint()


def _wrap_dataset(board: StatusBoard) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if getattr(LeRobotDataset, "_openarm_status_wrapped", False):
        LeRobotDataset._openarm_status_board = board
        return
    LeRobotDataset._openarm_status_wrapped = True
    LeRobotDataset._openarm_status_board = board
    save, finalize = LeRobotDataset.save_episode, LeRobotDataset.finalize

    def save_episode(self, *args, **kwargs):
        b = LeRobotDataset._openarm_status_board
        b.set_phase("SAVING")
        out = save(self, *args, **kwargs)
        b.on_saved(self.num_episodes)
        return out

    def finalize_(self, *args, **kwargs):
        # lerobot-record finalizes twice (its video-encoding context manager on leaving the loop, then
        # record() itself); announce it once.
        if not getattr(self, "_openarm_finalize_announced", False):
            self._openarm_finalize_announced = True
            LeRobotDataset._openarm_status_board.set_phase("FINALIZING")
        return finalize(self, *args, **kwargs)

    LeRobotDataset.save_episode = save_episode
    LeRobotDataset.finalize = finalize_


def _wrap_blueprint() -> None:
    """Put a status text view above lerobot's own views (same views, same order, unchanged)."""
    import lerobot.utils.rerun_visualization as viz

    if getattr(viz, "_openarm_status_wrapped", False):
        return
    viz._openarm_status_wrapped = True

    def build_blueprint(observation_paths, action_paths, image_paths):
        import rerun.blueprint as rrb

        views = [rrb.Spatial2DView(origin=path, name=path) for path in sorted(image_paths)]
        if observation_paths:
            views.append(rrb.TimeSeriesView(name="observation", contents=sorted(observation_paths)))
        if action_paths:
            views.append(rrb.TimeSeriesView(name="action", contents=sorted(action_paths)))
        if EVAL_VIEW:  # an evaluation: its timing (eval_metrics.py) in place of the Quest's network panel
            from .eval_metrics import LIVE

            side = rrb.Vertical(
                rrb.TimeSeriesView(name="eval timing (ms)",
                                   contents=[f"{LIVE}/latency_ms", f"{LIVE}/loop_period_ms"]),
                rrb.TimeSeriesView(name="actions queued / skipped / none",
                                   contents=[f"{LIVE}/queued_actions", f"{LIVE}/skipped_actions", f"{LIVE}/no_action"]),
                row_shares=[1, 1],
            )
        else:
            side = rrb.Vertical(
                rrb.TextDocumentView(origin=NetworkMonitor.ENTITY, name="network"),
                rrb.TimeSeriesView(origin=NetworkMonitor.PLOT, name="latency (ms)"),
                row_shares=[1, 1],
            )
        top = rrb.Horizontal(rrb.TextDocumentView(origin=ENTITY, name="status"), side, column_shares=[2, 1])
        return rrb.Blueprint(rrb.Vertical(top, rrb.Grid(*views), row_shares=[1.4, 5]))

    viz._build_blueprint = build_blueprint


def _port_busy(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("0.0.0.0", port))
            return False
        except OSError:
            return True


def _old_viewer_pids() -> list[int]:
    """Rerun viewer processes of this user (any port), e.g. left open by earlier lerobot runs."""
    import os

    me, pids = os.getuid(), []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            if os.stat(f"/proc/{entry}").st_uid != me:
                continue
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            continue
        # The viewer binary (rerun_cli/rerun) or its python launcher (.../bin/rerun), started with a port.
        if any(a.rsplit("/", 1)[-1] == "rerun" for a in argv[:2]) and any(a.startswith("--port") for a in argv):
            pids.append(int(entry))
    return pids


def _close_old_viewers(port: int) -> None:
    import os
    import signal
    import time

    pids = _old_viewer_pids()
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + 3.0
    while pids and _port_busy(port) and time.time() < deadline:
        time.sleep(0.1)
    if pids:
        print(f"[openarm] closed {len(pids)} rerun viewer process(es) left from earlier runs; opening a fresh window.",
              flush=True)


def _patch_spawn() -> None:
    """lerobot opens its viewer with rr.spawn() on rerun's default port 9876, and rerun silently REUSES
    any viewer already there -- one left open (often hidden, holding old data) by an earlier session --
    and every run otherwise leaves its own window behind. So: close the rerun viewers left from earlier
    runs, then let lerobot open one fresh window on the usual port. If the port is still taken (not by a
    viewer), a free port is used instead so this session still gets its own window.
    Runs when the plugin is imported, which lerobot does before it starts rerun."""
    try:
        import rerun as rr
    except Exception:
        return
    if getattr(rr, "_openarm_spawn_patched", False):
        return
    original = rr.spawn

    def spawn(*, port: int = 9876, **kwargs):
        _close_old_viewers(port)
        if _port_busy(port):
            import socket

            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                free = s.getsockname()[1]
            print(f"[openarm] port {port} is still held by another program: opening the rerun window on {free}.",
                  flush=True)
            port = free
        return original(port=port, **kwargs)

    rr.spawn = spawn
    rr._openarm_spawn_patched = True


def default_display_for_rollout() -> None:
    """lerobot-rollout shows the rerun window by default (lerobot's default is off): every evaluation run
    opens a fresh window (old ones are closed, see _patch_spawn). --display_data=false turns it off.
    Runs when the plugin is imported, which lerobot-rollout does before it parses the command line."""
    command = sys.argv[0].rsplit("/", 1)[-1] if sys.argv else ""
    if "rollout" in command and not any(a.split("=", 1)[0] == "--display_data" for a in sys.argv[1:]):
        sys.argv.append("--display_data=true")


_patch_spawn()
NETWORK = NetworkMonitor()
BOARD = StatusBoard()
