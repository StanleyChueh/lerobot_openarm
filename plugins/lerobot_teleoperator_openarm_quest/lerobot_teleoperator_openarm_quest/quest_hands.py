"""Quest HAND tracking (no controllers) as a virtual Quest: wear the headset, see through it (passthrough),
drive OpenArm with bare hands.

The Quest Browser opens a WebXR page served by this script; the page streams the headset pose and both
hands' joints here (WebSocket), and each hand goes to the openarm_quest teleop as if it were a controller held
in that hand (same UDP JSON, localhost:5006). The IK, safety states, precision / screw modes and lerobot-record
are unchanged. Close the Quest's own teleop app first: only one sender may feed the port.

    python -m lerobot_teleoperator_openarm_quest.quest_hands
    # in the Quest Browser: https://<this PC's IP>:8443 -> accept the certificate warning -> "Start"

Mapping (as with the controllers): each hand drives the robot arm on the same side, in the frame you faced
when you pressed X (yaw only: looking down at the table does not tilt it). Rotation: from X on, the gripper
turns exactly as your hand turns, as if held rigidly in it -- start with the hand as you want to work, e.g.
pointing down to screw with a down-pointing gripper. Thumb-index pinch closes that gripper. A hand the headset loses = that arm holds;
it re-anchors where the hand reappears (clutch: drop the hand out of view, move it, bring it back).

Both thumbs up for 1 s = X: start (your hands' pose then is the reference -- the gripper turns as if held
rigidly in your hand from there), and again: return home + save. Keys in this terminal: x = the controller's X (start; 2nd = return home + save; fires once BOTH hands are
tracked), y = discard, a = precision / screw lock, b = normal, Ctrl-C quits.
"""

import argparse
import asyncio
import json
import math
import os
import socket
import ssl
import subprocess
import sys
import termios
import threading
import time
import tty

import numpy as np
from aiohttp import WSMsgType, web

from .hand_camera import HoldGesture, build_packet, thumbs_up

# WebXR joint names in MediaPipe's 21-point order (MediaPipe "MCP" = WebXR phalanx-proximal), so the
# hand-frame and pinch code is the camera path's.
_FINGER = ("phalanx-proximal", "phalanx-intermediate", "phalanx-distal", "tip")
JOINTS = ["wrist", "thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip"] + [
    f"{f}-finger-{j}" for f in ("index", "middle", "ring", "pinky") for j in _FINGER]

PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<body style="font:22px sans-serif;background:#111;color:#eee;padding:30px">
<button id=go style="font-size:34px;padding:24px 40px">Start hand tracking</button><p id=st>connecting to the PC...</p>
<script>
const J = %s, st = document.getElementById('st');
let ws;
function connect() {
  ws = new WebSocket(`wss://${location.host}/ws`);
  ws.onopen = () => st.textContent = 'connected to the PC -- press Start, put the controllers down';
  ws.onclose = () => { st.textContent = 'PC connection lost, retrying...'; setTimeout(connect, 1000); };
}
connect();
if (!navigator.xr) st.textContent = 'no WebXR here: open this page in the Quest Browser over https';
document.getElementById('go').onclick = async () => {
  const s = await navigator.xr.requestSession('immersive-ar', {requiredFeatures: ['hand-tracking', 'local-floor']});
  const gl = document.createElement('canvas').getContext('webgl', {xrCompatible: true});
  s.updateRenderState({baseLayer: new XRWebGLLayer(s, gl)});
  const ref = await s.requestReferenceSpace('local-floor');
  const onFrame = (t, f) => {
    s.requestAnimationFrame(onFrame);
    gl.bindFramebuffer(gl.FRAMEBUFFER, s.renderState.baseLayer.framebuffer);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);  // draw nothing: passthrough only
    const msg = {t: t / 1000, head: null, right: null, left: null};
    const v = f.getViewerPose(ref);
    if (v) { const p = v.transform.position, o = v.transform.orientation; msg.head = [p.x, p.y, p.z, o.x, o.y, o.z, o.w]; }
    for (const src of s.inputSources) {
      if (!src.hand || !(src.handedness in msg)) continue;
      const pts = [];
      for (const n of J) {
        const jp = f.getJointPose(src.hand.get(n), ref);
        if (!jp) { pts.length = 0; break; }
        pts.push(jp.transform.position.x, jp.transform.position.y, jp.transform.position.z);
      }
      if (pts.length) msg[src.handedness] = pts;
    }
    if (ws.readyState === 1) ws.send(JSON.stringify(msg));
  };
  s.requestAnimationFrame(onFrame);
  s.onend = () => st.textContent = 'hand tracking stopped -- press Start again';
};
</script>""" % json.dumps(JOINTS)


def webxr_to_operator(v) -> np.ndarray:
    """WebXR (right-handed: x right, y up, z back) -> the controllers' Unity frame (x right, y up, z forward)."""
    return np.asarray(v, dtype=np.float64).reshape(-1, 3) * (1.0, 1.0, -1.0)


def head_reference(head) -> dict:
    """The headset pose as the packet's reference, YAW ONLY: looking down must not tilt the hand frame."""
    p = webxr_to_operator(head[:3])[0]
    q, w = np.asarray(head[3:6], dtype=np.float64), float(head[6])
    v = np.array([0.0, 0.0, -1.0])  # the headset's forward, in WebXR
    fwd = v + 2 * w * np.cross(q, v) + 2 * np.cross(q, np.cross(q, v))
    yaw = np.arctan2(fwd[0], -fwd[2])  # operator frame: x right, z forward
    return {"x": p[0], "y": p[1], "z": p[2], "qx": 0.0, "qy": float(np.sin(yaw / 2)), "qz": 0.0, "qw": float(np.cos(yaw / 2))}


def to_packet(m: dict, buttons: dict) -> dict:
    hands = {s: webxr_to_operator(m[s]) for s in ("right", "left") if m.get(s) and len(m[s]) == 3 * len(JOINTS)}
    if not m.get("head"):
        return {**build_packet(float(m["t"]), hands, buttons), "v": 2}  # headset lost: both arms hold
    return build_packet(float(m["t"]), hands, buttons, rf=head_reference(m["head"]))


# --guide: the motion-test script, shown big on the PC screen; each step's start goes into --log.
# (key, what to do, seconds -- None = until the double thumbs-up / X --, what to measure: (kind, robot axis, target))
GUIDE_STEPS = [
    ("start", "Hold both hands in your WORKING pose,\nthen BOTH THUMBS UP for 1 s", None, None),
    ("move_fwd", "RIGHT hand: FORWARD 10 cm and back", 8, ("pos", 0, 10)),
    ("move_side", "RIGHT hand: LEFT 10 cm and back", 8, ("pos", 1, 10)),
    ("move_up", "RIGHT hand: UP 10 cm and back", 8, ("pos", 2, 10)),
    ("rot_twist", "RIGHT hand: TWIST the forearm (screwdriver)\n45 deg one way, back, 45 deg the other way", 10, ("rot", 0, 45)),
    ("rot_tilt", "RIGHT hand: TILT the wrist UP / DOWN\n45 deg each way", 10, ("rot", 1, 45)),
    ("rot_swing", "RIGHT hand: SWING the wrist LEFT / RIGHT\n45 deg each way", 10, ("rot", 2, 45)),
    ("pinch", "RIGHT hand: PINCH open / close twice", 8, None),
    ("screw", "SCREW the nut, 3-4 cycles:\npinch, twist, release, twist back", 30, None),
    ("stop", "BOTH THUMBS UP for 1 s to stop", None, None),
]
STILL_S = 3.0  # "HOLD STILL" before each step, counted down 3, 2, 1
_POS_NAMES = ("forward", "left", "up")
_ROT_NAMES = ("roll (about forward)", "pitch (about left)", "yaw (about up)")


def hand_motion(packet: dict, start: tuple) -> tuple[np.ndarray, np.ndarray] | None:
    """The right hand's motion since `start` (from start_pose), in the ROBOT frame (x forward, y left, z up) --
    what the gripper is given: (position change cm, world rotation vector deg)."""
    from scipy.spatial.transform import Rotation

    from .quest_input import mapped_controller_poses

    ref, p0 = start
    p = mapped_controller_poses(packet, ref)[0] if packet.get("rc") else None
    if p is None or p0 is None:
        return None
    q = lambda v: Rotation.from_quat([v[4], v[5], v[6], v[3]])  # noqa: E731
    return (p[:3] - p0[:3]) * 100, np.degrees((q(p) * q(p0).inv()).as_rotvec())


def start_pose(packet: dict) -> tuple:
    from .quest_input import mapped_controller_poses, reference_pose

    ref = reference_pose(packet)
    return ref, (mapped_controller_poses(packet, ref)[0] if packet.get("rc") else None)


class Guide:
    """A big tkinter window walking through GUIDE_STEPS: timed steps, each after STILL_S of holding still; the
    body camera (mirrored) and, live, how far the right hand has moved / turned in the step."""

    def __init__(self, log, pending: dict, camera: dict):
        import tkinter as tk

        self.log, self.camera, self.i, self.still, self.t0 = log, camera, 0, False, time.monotonic()
        self.packet: dict | None = None  # newest packet (set by the WebSocket handler)
        self._start: tuple | None = None  # (reference, right-hand pose) at the step's start
        self.root = tk.Tk()
        self.root.title("hand tracking test")
        self.root.geometry("1600x950")
        self.root.configure(bg="black")
        self.root.bind("<Key>", lambda e: e.char.lower() in pending and pending.__setitem__(e.char.lower(), True))
        lab = lambda parent, size, fg: tk.Label(parent, font=("DejaVu Sans", size, "bold"), fg=fg,  # noqa: E731
                                                bg="black", justify="center")
        self.head, self.main, self.count = lab(self.root, 24, "gray"), lab(self.root, 40, "white"), lab(self.root, 60, "white")
        self.next = lab(self.root, 20, "gray")
        for w in (self.head, self.main, self.count, self.next):
            w.pack(pady=4)
        row = tk.Frame(self.root, bg="black")
        row.pack(pady=6)
        from .guide_pictures import write_all

        pics = write_all(os.path.expanduser("~/.cache/openarm_quest_hands/guide"), [st[0] for st in GUIDE_STEPS])
        self.pictures = {k: tk.PhotoImage(file=v) for k, v in pics.items()}
        self.picture = tk.Label(row, bg="black")
        self.picture.pack(side="left", padx=10)
        self.cam = tk.Label(row, bg="black")
        self.cam.pack(side="left", padx=10)
        side = tk.Frame(row, bg="black")
        side.pack(side="left", padx=10)
        self.meas, self.meas_all = lab(side, 64, "white"), lab(side, 18, "gray")
        self.meas.pack(pady=10)
        self.meas_all.pack()
        self.hands = lab(self.root, 22, "white")
        self.hands.pack(pady=6)
        self._img = None
        self._mark("start", "wait")

    def _mark(self, step: str, phase: str) -> None:
        if self.log:
            self.log.write(json.dumps({"pc_t": time.time(), "step": step, "phase": phase}) + "\n")

    def on_x(self) -> None:
        if self.i < len(GUIDE_STEPS) and GUIDE_STEPS[self.i][2] is None:
            self._mark(GUIDE_STEPS[self.i][0], "x")
            self.i += 1
            self.still, self.t0 = True, time.monotonic()

    def tick(self, hands: dict) -> None:
        now = time.monotonic()
        if self.i < len(GUIDE_STEPS):
            key, text, dur, _ = GUIDE_STEPS[self.i]
            if dur is not None and self.still and now - self.t0 >= STILL_S:
                self.still, self.t0 = False, now
                self._start = start_pose(self.packet) if self.packet else None  # zero = where the hand held still
                self._mark(key, "do")
            elif dur is not None and not self.still and now - self.t0 >= dur:
                self.i, self.still, self.t0 = self.i + 1, True, now
        measure = None
        if self.i >= len(GUIDE_STEPS):
            self.head.config(text="DONE")
            self.picture.config(image="")
            self.main.config(text="Ctrl-C the bridge, send Claude the log file", fg="lime")
            self.count.config(text="")
            self.next.config(text="")
        else:
            key, text, dur, measure = GUIDE_STEPS[self.i]
            self.head.config(text=f"step {self.i + 1} / {len(GUIDE_STEPS)}")
            self.picture.config(image=self.pictures.get(key, ""))
            if dur is not None and self.still:
                measure = None
                self.main.config(text="HOLD STILL", fg="orange")
                self.count.config(text=f"{math.ceil(STILL_S - (now - self.t0))}", fg="orange")
                self.next.config(text="next: " + text.replace("\n", " "))
            else:
                self.main.config(text=text, fg="lime" if dur else "cyan")
                self.count.config(text="" if dur is None else f"{max(math.ceil(dur - (now - self.t0)), 0)}", fg="lime")
                self.next.config(text="")
        self._show_measure(measure)
        self._show_camera()
        ok = lambda s: "tracked" if hands.get(s) else "NOT TRACKED"  # noqa: E731
        both = hands.get("right") and hands.get("left")
        self.hands.config(text=f"right hand: {ok('right')}    left hand: {ok('left')}", fg="white" if both else "red")
        self.root.update()

    def _show_measure(self, measure) -> None:
        motion = hand_motion(self.packet, self._start) if measure and self.packet and self._start else None
        if motion is None:
            self.meas.config(text="")
            self.meas_all.config(text="")
            return
        kind, axis, target = measure
        vals, names, unit = (motion[0], _POS_NAMES, "cm") if kind == "pos" else (motion[1], _ROT_NAMES, "deg")
        v = float(vals[axis])
        near = abs(abs(v) - target) <= 0.2 * target
        self.meas.config(text=f"{v:+.0f} {unit}", fg="lime" if near else "white")
        self.meas_all.config(text=f"target {target} {unit}, then back to 0\n\n" + "\n".join(
            f"{n}: {x:+5.1f} {unit}" for n, x in zip(names, vals)))

    def _show_camera(self) -> None:
        frame = self.camera.get("frame")
        if frame is None:
            return
        import cv2
        import tkinter as tk

        small = cv2.cvtColor(cv2.resize(cv2.flip(frame, 1), (640, 360)), cv2.COLOR_BGR2RGB)  # mirrored, like a mirror
        self._img = tk.PhotoImage(data=b"P6 640 360 255\n" + small.tobytes(), format="PPM")
        self.cam.config(image=self._img)


def record_camera(device: str, path: str, stop: threading.Event, latest: dict) -> None:
    """Record the operator-facing camera to <path>.avi, each frame's PC wall clock to <path>.frames.csv (the
    log's pc_t clock), so the video lines up with the hand log frame by frame."""
    import cv2

    from .hand_camera import _open_camera

    cap = _open_camera(device, 1280, 720, 30)
    writer = None
    with open(path + ".frames.csv", "w") as times:
        times.write("frame,pc_t\n")
        n = 0
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                print(f"[quest_hands] camera {device} stopped", flush=True)
                break
            t = time.time()
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(path + ".avi", cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
            writer.write(frame)
            latest["frame"] = frame
            times.write(f"{n},{t:.4f}\n")
            n += 1
    cap.release()
    if writer is not None:
        writer.release()


def _certificate(ip_list: list[str]) -> tuple[str, str]:
    """A self-signed certificate (WebXR needs https), made once."""
    d = os.path.expanduser("~/.cache/openarm_quest_hands")
    cert, key = os.path.join(d, "cert.pem"), os.path.join(d, "key.pem")
    if not os.path.exists(cert):
        os.makedirs(d, exist_ok=True)
        san = ",".join(["DNS:localhost"] + [f"IP:{ip}" for ip in ip_list])
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650", "-subj",
                        "/CN=openarm-quest-hands", "-addext", f"subjectAltName={san}", "-keyout", key, "-out", cert],
                       check=True, capture_output=True)
    return cert, key


async def serve(args) -> None:
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pending = dict.fromkeys("xyab", False)
    seen = {"frames": 0, "both": False}
    start_gesture = HoldGesture()
    log = open(args.log, "a", buffering=1) if args.log else None  # raw page messages + PC wall clock, for offline replay
    camera: dict = {}  # the newest body-camera frame, for the guide window
    guide = Guide(log, pending, camera) if args.guide else None
    stop_camera = threading.Event()
    if args.camera:
        threading.Thread(target=record_camera, args=(args.camera, os.path.splitext(args.log)[0], stop_camera, camera),
                         daemon=True).start()
        print(f"[quest_hands] recording {args.camera} -> {os.path.splitext(args.log)[0]}.avi", flush=True)
    tracked: dict = {}

    async def page(_):
        return web.Response(text=PAGE, content_type="text/html")

    async def ws_handler(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        print(f"[quest_hands] Quest connected from {request.remote}", flush=True)
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            m = json.loads(msg.data)
            if log:
                log.write(json.dumps({"pc_t": time.time(), **m}) + "\n")
            both = bool(m.get("right")) and bool(m.get("left"))
            tracked.update(right=bool(m.get("right")), left=bool(m.get("left")))
            if start_gesture.update(float(m["t"]), both and all(thumbs_up(webxr_to_operator(m[s])) for s in ("right", "left"))):
                pending["x"] = True
                print("[quest_hands] both thumbs up 1 s -> X", flush=True)
            buttons = {k: v and (k != "x" or both) for k, v in pending.items()}
            for k, fired in buttons.items():
                if fired:
                    pending[k] = False
                    print(f"[quest_hands] sent {k.upper()}", flush=True)
                    if k == "x" and guide:
                        guide.on_x()
            packet = to_packet(m, buttons)
            udp.sendto(json.dumps(packet).encode(), (args.host, args.port))
            if guide:
                guide.packet = packet
            seen["frames"] += 1
            if both != seen["both"]:
                seen["both"] = both
                print(f"[quest_hands] {'both hands tracked' if both else 'a hand is NOT tracked'}", flush=True)
        print("[quest_hands] Quest disconnected", flush=True)
        return ws

    app = web.Application()
    app.add_routes([web.get("/", page), web.get("/ws", ws_handler)])
    ips = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(*_certificate(ips))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", args.https_port, ssl_context=ctx).start()
    print("[quest_hands] open in the Quest Browser: " + "  ".join(f"https://{ip}:{args.https_port}" for ip in ips), flush=True)
    print(f"[quest_hands] -> UDP {args.host}:{args.port}. Keys here: x y a b; Ctrl-C quits.", flush=True)

    loop = asyncio.get_running_loop()
    if sys.stdin.isatty():
        def on_key():
            k = sys.stdin.read(1).lower()
            if k in pending:
                pending[k] = True
                print(f"[quest_hands] {k.upper()} pressed" + (" -- waits until both hands are tracked" if k == "x" else ""),
                      flush=True)
        loop.add_reader(sys.stdin.fileno(), on_key)
    try:
        while guide:
            guide.tick(tracked)
            await asyncio.sleep(0.05)
        await asyncio.Event().wait()
    finally:
        stop_camera.set()
        await asyncio.sleep(0.2)  # let the recorder close the video file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--https-port", type=int, default=8443)
    p.add_argument("--host", default="127.0.0.1", help="where the teleop listens (UDP)")
    p.add_argument("--port", type=int, default=5006)
    p.add_argument("--log", help="append every hand-tracking message (JSON lines) to this file")
    p.add_argument("--guide", action="store_true", help="show the motion-test steps in a window (marks them in --log)")
    p.add_argument("--camera", help="also record this operator-facing camera (e.g. /dev/video6) next to --log")
    args = p.parse_args()
    if args.camera and not args.log:
        p.error("--camera needs --log (the video is saved next to it)")
    old = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    if old:
        tty.setcbreak(sys.stdin)
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass
    finally:
        if old:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)


if __name__ == "__main__":
    main()
