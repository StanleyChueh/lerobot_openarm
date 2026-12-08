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
--fake: no CAN at all; synthetic joint motion (to check a viewer without the robot)."""
import argparse, json, math, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_bridge_common import load_calibration, motor_action_to_sim_joints

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True); ap.add_argument("--package-dir", required=True)
ap.add_argument("--side", choices=["left", "right", "both"], default="right"); ap.add_argument("--port", default=None, help="one side only")
ap.add_argument("--hz", type=float, default=30.0); ap.add_argument("--calibration", default=str(ROOT / "calibration.json"))
ap.add_argument("--web", type=int, metavar="PORT"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--compare-urdf", help="web only: a second URDF (e.g. the uncalibrated one) drawn as a translucent ghost with the same joints")
a = ap.parse_args()
SIDES = ["right", "left"] if a.side == "both" else [a.side]  # right first: the page's offset sliders follow the first arm
assert not (a.port and len(SIDES) > 1), "--port is for one side; --side both uses can0 (right) and can1 (left)"
PRE = [s[0].upper() for s in SIDES]
calib = load_calibration(a.calibration)

if a.web:  # ---- browser viewer: static page + URDF + meshes, joints pushed as server-sent events ----
    PAGE, URDF = Path(__file__).with_name("web") / "index.html", Path(a.urdf).resolve()
    PKG = (Path(a.package_dir) / "openarm_description").resolve()
    CMP = Path(a.compare_urdf).resolve() if a.compare_urdf else None
    latest, cond = {"seq": 0, "msg": b""}, threading.Condition()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _file(self, p: Path, ctype: str):
            if not p.is_file():
                return self.send_error(404)
            b = p.read_bytes(); self.send_response(200); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            path = self.path.split("?")[0]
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
        msg = json.dumps({"t": round(t, 3), "fake": a.fake, "raw": pos, "joints": sj}).encode()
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
if a.fake:
    def read(t):
        v = list(REST); v[3] = 0.8 + 0.7 * math.sin(t); v[5] = 0.5 * math.sin(0.7 * t); v[0] = 0.4 * math.sin(0.4 * t)
        return {f"{p}J{i}.pos": x for p in PRE for i, x in enumerate(v, 1)}
    print("[live] --fake: no CAN, synthetic motion. Ctrl-C to stop.", flush=True)
else:
    import openarm_can as oa
    import safe_probe as sp  # reuse its torque-free connect / read / shutdown unchanged

    arms = []  # (side, prefix, port, arm, tap)
    for side, p in zip(SIDES, PRE):
        port = a.port or sp.DEFAULT_PORT_FOR_SIDE[side]; tap = None
        if sp.can_monitor is not None:
            ch = {rid: f"{p}J{i + 1}" for i, rid in enumerate(sp.RECV_IDS)}; ch[sp.GRIPPER_RECV_ID] = f"{p}J8"
            tap = sp.can_monitor.CanFeedbackMonitor(port, ch)
        arms.append((side, p, port, oa.OpenArm(port, True), tap))
    read = lambda t: {k: v for _, p, _, arm, tap in arms for k, v in sp.read_positions(arm, p, tap=tap).items()}

PLAUSIBLE = 3.2  # rad; same bound as safe_probe.PLAUSIBLE_ARM_JOINT_RANGE (the ~-12.47 rad read glitch is far outside)
connected = []  # arms that were enabled, so each gets the neutral hold + disable on exit
lo, hi = {}, {}  # per-joint min/max over the session
try:
    if not a.fake:
        for side, _, port, arm, _ in arms:
            connected.append(arm); sp.safe_connect(arm, write_ctrl_mode=False)  # listed first: a half-done connect still gets disabled
            print(f"[live] {side} arm on {port}: motors at zero gain (limp). Move it by hand.", flush=True)
        print("[live] Ctrl-C to stop.", flush=True)
    out = ROOT / "outputs/model_gap_probe" / f"live_{a.side}_{time.strftime('%Y%m%d_%H%M%S')}{'_fake' if a.fake else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    log = open(out, "w"); keys = [f"{p}J{i}.pos" for p in PRE for i in range(1, 9)]; log.write("t," + ",".join(keys) + "\n")
    t0 = time.perf_counter(); n = bad = 0
    while True:
        t = time.perf_counter() - t0; pos = read(t)
        if all(abs(pos[f"{p}J{i}.pos"]) < PLAUSIBLE for p in PRE for i in range(1, 8)):
            show(pos, to_urdf(pos), t); n += 1
            log.write(f"{t:.4f}," + ",".join(f"{pos[k]:.5f}" for k in keys) + "\n")
            for k in keys:
                lo[k] = min(lo.get(k, pos[k]), pos[k]); hi[k] = max(hi.get(k, pos[k]), pos[k])
        else:
            bad += 1  # skip the frame, never draw it
        if (n + bad) % int(5 * a.hz) == 0:
            print(f"[live] {n} frames, {bad} glitched skipped | min/max deg: " + "  ".join(
                f"{k[:3]} {np.degrees(lo[k]):+.1f}/{np.degrees(hi[k]):+.1f}" for k in keys if k in lo and not k.startswith(("RJ8", "LJ8"))), flush=True)
        time.sleep(max(0.0, t0 + (n + bad) / a.hz - time.perf_counter()))
except KeyboardInterrupt:
    print("\n[live] stopping")
    if lo:
        print("[live] session min / max (rad):"); [print(f"  {k}: {lo[k]:+.4f} / {hi[k]:+.4f}") for k in lo]
        print(f"[live] every reading saved to {out}")
finally:
    if not a.fake:
        for side, _, _, arm, tap in arms:
            if arm in connected:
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
