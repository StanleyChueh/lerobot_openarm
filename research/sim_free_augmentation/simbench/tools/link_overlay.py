"""Per-link outline of the URDF (rail-fix model) at the recorded joint angles over the real body-camera frame, for two
independently estimated body cameras. Purpose: tell a camera error (every link shifts together) from a joint / gripper
error (upstream links align, only links after one joint are off).
Cameras: "isaac" = the user's Isaac body_cam mount (= sfagen config initial camera), "r16" = R16 point tracks + contour ICP.
usage: python -I link_overlay.py OUT_DIR EPISODE FRAME [FRAME ...]"""
import json, sys
from pathlib import Path
import cv2, numpy as np
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); E = int(sys.argv[2]); FR = [int(x) for x in sys.argv[3:]]
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", OUT / "work"); r = ctx.robot
R16 = json.loads(Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/r16_openarm_tracks/openarm_pringles/calibration.json").read_text())
CAMS = {"isaac body_cam": ctx.cam0, "R16 tracks+ICP": ctx.cam0.perturbed(R16["params7"])}
_u = Path(__file__).resolve().parents[1] / "results/isaac_replay_video/urdf_camera/urdf_bodycam_pose.json"
if _u.exists():  # camera from the user's URDF mount (tools/urdf_bodycam.py)
    import pinocchio as pin
    _b = json.loads(_u.read_text()); _k = ctx.cam0.copy(); _k.t = np.array(_b["position_m"]); w, x, y, z = _b["quat_wxyz"]
    _k.R = pin.Quaternion(w, x, y, z).toRotationMatrix(); CAMS = {"isaac body_cam (fitted)": ctx.cam0, "URDF camera": _k}
# colour per link (RGB): upper arm grey-blue, forearm teal, wrist yellow/orange, hand red, fingers magenta
COL = {"link2": (120, 140, 170), "link3": (90, 160, 200), "link4": (40, 170, 160), "link5": (60, 200, 90), "link6": (240, 200, 0),
       "link7": (255, 130, 0), "hand": (230, 40, 40), "finger": (230, 60, 230)}
S, _ = ctx.src.arrays(E); F = ctx.src.decode(ctx.cfg["source"]["body_camera"], E); sp = r.split(S)
legend = list(COL.items())
for t in FR:
    r.fk({a: sp[a][t] for a in r.arms}, {a: sp["g" + a][t] for a in r.arms}); panels = []
    for cname, cam in CAMS.items():
        im = cv2.resize(F[t], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        for n, s, P in r.link_points():
            if s == "B": continue
            key = next((k for k in COL if k in n), None)
            if key is None: continue
            uv, z = cam.project(P); ok = z > 0
            if ok.sum() < 3: continue
            h = cv2.convexHull((2 * uv[ok]).astype(np.float32)).astype(np.int32)
            cv2.polylines(im, [h], True, COL[key], 3 if s == "R" else 1, cv2.LINE_AA)
        bar = np.full((40, im.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"demo {E} frame {t} | camera: {cname} | thick = right arm, thin = left arm", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (29, 36, 51), 2, cv2.LINE_AA)
        panels.append(np.vstack([bar, im]))
    leg = np.full((44, panels[0].shape[1] * 2 + 10, 3), 255, np.uint8); x = 10
    for k, c in legend:
        cv2.rectangle(leg, (x, 12), (x + 24, 32), c, -1); cv2.putText(leg, k, (x + 30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (29, 36, 51), 2, cv2.LINE_AA); x += 150
    img = np.vstack([np.hstack([panels[0], np.full((panels[0].shape[0], 10, 3), 255, np.uint8), panels[1]]), leg])
    cv2.imwrite(str(OUT / f"ep{E}_f{t:03d}_links.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("ok", OUT)
