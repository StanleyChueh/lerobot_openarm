"""Body camera from the user's URDF (r2r2r / v1.1: link openarm_body_camera, fixed joint xyz (0,0,0.758) rpy (0,0,-pi/2)).
The URDF has the mount only (no optical frame), so the RealSense bar is found in body_camera.stl: PCA of the bar region,
viewing direction = the bar axis pointing forward-down, image x along the bar, lens on the front face. The RGB lens
position ALONG the 90 mm bar is not in the URDF: candidates at the bar centre and +-35 mm.
Compares each URDF camera with the fitted cameras (pose difference) and scores both arms against the cached SAM2 masks
(same frames and silhouettes as arm_consistency.py). Intrinsics = the real RealSense (config). usage: python -I urdf_bodycam.py OUT_DIR"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pinocchio as pin
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.robot import read_mesh  # noqa: E402
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); RUNS = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs")
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", OUT / "work"); r = ctx.robot; cam0 = ctx.cam0
V = read_mesh(SB / "simbench/assets/openarm_description_v1_1/meshes/body_camera.stl") * 0.001
Rj = pin.rpy.rpyToMatrix(0, 0, -np.pi / 2); tj = np.array([0, 0, 0.758])  # openarm_body_camera_joint
W = V @ Rj.T + tj                                                       # mesh -> world (body_link0 = world)
B = W[(V[:, 2] > 0.098) & (V[:, 1] > 0.030)]; c = B.mean(0); _, _, Ax = np.linalg.svd(B - c, full_matrices=False)
along = Ax[0]; view = min((Ax[1], -Ax[1], Ax[2], -Ax[2]), key=lambda v: v[2])  # the most downward-pointing short axis
face = c + view * float(((B - c) @ view).max())
xr = cam0.R[:, 0]; along = along if along @ xr > 0 else -along           # image x as in the fitted camera (no 180 deg roll)
y = np.cross(view, along); Rc = np.stack([along, y, view], 1)             # ROS optical: x right, y down, z forward
def cam_at(off):
    k = cam0.copy(); k.R = Rc.copy(); k.t = face + along * off; return k
CANDS = {f"urdf_lens_{int(o * 1000):+d}mm": cam_at(o) for o in (-0.035, 0.0, 0.035)}
FITTED = {"isaac_mount_fit": cam0, "r16_tracks_icp": cam0.perturbed(json.loads((RUNS / "r16_openarm_tracks/openarm_pringles/calibration.json").read_text())["params7"])}
def pose_diff(a, b):
    return dict(centre_cm=round(100 * float(np.linalg.norm(a.t - b.t)), 1), rot_deg=round(float(np.degrees(np.linalg.norm(pin.log3(a.R.T @ b.R)))), 1),
                dz_cm=round(100 * float(a.t[2] - b.t[2]), 1))
pitch = lambda k: round(float(np.degrees(np.arcsin(-k.R[2, 2]))), 1)  # noqa: E731  degrees below horizontal
rows = []
for e in ctx.episodes():
    S, _ = ctx.src.arrays(e); sp = r.split(S); M = np.load(RUNS / f"r08_general_v05b/all/cache/sam2_ep{e}.npz")
    for t in range(0, len(S), 6):
        r.fk({a: sp[a][t] for a in r.arms}, {a: sp["g" + a][t] for a in r.arms})
        rows.append(({s: [P for n, o, P in r.link_points() if o == s and "link0" not in n and "link1" not in n] for s in r.arms},
                     {s: cv2.resize((M[s][t] > 0).astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST) > 0 for s in r.arms}))
def iou(k, s):
    v = []
    for pts, masks in rows:
        if masks[s].sum() <= 200: continue
        m = np.zeros((240, 320), np.uint8)
        for P in pts[s]:
            uv, z = k.project(P); ok = z > 0
            if ok.sum() >= 3: cv2.fillConvexPoly(m, cv2.convexHull((uv[ok] / 2).astype(np.float32)).astype(np.int32), 1)
        m = m > 0; v.append((m & masks[s]).sum() / max((m | masks[s]).sum(), 1))
    return round(float(np.mean(v)), 3)
R = {"bar_centre_world_m": c.round(4).tolist(), "lens_face_centre_world_m": face.round(4).tolist(), "view_dir_world": view.round(3).tolist(), "cameras": {}}
for name, k in {**FITTED, **CANDS}.items():
    R["cameras"][name] = dict(position_m=k.t.round(4).tolist(), pitch_down_deg=pitch(k), iou_R=iou(k, "R"), iou_L=iou(k, "L"),
                              vs_isaac_fit=pose_diff(k, cam0), quat_wxyz=pin.Quaternion(k.R).coeffs()[[3, 0, 1, 2]].round(5).tolist())
    print(name, R["cameras"][name], flush=True)
(OUT / "urdf_bodycam.json").write_text(json.dumps(R, indent=1))
