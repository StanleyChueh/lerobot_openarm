"""Camera error or arm error? OpenArm Pringles, 10 real demos, rail-fix URDF at the recorded joint angles.
(1) Per-arm IoU of the model silhouette (union of per-link convex hulls) with that arm's cached SAM2 mask
    (r08_general_v05b, raw SAM2 output), for three body cameras: Isaac body_cam mount (= config initial), R16 tracks+ICP, R10 IoU fit.
(2) Fit the camera (6-DoF, intrinsics fixed) to the LEFT arm only and to the RIGHT arm only, from the Isaac mount.
    One rigid camera explains both arms -> the two fits agree; they differ -> the arms' relative pose in the model is wrong.
Half resolution (320x240) for speed. usage: python -I arm_consistency.py OUT_DIR"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import minimize
import pinocchio as pin
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
RUNS = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs")
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", OUT / "work"); r = ctx.robot; cam0 = ctx.cam0
P7 = lambda f: json.loads((RUNS / f).read_text())["params7"]  # noqa: E731
CAMS = {"isaac_mount": [0.0] * 7, "r16_tracks_icp": P7("r16_openarm_tracks/openarm_pringles/calibration.json"), "r10_iou_fit": P7("r10_railfix_v06/all/calibration.json")}
SKIP = ("link0", "link1")  # mounted at the shoulder; mostly outside the view / under the body
rng = np.random.default_rng(0); data = []
for e in ctx.episodes():
    S, _ = ctx.src.arrays(e); sp = r.split(S); M = np.load(RUNS / f"r08_general_v05b/all/cache/sam2_ep{e}.npz")
    for t in range(0, len(S), 6):
        r.fk({a: sp[a][t] for a in r.arms}, {a: sp["g" + a][t] for a in r.arms})
        pts = {s: [P for n, o, P in r.link_points() if o == s and not any(k in n for k in SKIP)] for s in r.arms}
        masks = {s: cv2.resize((M[s][t] > 0).astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST) > 0 for s in r.arms}
        data.append(dict(e=int(e), t=t, pts=pts, masks=masks))
print("frames", len(data), flush=True)


def sil(cam, pts):
    m = np.zeros((240, 320), np.uint8)
    for P in pts:
        uv, z = cam.project(P); ok = z > 0
        if ok.sum() >= 3:
            cv2.fillConvexPoly(m, cv2.convexHull((uv[ok] / 2).astype(np.float32)).astype(np.int32), 1)
    return m > 0


def iou(cam, s, rows):
    v = []
    for d in rows:
        a, b = sil(cam, d["pts"][s]), d["masks"][s]
        if b.sum() > 200:  # arm visible in the real frame
            v.append((a & b).sum() / max((a | b).sum(), 1))
    return float(np.mean(v)) if v else float("nan"), len(v)


R = {"frames": len(data), "per_camera": {}}
for k, p in CAMS.items():
    c = cam0.perturbed(p); R["per_camera"][k] = {s: dict(zip(("mean_iou", "frames"), iou(c, s, data))) for s in r.arms}
    print(k, R["per_camera"][k], flush=True)
fit_rows = [data[i] for i in rng.choice(len(data), 60, replace=False)]
fits = {}
for s in r.arms:
    f = lambda x: -iou(cam0.perturbed(list(x) + [0.0]), s, fit_rows)[0]  # noqa: E731
    best = minimize(f, np.zeros(6), method="Powell", options=dict(maxiter=3000, xtol=1e-4, ftol=1e-4))
    fits[s] = best.x.tolist(); print("fit", s, np.round(best.x, 4), "iou", -best.fun, flush=True)
    R.setdefault("per_arm_fit", {})[s] = {"params6": fits[s], "fit_iou_own_arm": -best.fun,
                                         "iou_all_frames": {o: dict(zip(("mean_iou", "frames"), iou(cam0.perturbed(fits[s] + [0.0]), o, data))) for o in r.arms}}
# difference between the two per-arm cameras: centre (cm), rotation (deg), and projected disagreement (px)
cL, cR = cam0.perturbed(fits["L"] + [0.0]), cam0.perturbed(fits["R"] + [0.0])
grid = np.stack(np.meshgrid(np.linspace(0.1, 0.5, 9), np.linspace(-0.3, 0.3, 9), [0.2, 0.35, 0.5]), -1).reshape(-1, 3)
uL, _ = cL.project(grid); uR, _ = cR.project(grid)
R["left_vs_right_camera_px_median"] = float(np.median(np.linalg.norm(uL - uR, axis=1)))
R["left_vs_right_camera_centre_cm"] = float(100 * np.linalg.norm(cL.t - cR.t))
R["left_vs_right_camera_rot_deg"] = float(np.degrees(np.linalg.norm(pin.log3(cL.R.T @ cR.R))))
R["params_note"] = "params6 = sfagen Camera.perturbed first 6 entries (see sfagen/camera.py), focal fixed"
(OUT / "arm_consistency.json").write_text(json.dumps(R, indent=1)); print(json.dumps({k: v for k, v in R.items() if k != "per_arm_fit"}, indent=1))
print("left-vs-right camera: centre", round(R["left_vs_right_camera_centre_cm"], 2), "cm, rotation", round(R["left_vs_right_camera_rot_deg"], 2), "deg, median", round(R["left_vs_right_camera_px_median"], 1), "px")
