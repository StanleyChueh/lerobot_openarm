"""Which right-arm joint? Camera fixed to the LEFT-arm fit (arm_consistency.json); fit small zero offsets of right
joints 1-7 (all together, and one joint at a time) to maximise right-arm IoU with the cached SAM2 masks.
Fit on 60 random frames, report on all frames (every 6th frame of the 10 Pringles demos). usage: python -I right_joint_offsets.py OUT_DIR"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import minimize, minimize_scalar
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
OUT = Path(sys.argv[1]); RUNS = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs")
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", OUT / "work"); r = ctx.robot
A = json.loads((OUT / "arm_consistency.json").read_text()); cam = ctx.cam0.perturbed(A["per_arm_fit"]["L"]["params6"] + [0.0])
rows = []
for e in ctx.episodes():
    S, _ = ctx.src.arrays(e); sp = r.split(S); M = np.load(RUNS / f"r08_general_v05b/all/cache/sam2_ep{e}.npz")
    for t in range(0, len(S), 6):
        m = cv2.resize((M["R"][t] > 0).astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST) > 0
        if m.sum() > 200: rows.append(({a: sp[a][t] for a in r.arms}, {a: sp["g" + a][t] for a in r.arms}, m))
def iou(off, sub):
    v = []
    for q, g, m in sub:
        q = dict(q); q["R"] = q["R"] + off; r.fk(q, g); s = np.zeros((240, 320), np.uint8)
        for n, o, P in r.link_points():
            if o != "R" or "link0" in n or "link1" in n: continue
            uv, z = cam.project(P); ok = z > 0
            if ok.sum() >= 3: cv2.fillConvexPoly(s, cv2.convexHull((uv[ok] / 2).astype(np.float32)).astype(np.int32), 1)
        s = s > 0; v.append((s & m).sum() / max((s | m).sum(), 1))
    return float(np.mean(v))
rng = np.random.default_rng(1); fit = [rows[i] for i in rng.choice(len(rows), 60, replace=False)]
R = {"frames": len(rows), "baseline_iou": iou(np.zeros(7), rows), "single_joint": {}}
for j in range(7):
    f = lambda x: -iou(np.eye(7)[j] * x, fit)  # noqa: E731
    b = minimize_scalar(f, bounds=(-0.09, 0.09), method="bounded", options=dict(xatol=1e-3))
    R["single_joint"][f"RJ{j + 1}"] = {"offset_deg": round(float(np.degrees(b.x)), 2), "iou_all": iou(np.eye(7)[j] * b.x, rows)}
    print("RJ%d" % (j + 1), R["single_joint"][f"RJ{j + 1}"], flush=True)
b = minimize(lambda x: -iou(x, fit), np.zeros(7), method="Powell", options=dict(maxiter=4000, xtol=1e-3, ftol=1e-4))
R["all_joints"] = {"offsets_deg": np.degrees(b.x).round(2).tolist(), "iou_all": iou(b.x, rows)}
print("baseline", round(R["baseline_iou"], 3), "all joints", R["all_joints"], flush=True)
(OUT / "right_joint_offsets.json").write_text(json.dumps(R, indent=1))
