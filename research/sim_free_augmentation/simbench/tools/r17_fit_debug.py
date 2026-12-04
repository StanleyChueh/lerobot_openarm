"""R17 debug sheet (read-only): per view of one object, object mask (green), unknown pixels (grey), fitted box (blue) and the
truth box moved by the same kinematics (yellow); per-view IoU of both. Usage: r17_fit_debug.py RUN_DIR TRUTH TASK EP OUT_JPG [CFG_JSON]"""
import json, sys
from pathlib import Path
import cv2, numpy as np
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen import object_fit as of  # noqa: E402
run, truth, task, e, outp = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), sys.argv[3], int(sys.argv[4]), sys.argv[5]
cfg = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
ctx = Context(str(run / task / "baseline.yaml")); rec = Recon(ctx, e, "cuda:0")
print("objok frames", {o["name"]: int(rec.obj_ok[i].sum()) for i, o in enumerate(rec.objects)}, "grasp", {o["name"]: o["grasp_frame"] for o in rec.objects}); order = sorted(range(len(rec.objects)), key=lambda k: rec.objects[k]["grasp_frame"])
import os; oi = int(os.environ.get("OBJ", 0)); k = order[oi]; t = truth[task][str(e)][oi]; T, d, info = of.fit(rec, k, rec.obj_ok[k], cfg); print(d, info)
if T is None:
    sys.exit(0)
o = rec.objects[k]; iT0 = np.linalg.inv(o["table"]); c = {**of.DEF, **cfg}
f0_, f1_ = info["first_grip_frames"]; after = [j for j in range(f0_, f1_ + 1) if rec.obj_ok[k][j]]
pick = [0] + [after[i] for i in np.linspace(0, len(after) - 1, min(c["frames"], len(after))).astype(int)]
gs = info.get("grasp_settle"); D = np.eye(4)
if gs:
    from scipy.spatial.transform import Rotation as Rot
    D[:3, :3] = Rot.from_rotvec(np.radians(gs["rot_deg"])).as_matrix(); D[:3, 3] = np.array(gs["shift_cm"]) / 100
fitp = [T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0]), *d, T[2, 3]]; trp = [*t["xy"], np.radians(t["yaw_deg"]), *t["dims"], t["bottom_z"]]
tiles = []
for j in pick:
    M = np.eye(4) if j == 0 else rec.obj_pose(k, j + rec.lag) @ iT0; F = (0.6 * rec.F[j]).astype(np.uint8).copy()
    ob = rec.masks[f"obj{k}"][j] > 0; un = np.any([rec.masks[s][j] > 0 for s in rec.arms], 0)
    F[un] = (0.5 * F[un] + 60).astype(np.uint8); F[ob] = (0.5 * F[ob] + [0, 110, 0]).astype(np.uint8); ious = []
    for p, col in ((trp, (255, 220, 0)), (fitp, (40, 110, 255))):
        Cw = of.corners(p)
        if j != 0:                                        # same in-gripper correction for both boxes
            T0p, _ = of.pose_dims(p[:6], p[6]); Cw = ((Cw - T0p[:3, 3]) @ T0p[:3, :3] @ D[:3, :3].T + D[:3, 3]) @ T0p[:3, :3].T + T0p[:3, 3]
        uv, _ = rec.cam.project(Cw @ M[:3, :3].T + M[:3, 3]); h = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
        cv2.polylines(F, [h], True, col, 2); m = np.zeros(ob.shape, np.uint8); cv2.fillConvexPoly(m, h, 1); m = m > 0; kn = ~(un & ~ob)
        ious.append((m & ob & kn).sum() / max(1, ((m | ob) & kn).sum()))
    cv2.putText(F, f"f{j} truth {ious[0]:.2f} fit {ious[1]:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2); tiles.append(cv2.resize(F, (320, 240)))
tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
cv2.imwrite(outp, cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), cv2.COLOR_RGB2BGR))
