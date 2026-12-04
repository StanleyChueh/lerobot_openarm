"""R17 object truth (evaluation only, never used by the pipeline): pose of each RoboTwin block in frame 0 of each source demo.
Size from the RoboTwin task code (handover_block: 6x6x20 cm red; stack_blocks_*: 5 cm cubes red/green/blue, picked in that order);
pose = known-size box fitted to the block's colour mask with the RECORDED head camera (results/r13/aloha_camera_truth.json):
x, y, yaw, bottom z maximise mask IoU (Nelder-Mead from several yaw starts). Self-checks: IoU, bottom z consistent across demos.
Usage: r17_object_truth.py OUT_JSON"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import minimize
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402

import os  # noqa: E402
ROBOT = os.environ.get("R17_ROBOT", "aloha")
tj = json.loads((SB / f"results/r13/{ROBOT}_camera_truth.json").read_text()); T = Camera({"intrinsics": tj["intrinsics"], "extrinsics": tj})
TASKS = {"handover_block": [("red", (0.06, 0.06, 0.20))], "stack_blocks_two": [("red", (0.05,) * 3), ("green", (0.05,) * 3)],
         "stack_blocks_three": [("red", (0.05,) * 3), ("green", (0.05,) * 3), ("blue", (0.05,) * 3)]}
if ROBOT == "franka":                                   # RoboTwin Franka has no handover_block
    TASKS.pop("handover_block")
CFG_FMT = os.environ.get("R17_CFG_FMT")          # e.g. configs/r17/franka_eef_heldout_{t}.yaml (fresh held-out data)
CFG = lambda t: SB / CFG_FMT.format(t=t) if CFG_FMT else SB / (f"configs/r15/aloha_{t}.yaml" if ROBOT == "aloha" else f"configs/r16_rule/franka_{t}.yaml")  # noqa: E731
HUE = {"red": [(0, 8), (172, 180)], "green": [(45, 75)], "blue": [(105, 130)]}


def colour_mask(img, c):
    h = cv2.cvtColor(img, cv2.COLOR_RGB2HSV); m = np.zeros(img.shape[:2], bool)
    for lo, hi in HUE[c]:
        m |= (h[..., 0] >= lo) & (h[..., 0] <= hi) & (h[..., 1] > 110) & (h[..., 2] > 50)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else None   # largest blob of that colour


def corners(x, y, yaw, zb, d):
    sx, sy, sz = d[0] / 2, d[1] / 2, d[2]; c, s = np.cos(yaw), np.sin(yaw)
    P = np.array([[a, b, h] for a in (-sx, sx) for b in (-sy, sy) for h in (0, sz)])
    return P @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, zb]


def sil(p, d, shape):
    uv, z = T.project(corners(*p, d)); m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
    return m > 0


def fit(mask, d, z0):
    ys, xs = np.nonzero(mask); P = T.backproject_plane(np.array([[xs.mean(), ys.mean()]]), z0 + d[2] / 2)[0]
    f = lambda p: 1 - (sil(p, d, mask.shape) & mask).sum() / max(1, (sil(p, d, mask.shape) | mask).sum())  # noqa: E731
    best = None
    for yaw in np.radians([0, 22.5, 45, 67.5]):
        r = minimize(f, [P[0], P[1], yaw, z0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "initial_simplex": [
            [P[0], P[1], yaw, z0], [P[0] + 0.01, P[1], yaw, z0], [P[0], P[1] + 0.01, yaw, z0], [P[0], P[1], yaw + 0.2, z0], [P[0], P[1], yaw, z0 + 0.01]], "maxiter": 600})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, 1 - best.fun


out = {}
for task, objs in TASKS.items():
    ctx = Context(str(CFG(task))); z0 = float(ctx.table_height); out[task] = {}
    for e in ctx.src.episode_ids:                      # all source demos, not the config's subset
        V = ctx.src.decode(ctx.src.body, e); F = V[0]; out[task][e] = []; d = objs[0][1]; found = []
        for c in ("red", "green", "blue"):            # colours actually present (recordings differ from the task code)
            m = colour_mask(F, c)
            if m is None or m.sum() < 0.002 * m.size:
                continue
            c0 = np.argwhere(m).mean(0); moved = len(V)
            for j in range(1, len(V), 2):                 # pick order = first frame the block's blob left its frame-0 spot
                mj = colour_mask(V[j], c)
                if mj is None or np.linalg.norm(np.argwhere(mj).mean(0) - c0) > 0.03 * max(m.shape):
                    moved = j; break
            found.append((moved, c, m))
        for moved, c, m in sorted(found)[:len(objs)]:
            p, iou = fit(m, d, z0)
            out[task][e].append({"colour": c, "dims": list(d), "xy": [float(p[0]), float(p[1])], "yaw_deg": float(np.degrees(p[2]) % 90), "bottom_z": float(p[3]), "iou": float(iou), "mask_px": int(m.sum()), "moved_frame": int(moved)})
        print(task, e, [(o["colour"], round(o.get("iou", 0), 3), round(o.get("bottom_z", 0), 4)) for o in out[task][e]], flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
