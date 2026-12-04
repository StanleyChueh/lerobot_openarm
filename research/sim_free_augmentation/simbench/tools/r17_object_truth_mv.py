"""R17 truth v2 (evaluation only, never used by the pipeline): multi-view pose of each RoboTwin block in frame 0.
Why: truth v1 (r17_object_truth.py) fits the block to ONE head view with the bottom height free; the cubes came out ~1 cm
below the RoboTwin table (task code: blocks rest at z = 0.741), i.e. the pose slid along the head-camera ray.
Here the same known-size box is fitted jointly to the block's colour mask in the recorded head camera (frame 0) AND in the
wrist cameras at frames before the block is touched (camera = URDF link `left_camera` / `right_camera`, the link RoboTwin
mounts its wrist cameras on, SAPIEN axes x fwd / y left / z up; D435 fovy 37 deg), bottom z FREE. Self-checks: bottom z vs
the task code value, per-view IoU. Start = truth v1 (same identities). With env R17_TRUTH_ZB=code the bottom z is FIXED at the task-code resting height (blocks spawn at 0.741 + half size, the
handover block centre at 0.842 - 0.10; the free-z runs converge there wherever wrist views exist).
Usage: r17_object_truth_mv.py TRUTH_V1 OUT_JSON (env R17_ROBOT, R17_TRUTH_ZB)"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import minimize
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen")); sys.path.insert(0, str(SB / "tools"))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402
from sfagen.recon import interp_rows  # noqa: E402

ROBOT = os.environ.get("R17_ROBOT", "aloha")
tj = json.loads((SB / f"results/r13/{ROBOT}_camera_truth.json").read_text()); HEAD = Camera({"intrinsics": tj["intrinsics"], "extrinsics": tj})
CFG_FMT = os.environ.get("R17_CFG_FMT")          # e.g. configs/r17/franka_eef_heldout_{t}.yaml (fresh held-out data)
CFG = lambda t: SB / CFG_FMT.format(t=t) if CFG_FMT else SB / (f"configs/r15/aloha_{t}.yaml" if ROBOT == "aloha" else f"configs/r16_rule/franka_{t}.yaml")  # noqa: E731
HUE = {"red": [(0, 8), (172, 180)], "green": [(45, 75)], "blue": [(105, 130)]}
import yaml  # noqa: E402
SPEC = yaml.safe_load((SB / f"configs/r17/_{ROBOT}_wrist_cameras.yaml").read_text())     # URDF camera links + optical axes
WRIST = {n: s["parent_frame"] for n, s in SPEC.items()}


def colour_mask(img, c):
    h = cv2.cvtColor(img, cv2.COLOR_RGB2HSV); m = np.zeros(img.shape[:2], bool)
    for lo, hi in HUE[c]:
        m |= (h[..., 0] >= lo) & (h[..., 0] <= hi) & (h[..., 1] > 110) & (h[..., 2] > 50)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else None


def corners(x, y, yaw, zb, d):
    sx, sy, sz = d[0] / 2, d[1] / 2, d[2]; c, s = np.cos(yaw), np.sin(yaw)
    P = np.array([[a, b, h] for a in (-sx, sx) for b in (-sy, sy) for h in (0, sz)])
    return P @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, zb]


def wrist_cam(X, W, H, fy, name=None):
    sp = SPEC[name]; C = X.copy(); C[:3, :3] = X[:3, :3] @ np.array(sp["R"], float); C[:3, 3] = X[:3, :3] @ sp["pos"] + X[:3, 3]
    c = Camera({"intrinsics": {"width": W, "height": H, "fx": fy, "fy": fy, "cx": W / 2, "cy": H / 2}, "extrinsics": {"position": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}})
    c.R, c.t = C[:3, :3], C[:3, 3]; return c


def iou(cam, p, d, mask):
    uv, z = cam.project(corners(*p, d))
    if (z <= 0.02).any():
        return 0.0
    m = np.zeros(mask.shape, np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1); m = m > 0
    return (m & mask).sum() / max(1, (m | mask).sum())


if __name__ == "__main__":
    v1 = json.loads(Path(sys.argv[1]).read_text()); out = {}
    for task in v1:
        ctx = Context(str(CFG(task))); rob = ctx.robot; out[task] = {}
        wcams = [c for c in ctx.cfg["source"].get("wrist_cameras", []) if c in WRIST]
        for e, blocks in v1[task].items():
            ep = ctx.src.load(int(e), cams=[ctx.src.body] + wcams); sp = rob.split(ep.state); H, W = ep.frames[ctx.src.body].shape[1:3]
            fy = (H / 2) / np.tan(np.radians(37) / 2)
            ev = rob.gripper_events(ep.action); closes = sorted(t for d_ in ev.values() for t in d_["closes"])
            out[task][e] = []
            for b in blocks:
                d = b["dims"]; views = [(HEAD, colour_mask(ep.frames[ctx.src.body][0], b["colour"]), "head")]
                tg = closes[0]                   # wrist views only before the FIRST grasp: nothing in the scene has moved yet
                for cname in wcams:
                    fid = rob.m.getFrameId(WRIST[cname])
                    for j in range(0, max(1, tg - 10), 3):
                        m = colour_mask(ep.frames[cname][j], b["colour"])
                        if m is None or m.sum() < 400 * W * H / (640 * 480):
                            continue
                        rob.fk({s: sp[s][j] for s in rob.arms}); views.append((wrist_cam(rob.frame(fid), W, H, fy, cname), m, f"{cname[19:]}@{j}"))
                views = [v for v in views if v[1] is not None]
                zfix = ({"handover_block": 0.742}.get(task, 0.741) if os.environ.get("R17_TRUTH_ZB") == "code" else None)
                full = lambda p: p if zfix is None else np.r_[p[:3], zfix]  # noqa: E731
                f = lambda p: -np.mean([iou(c, full(p), d, m) for c, m, _ in views])  # noqa: E731   (reads `views` at call time)
                x0 = [*b["xy"], np.radians(b["yaw_deg"]), b["bottom_z"]]; best = None
                allv = views; views = [v for v in allv if v[2] == "head"]          # 1) head only
                nf = 4 if zfix is None else 3
                rh = minimize(f, np.array(x0)[:nf], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800})
                views = [v for v in allv if v[2] == "head" or iou(v[0], full(rh.x), d, v[1]) >= 0.5]   # 2) consistent wrist views
                for dyaw in (0, 0.2, -0.2):
                    s0 = (np.array(x0) + [0, 0, dyaw, 0])[:nf]
                    r = minimize(f, s0, method="Nelder-Mead", options={"initial_simplex": [s0] + [s0 + dd for dd in np.diag([0.01, 0.01, 0.2, 0.01][:nf])], "xatol": 1e-4, "fatol": 1e-5, "maxiter": 800})
                    best = r if best is None or r.fun < best.fun else best
                p = full(best.x); ious = [float(iou(c, p, d, m)) for c, m, _ in views]
                keep = [v for v, i_ in zip(views, ious) if v[2] == "head" or i_ >= 0.85]     # trim occluded / mis-masked wrist views
                if len(keep) < len(views):                      # refit on what is left (head only if no wrist view agrees)
                    views = keep; s0 = best.x
                    best = minimize(f, s0, method="Nelder-Mead", options={"initial_simplex": [s0] + [s0 + dd for dd in np.diag([0.005, 0.005, 0.1, 0.005][:nf])], "xatol": 1e-4, "fatol": 1e-5, "maxiter": 800})
                    p = full(best.x)
                ious = [round(float(iou(c, p, d, m)), 3) for c, m, _ in views]
                out[task][e].append({**b, "xy": [float(p[0]), float(p[1])], "yaw_deg": float(np.degrees(p[2]) % 90), "bottom_z": float(p[3]),
                                     "iou_head": ious[0], "iou_wrist_median": float(np.median(ious[1:])) if len(ious) > 1 else None, "n_wrist_views": len(ious) - 1,
                                     "shift_from_v1_cm": float(100 * np.linalg.norm(p[:2] - b["xy"])), "untouched_until": int(tg - 10)})
            print(task, e, [(o["colour"], round(o["bottom_z"], 4), o["iou_head"], o["iou_wrist_median"], o["n_wrist_views"], round(o["shift_from_v1_cm"], 2)) for o in out[task][e]], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
