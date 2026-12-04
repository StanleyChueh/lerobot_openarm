"""R17 offline fit study: load a r17_dump_fit_inputs.py pickle as a Recon stand-in, refit every box object (same passes as
recon._fit_object_boxes), and draw a debug sheet per object with the truth box (TCP-nearest truth block, as r17_score.py).
Usage: r17_offline.py PKL TRUTH_JSON TASK EP OUT_PREFIX [CFG_JSON]"""
import json, pickle, sys
from pathlib import Path
import cv2, numpy as np
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen import object_fit as of  # noqa: E402
from sfagen.recon import box_points  # noqa: E402


class Snap:
    def __init__(self, s):
        self.s = s; self.cam, self.W, self.H, self.lag, self.z_table, self.arms, self.T = s["cam"], s["W"], s["H"], s["lag"], s["z_table"], s["arms"], s["T"]
        self.objects = [dict(o) for o in s["objects"]]
        self.motion = [P @ np.linalg.inv(o["table"]) for P, o in zip(s["pose"], s["objects"])]    # kinematic motion, table-free
        self.masks = {n: np.unpackbits(m, axis=-1)[..., :self.W].astype(bool) for n, m in s["masks"].items()}
        self.obj_ok = s["obj_ok"]

    def tcp(self, arm, t):
        return next(T for T, o in zip(self.s["tcp_grasp"], self.objects) if o["arm"] == arm and o["grasp_frame"] == t)

    def obj_pose(self, k, t):
        return self.motion[k][int(round(min(max(t - self.lag, 0), self.T - 1)))] @ self.objects[k]["table"]

    def occluder_depth(self, j, k, cam=None, t_state=None):
        if cam is None:
            d = self.s["robot_depth"][j].astype(np.float32).copy(); cam = self.cam; t = j + self.lag
        else:                                       # wrist view: its stored robot depth
            d = next(r[4] for rows in self.s.get("wrist", {}).values() for r in rows if r[2] == j and r[3] == t_state and np.allclose(r[0].t, cam.t)).astype(np.float32).copy(); t = t_state
        for i, o in enumerate(self.objects):
            if i == k:
                continue
            T = self.obj_pose(i, t); uv, z = cam.project(box_points(o["dims"]) @ T[:3, :3].T + T[:3, 3])
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    u, v = np.round(uv[:, 0]).astype(int) + du, np.round(uv[:, 1]).astype(int) + dv
                    ok = (z > 0.05) & (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H); np.minimum.at(d, (v[ok], u[ok]), z[ok])
        return d


def truth_for(rec, k, truth, task, e):
    tg = rec.s["tcp_grasp"][k][:2, 3]; return min(truth[task][str(e)], key=lambda t: np.linalg.norm(np.array(t["xy"]) - tg))


def mask0_for(rec, k, mode):
    dis = rec.s["mask0"].get(rec.objects[k]["name"]); sam = rec.masks[f"obj{k}"][0] if rec.obj_ok[k][0] else None
    if mode == "disappear" or sam is None:
        return dis
    if mode == "sam2" or dis is None:
        return sam
    inter = sam & (cv2.dilate(dis.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)    # identity guard
    return inter if inter.sum() >= 0.5 * sam.sum() else dis


def refit(rec, cfg=None, passes=2):
    """same flow as recon._fit_object_boxes (v3): per pass and object, fit; the first time, add the dumped wrist views and refit"""
    import os; mode = os.environ.get("MASK0", "inter"); out = {}; wv = {}; xi = {}; use_w = os.environ.get("WRIST", "1") == "1"
    for _ in range(passes if len(rec.objects) > 1 else 1):
        for k, o in enumerate(rec.objects):
            c_ = {**(rec.s["cfg"] or {}), **(cfg or {})}; m0 = mask0_for(rec, k, mode)
            T, d, info = of.fit(rec, k, rec.obj_ok[k], c_, mask0=m0, wrist=wv.get(k), x_init=xi.get(k))
            if T is not None and k not in wv:
                wv[k] = [r[:4] for r in rec.s.get("wrist", {}).get(k, [])] if use_w else []
                if wv[k]:
                    T2, d2, i2 = of.fit(rec, k, rec.obj_ok[k], c_, mask0=m0, wrist=wv[k], x_init=info["x_full"])
                    if T2 is not None:
                        T, d, info = T2, d2, i2
            if T is not None:
                xi[k] = info["x_full"]
            if T is not None:
                o["table"], o["dims"] = T, d
            out[k] = (T, d, info)
    return out


def sheet(rec, k, T, d, info, t, path):
    import os; s = rec.s; mask0 = mask0_for(rec, k, os.environ.get("MASK0", "disappear")); iT0 = np.linalg.inv(T); f0, f1 = info["first_grip_frames"] or (0, 0)
    js = [0] + [j for j in sorted(s["Fs"]) if f0 <= j <= f1]
    fitp = [T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0]), *d, T[2, 3]]; trp = [*t["xy"], np.radians(t["yaw_deg"]), *t["dims"], t["bottom_z"]]
    gs = info.get("grasp_settle"); D = np.eye(4)
    if gs:
        from scipy.spatial.transform import Rotation as Rot
        D[:3, :3] = Rot.from_rotvec(np.radians(gs["rot_deg"])).as_matrix(); D[:3, 3] = np.array(gs["shift_cm"]) / 100
    tiles = []
    for j in js[:12]:
        F = (0.6 * (s["F0"] if j == 0 else s["Fs"][j])).astype(np.uint8).copy(); M = np.eye(4) if j == 0 else rec.obj_pose(k, j + rec.lag) @ iT0
        ob = mask0 if (j == 0 and mask0 is not None) else rec.masks[f"obj{k}"][j]; un = np.any([rec.masks[a][j] for a in rec.arms], 0)
        F[un] = (0.5 * F[un] + 60).astype(np.uint8); F[ob] = (0.5 * F[ob] + [0, 110, 0]).astype(np.uint8)
        for p, col in ((trp, (255, 220, 0)), (fitp, (40, 110, 255))):
            P0, _ = of.pose_dims(p[:6], p[6]); B = M @ P0 @ (D if j else np.eye(4))      # same in-gripper correction for both
            L = of.corners([0, 0, 0, *p[3:6], 0]); uv, _ = rec.cam.project(L @ B[:3, :3].T + B[:3, 3])
            cv2.polylines(F, [cv2.convexHull(uv.astype(np.float32)).astype(np.int32)], True, col, 1)
        cv2.putText(F, f"f{j}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        c = uv.mean(0).astype(int); x0, y0 = np.clip(c[0] - 80, 0, rec.W - 160), np.clip(c[1] - 80, 0, rec.H - 160)
        tiles.append(cv2.resize(F[y0:y0 + 160, x0:x0 + 160], (320, 320), interpolation=cv2.INTER_NEAREST))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    cv2.imwrite(path, cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), cv2.COLOR_RGB2BGR))


def score(rec, res, truth, task, e):
    rows = []
    for k, (T, d, info) in res.items():
        t = truth_for(rec, k, truth, task, e); fe = np.array(sorted(d[:2])) - sorted(t["dims"][:2]); he = d[2] - t["dims"][2]
        ce = float(np.linalg.norm(T[:2, 3] - t["xy"]))
        rows.append({"k": k, "colour": t["colour"], "centre_cm": round(100 * ce, 2), "fp_cm": np.round(100 * fe, 2).tolist(), "h_cm": round(100 * he, 2),
                     "pass": ce <= 0.015 and np.abs(fe).max() <= 0.015 and abs(he) <= 0.015, "h_obs": info["height_observed"], "nw": info.get("wrist_views"), "zb_cm": round(100 * (info.get("bottom_z", 0) - 0.741), 2), "dims": np.round(100 * np.array(d), 1).tolist(), "settle": info.get("grasp_settle")})
    return rows


if __name__ == "__main__":
    snap = pickle.load(open(sys.argv[1], "rb")); truth = json.loads(Path(sys.argv[2]).read_text()); task, e, pre = sys.argv[3], int(sys.argv[4]), sys.argv[5]
    cfg = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    rec = Snap(snap); res = refit(rec, cfg)
    for r in score(rec, res, truth, task, e):
        print(r)
    for k, (T, d, info) in res.items():
        sheet(rec, k, T, d, info, truth_for(rec, k, truth, task, e), f"{pre}_{k}.jpg")
