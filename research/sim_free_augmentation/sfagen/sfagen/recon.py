"""Per-episode reconstruction, identical for every task (no manual labels, no SAM2, no CAD models of objects):

1. video/state lag   photometric: the lag that best re-renders real frames from nearby real frames (after masks exist)
2. robot             z-buffered URDF silhouettes per arm (masks), mesh depth (renderer)
3. plate (pass 1)    temporal median over pixels free of the dilated robot silhouette
4. objects           each configured object is segmented in frame 0 as what DISAPPEARS when it is picked up (frame 0 vs the
                     median of robot-free pixels after the grasp), not robot, connected to the grasping hand's projected
                     TCP at the grasp. Known-size cylinders: pose + table height by render-and-compare constrained by the
                     grasp kinematics (centre along the approach axis, lying axis perpendicular to the finger-closing
                     axis). Unknown-size objects: oriented box from the segmentation (PCA extents).
5. holders           object on the table until its grasp (+3 frames), attached to the grasping hand
                     (X = T_hand^-1 T_object), handed over to another closed hand when the holder opens while that hand
                     is closed, otherwise left where it was released
6. plate (pass 2)    temporal median over pixels free of robot AND objects
7. robot masks      SAM2.1 video segmentation prompted automatically from the projected URDF (segment.py)
8. object masks      plate-difference foreground inside the dilated proxy silhouette, minus robot"""
from __future__ import annotations
import json, os, re
from pathlib import Path
import cv2, numpy as np, torch
from . import mesh


def match_exposure(img, ref, valid=None, step=4):
    """R07: per-channel robust gain + offset that maps img onto ref (camera auto exposure / white balance), fitted on
    `valid` pixels (every `step`-th) with 3 trimmed least-squares passes; changed pixels (robot, object) are outliers."""
    m = np.ones(img.shape[:2], bool) if valid is None else valid.copy(); sub = np.zeros_like(m); sub[::step, ::step] = True; m &= sub
    if m.sum() < 500:
        return img
    out = img.astype(np.float32)
    for c in range(img.shape[2]):
        x = img[..., c][m].astype(np.float32); y = ref[..., c][m].astype(np.float32); keep = np.ones(len(x), bool); a, b = 1.0, 0.0
        for _ in range(3):
            if keep.sum() < 100:
                break
            a, b = np.linalg.lstsq(np.c_[x[keep], np.ones(keep.sum())], y[keep], rcond=None)[0]; keep = np.abs(a * x + b - y) < 20
        out[..., c] = a * out[..., c] + b
    return np.clip(out, 0, 255).astype(np.uint8)


def colour_lab(img, m, L=None):
    """R17 v3.2: median Lab colour (OpenCV 8-bit scale) of the pixels of RGB img under mask m. L: img already in Lab (S4r)."""
    m = np.asarray(m) > 0
    if L is not None:
        return _median_u8(L[m])
    if not m.any():
        return np.median(cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[m].astype(np.float32), axis=0)
    return _median_u8(_lab_px(img, m))


def _median_u8(x):
    """S4r: = np.median(x.astype(np.float32), axis=0) for uint8 (N, C), N > 0, by a 256-bin histogram per channel (no sort):
    middle order statistic(s) from the cumulative counts, mean of the two middle values for even N (exact in float32)."""
    n = len(x)
    if n == 0:
        return np.median(x.astype(np.float32), axis=0)
    out = np.empty(x.shape[1], np.float32)
    for c in range(x.shape[1]):
        cs = np.cumsum(np.bincount(x[:, c], minlength=256))
        out[c] = (np.float32(np.searchsorted(cs, (n - 1) // 2 + 1)) + np.float32(np.searchsorted(cs, n // 2 + 1))) / np.float32(2)
    return out


def _lab_px(img, m):
    """S4l: Lab of the pixels under boolean m only (the 8-bit conversion is per pixel: identical to converting the whole image)."""
    return cv2.cvtColor(np.ascontiguousarray(img[m])[None], cv2.COLOR_RGB2LAB)[0]


def ring(m, img_w, px=15):
    k = 2 * max(1, round(px * img_w / 640)) + 1; m = np.asarray(m) > 0
    return (cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~m


def looks_like(img, m, ref, L=None):
    """R17 v3.2 appearance gate (proposal scoring as in CNOS / SAM-6D, here by colour): mask m shows the object when its
    median Lab colour is closer to the object's frame-0 colour `ref` than to the ring of pixels around m in the same
    image. None (cannot judge: tiny mask or ring) is treated by callers as a pass."""
    m = np.asarray(m) > 0; r = ring(m, img.shape[1])
    if m.sum() < 20 or r.sum() < 20:
        return None
    c = colour_lab(img, m, L); return bool(np.linalg.norm(c - ref) < np.linalg.norm(c - colour_lab(img, r, L)))


def illumination_change(img, bg, spread=0.3, lo=0.4, hi=2.5):
    """R17 v3.7: pixels whose change from bg is a common brightness factor on all channels (cast shadow / lighting: the
    chromaticity is kept), as in shadow suppression for background subtraction (Cucchiara et al. TPAMI 2003; Salvador et
    al. CVIU 2004). Measured on Franka frame 0 vs the after-grasp reference: shadow pixels spread 0.05 (p90 0.24-0.29),
    coloured cube 1.0. shortcut: a grey object 0.4-2.5x as bright as the table looks like a shadow; needs a texture or depth
    cue if such objects appear."""
    r = (img.astype(np.float32) + 1) / (bg.astype(np.float32) + 1); m = r.mean(2)
    return ((r.max(2) - r.min(2)) < spread) & (m >= lo) & (m <= hi)


def align_tool_poses(F, Em, iters=6):
    """R17 v3.6: W (4x4, measured-pose world -> FK world) and per-arm Y (4x4 tool-frame offset) with F[a][t] ~ W Em[a][t] Y[a]
    (F, Em: {arm: (T, 4, 4)}), least squares over rotations and positions, alternating W and Y."""
    def rigid(A, B, rot=True):               # R, t minimising sum |A - (R B + t)| over (rotations and) positions
        pa, pb = A[:, :3, 3], B[:, :3, 3]
        M = (np.einsum("nij,nkj->ik", A[:, :3, :3], B[:, :3, :3]) if rot else 0) + (pa - pa.mean(0)).T @ (pb - pb.mean(0))
        U, _, Vt = np.linalg.svd(M); R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        return R, pa.mean(0) - R @ pb.mean(0)
    Y = {a: np.eye(4) for a in F}; W = np.eye(4)
    # start: positions only (tool points coincide; the tool-frame AXES of the two conventions may differ by any rotation)
    W[:3, :3], W[:3, 3] = rigid(np.concatenate([F[a] for a in F]), np.concatenate([Em[a] for a in F]), rot=False)
    for it in range(iters):
        if it:
            W[:3, :3], W[:3, 3] = rigid(np.concatenate([F[a] for a in F]), np.concatenate([Em[a] @ Y[a] for a in F]))
        for a in F:                          # F = W Em Y -> Y = mean of inv(W Em) F
            L = np.linalg.inv(W @ Em[a]) @ F[a]; U, _, Vt = np.linalg.svd(L[:, :3, :3].sum(0))
            Y[a] = np.eye(4); Y[a][:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt; Y[a][:3, 3] = L[:, :3, 3].mean(0)
    return W, Y


def colour_score(img, m, ref, margin=0.5, L=None):
    """R17 v3.4 per-pixel version of looks_like: pixels of m clearly of the object's colour (Lab distance to `ref` below
    `margin` x the distance to the colour of the ring around m) minus the others. Ranks SAM2 granularities (one face vs the
    whole object vs object + tinted halo) without using the box estimate, so a biased estimate cannot pick a part mask.
    -inf when the ring is too small to judge."""
    m = np.asarray(m) > 0; r = ring(m, img.shape[1])
    if m.sum() < 20 or r.sum() < 20:
        return -np.inf
    lab = (_lab_px(img, m) if L is None else L[m]).astype(np.float32)
    o = np.linalg.norm(lab - ref, axis=1) < margin * np.linalg.norm(lab - colour_lab(img, r, L), axis=1)
    return float(o.sum() - (~o).sum())


def interp_rows(X, t):
    T = len(X); t = np.clip(t, 0, T - 1); i = np.floor(t).astype(int); j = np.minimum(i + 1, T - 1); f = (t - i)[..., None]
    return X[i] * (1 - f) + X[j] * f


def cylinder_points(r, L, spacing=0.0015, rng=None):
    rng = rng or np.random.default_rng(1)
    n_cap = max(30, int(np.pi * r * r / spacing ** 2)); n_side = max(60, int(2 * np.pi * r * L / spacing ** 2))
    out = []
    for z0 in (0.0, L):
        rr = r * np.sqrt(rng.random(n_cap)); th = 2 * np.pi * rng.random(n_cap)
        out.append(np.stack([rr * np.cos(th), rr * np.sin(th), np.full(n_cap, z0)], 1))
    th = 2 * np.pi * rng.random(n_side); out.append(np.stack([r * np.cos(th), r * np.sin(th), L * rng.random(n_side)], 1))
    return np.concatenate(out)


def box_points(ext, spacing=0.0015, rng=None):
    rng = rng or np.random.default_rng(3); ex, ey, h = ext; pts = []
    for (a, b, fa, fv, ua, ub) in ((ex, ey, 2, h, 0, 1), (ex, ey, 2, 0.0, 0, 1), (ex, h, 1, ey / 2, 0, 2),
                                   (ex, h, 1, -ey / 2, 0, 2), (ey, h, 0, ex / 2, 1, 2), (ey, h, 0, -ex / 2, 1, 2)):
        n = max(50, int(a * b / spacing ** 2)); P = np.zeros((n, 3))
        P[:, ua] = (rng.random(n) - (0.5 if ua < 2 else 0.0)) * a; P[:, ub] = (rng.random(n) - (0.5 if ub < 2 else 0.0)) * b
        P[:, fa] = fv; pts.append(P)
    return np.concatenate(pts)


def hill_climb(grid, base, f, step=0.25):
    """S4h: the grid lag nearest `base`, then move to the better neighbour (+-step) while it scores strictly higher (NaN = no
    score). -> (lag rounded to 1 mm of a frame, number of evaluations). Equals the windowed argmax when the scores are unimodal."""
    lo, hi = grid[0] - 1e-9, grid[-1] + 1e-9; cur = min(grid, key=lambda L: abs(L - base)); seen = {round(cur, 3)}; fc = f(cur)
    while True:
        nb = [L for L in (round(cur - step, 6), round(cur + step, 6)) if lo <= L <= hi]
        sc = {}
        for L in nb:
            sc[L] = f(L); seen.add(round(L, 3))
        fin = [L for L in nb if np.isfinite(sc[L])]
        n = max(fin, key=lambda L: sc[L]) if fin else None
        if n is not None and (not np.isfinite(fc) or sc[n] > fc):
            cur, fc = n, sc[n]
        else:
            return round(cur, 3), len(seen)


class Recon:
    def __init__(self, ctx, e, device="cuda:0", verbose=False, keep_masks=True):
        """keep_masks=False (setup jobs that only write the cache, speed S4r): the masks are not rebuilt after the last box fit
        (the cache holds no masks; a later Recon rebuilds them on load), and self.masks is None afterwards."""
        self._final_masks = True
        self.ctx, self.e, self.dev = ctx, e, device; self._fg0 = {}; self._fg0_pre = {}; self._r30 = set(); self._r33 = set(); self._r33r = set(); self._r33s = set()
        self.robot, self.cam, cfg = ctx.robot, ctx.cam, ctx.cfg
        ep = ctx.src.load(e, cams=[ctx.src.body]); self.ep = ep
        self.fw = cfg.get("reconstruction", {}).get("frame_window")   # speed (rig_calib, long demos): SAM2 arm masks + contour frames
                                                                     # only in [a, b); lag, objects and events still use the whole demo
        self.F = ep.frames[ctx.src.body]; self.T = len(self.F); self.H, self.W = self.F.shape[1:3]
        self.state, self.action = ep.state, ep.action
        self.sp = self.robot.split(self.state); self.ev = self.robot.gripper_events(self.action)
        self.arms = self.robot.arms; self._tool_fix()
        self.G = mesh.Geometry(self.robot, device=device, spacing=0.003)
        rc = cfg.get("reconstruction", {})
        self.fg_thr = rc.get("foreground_threshold", 30)
        cache = ctx.cache_dir / f"recon_ep{e}.npz"
        self.objects = []
        if cache.exists():
            z = np.load(cache, allow_pickle=True); self.lag = float(z["lag"]); self.plate = z["plate"]
            self.objects = json.loads(str(z["objects"]))
            for o in self.objects:
                o["table"] = np.array(o["table"]); o["X"] = [np.array(x) if x is not None else None for x in o["X"]]
            self.info = json.loads(str(z["info"])); self.z_table = self.info["table"]["z"]; self._video_states(); self._finish_objects(); self._masks()
            if "fg0" in z.files:                           # diagnostics: the live frame-0 masks (R17 / R30)
                fg = json.loads(str(z["fg0"])); self._r30 = set(fg.pop("_r30", [])); self._r33r = set(fg.pop("_r33r", []))
                self._fg0 = {n: np.unpackbits(np.array(v, np.uint8))[: self.H * self.W].reshape(self.H, self.W).astype(bool) for n, v in fg.items()}
            return
        self.info = {"tool_fix": getattr(self, "tool_fix_info", None)}
        import time as _time; _st = self.info["stage_s"] = {}; _t = [_time.time()]

        def _lap(name):                                  # speed diagnostics only: wall seconds per stage
            _st[name] = round(_st.get(name, 0) + _time.time() - _t[0], 1); _t[0] = _time.time()
        fixed = rc.get("lag_fixed")   # speed: rig timing calibration (like the per-rig camera, R16); no per-demo lag search
        self.lag = float(fixed if fixed is not None else rc.get("lag_default", 0.0)); self._video_states()
        from .gpu_slots import gpu_slot
        with gpu_slot("lagscan"):   # S2j: at most SFAGEN_LAGSCAN_SLOTS demos per GPU in plate + lag scan (tiny kernels time-slice badly; scheduling only)
            self.plate = self._plate(objects=False)
            if rc.get("lag_scan", True) and fixed is None:
                base = self.lag
                sc = self._lag_scan(np.arange(*rc.get("lag_scan_range", [-4.0, 1.51, 0.25])))
                best = max(sc, key=sc.get)
                self.lag = best if sc[best] > sc.get(round(base, 3), -1) + 0.01 else base   # default kept unless clearly better
                self._video_states()
                if self.lag != base:
                    self.plate = self._plate(objects=False)
                self.info["lag_scan"] = sc
        self.info["lag"] = self.lag; _lap("lag_scan")
        self.z_table = self._fit_table(cfg["objects"])
        for name, oc in cfg["objects"].items():
            self.objects.append(self._segment_object(name, oc))
        if rc.get("xdemo_board"):
            self._xdemo_round(cfg, rc)                   # R37: publish frame-0 references, then the other demos vote
        self._resolve_same_object(cfg["objects"])
        self._finish_objects()
        self.plate = self._plate(objects=True); _lap("segment_objects")
        self._masks(); _lap("masks")
        masks_only = rc.get("masks_only", False)   # speed (camera calibration): arm/object masks + scan lag only, no box fit / photometric lag
        if masks_only:
            self.info["masks_only"] = True
        if rc.get("object_proxy") == "fit" and self.objects and not masks_only:        # R17: box from render-and-compare over the trajectory
            self._fit_object_boxes(rc); _lap("fit_round1")
        if fixed is not None:
            self.info["lag_source"] = "lag_fixed (rig)"
        elif masks_only and rc.get("masks_only_lag", "scan") == "scan":
            self.info["lag_source"] = "scan only (masks_only)"
        elif rc.get("lag_method", "photometric") == "photometric":
            L = self._photometric_lag(rc.get("lag_candidates", [-3.0, 0.51, 0.25]), n_pairs=rc.get("lag_pairs", 16))
            if L != self.lag:
                self.lag = L; self._video_states(); self.plate = self._plate(objects=True); self._masks()
            _lap("photometric_lag")
        if rc.get("object_proxy") == "fit" and self.objects and not masks_only:    # R17 v3.2: refit once at the final lag on the masks rebuilt
            self.info["object_fit_round1"] = {o["name"]: {"dims": np.asarray(o["dims"]).tolist(), "lag": float(self.lag)} for o in self.objects}
            self._final_masks = keep_masks
            self._fit_object_boxes(rc); _lap("fit_round2")     # around the fitted boxes (warm start; masks rebuilt again)
        fg0 = {n: np.packbits(np.asarray(m, bool).ravel()).tolist() for n, m in self._fg0.items()}; fg0["_r30"] = sorted(self._r30); fg0["_r33r"] = sorted(self._r33r)
        np.savez_compressed(cache, lag=self.lag, plate=self.plate, info=json.dumps(self.info), fg0=json.dumps(fg0),
                            objects=json.dumps([{k: (v.tolist() if isinstance(v, np.ndarray) else ([x.tolist() if x is not None else None for x in v] if k == "X" else v))
                                                 for k, v in o.items() if k not in ("points", "holder")} for o in self.objects]))

    # ------------------------------------------------------------------ robot at video time
    def _video_states(self):
        ts = np.arange(self.T) + self.lag
        self.gv = {s: interp_rows(self.sp[s], ts) for s in self.arms}
        self.grip_v = {s: interp_rows(self.sp["g" + s][:, None], ts)[:, 0] for s in self.arms if "g" + s in self.sp}

    def q_at(self, t_state):
        return {s: interp_rows(self.sp[s], np.array([t_state]))[0] for s in self.arms}

    def _tool_fix(self):
        """R17 v3.6: per-arm world correction D[arm][t] = measured tool pose @ inv(FK tool pose of the state), when the dataset
        records a measured tool pose (cfg source.eef_pose_key: per frame xyz + quat wxyz per arm, arms in robot order). Some
        datasets store the joint COMMAND as state (RoboTwin joint_action; the simulated Franka lags it by up to 3 cm), while
        wrist cameras and carried objects follow the real hand. The measured poses are in the dataset's own world: one rigid
        W (dataset -> sfagen world) and one constant tool-frame offset Y per arm are fitted to all frames by least squares
        (alternating). No measured pose -> no correction (FK of the state, as before)."""
        self.dfix = self.cfix = None; key = self.ctx.cfg["source"].get("eef_pose_key")
        E = self.ctx.src.eef(self.e, key) if key else None
        if E is None:
            return
        from .camera import quat_R
        n = len(self.state); F, Em = {}, {}
        for i, s in enumerate(self.arms):
            F[s] = np.array([(self.robot.fk(self.q_at(t)), self.robot.frame(self.robot.tcp[s]))[1] for t in range(n)])
            Em[s] = np.tile(np.eye(4), (n, 1, 1)); Em[s][:, :3, 3] = E[:n, 7 * i:7 * i + 3]
            Em[s][:, :3, :3] = [quat_R(q) for q in E[:n, 7 * i + 3:7 * i + 7]]
        W, Y = align_tool_poses(F, Em)
        self.dfix = {s: W @ Em[s] @ Y[s] @ np.linalg.inv(F[s]) for s in self.arms}
        self.cfix = {s: np.linalg.inv(F[s]) @ W @ Em[s] @ Y[s] for s in self.arms}  # same correction, in the FK tool frame
        ang = np.concatenate([np.degrees(np.arccos(np.clip((np.trace(self.dfix[s][:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1))) for s in self.arms])
        tp = np.concatenate([100 * np.linalg.norm((W @ Em[s] @ Y[s])[:, :3, 3] - F[s][:, :3, 3], axis=1) for s in self.arms])
        self.tool_fix_info = {"key": key, "tool_pos_err_cm": [round(float(np.median(tp)), 3), round(float(np.percentile(tp, 95)), 3), round(float(tp.max()), 3)],
                              "rot_err_deg": [round(float(np.median(ang)), 3), round(float(np.percentile(ang, 95)), 3), round(float(ang.max()), 3)],
                              "W_t_m": W[:3, 3].round(4).tolist(), "W_yaw_deg": round(float(np.degrees(np.arctan2(W[1, 0], W[0, 0]))), 3)}

    def _fix(self, side, t_state):
        if self.dfix is None:
            return np.eye(4)
        D = self.dfix[side]; return D[int(round(min(max(float(t_state), 0), len(D) - 1)))]

    def tool_local(self, side, t_state):
        """corrected tool = FK tool @ this (identity without measured poses). Planned (new) joints have no measured pose, so
        carried objects ride on their FK tool with the source frame's tool-frame correction: source joints reproduce tcp() exactly."""
        if self.cfix is None:
            return np.eye(4)
        C = self.cfix[side]; return C[int(round(min(max(float(t_state), 0), len(C) - 1)))]

    def tcp(self, side, t_state):
        self.robot.fk(self.q_at(t_state)); return self._fix(side, t_state) @ self.robot.frame(self.robot.tcp[side])

    def robot_sil(self, j, sides=False):
        q = {s: self.gv[s][j] for s in self.arms}; g = {s: float(self.grip_v[s][j]) for s in self.grip_v}
        _, lab, _ = mesh.splat(self.G.world(self.G.placements(q, g)), self.G.gid, self.cam, dev=self.dev)
        side = np.array(self.G.side + ["X"])[lab.cpu().numpy()]
        return side if sides else np.isin(side, self.arms)

    def scene_labels(self, j):
        """Joint z-buffer of the robot and the object proxies at video frame j: per pixel the robot geometry index
        (< G.ng), G.ng + k for object k, or -1."""
        q = {s: self.gv[s][j] for s in self.arms}; g = {s: float(self.grip_v[s][j]) for s in self.grip_v}
        P = self.G.world(self.G.placements(q, g)); ids = self.G.gid
        for k, o in enumerate(self.objects):
            T = self.obj_pose(k, j + self.lag)
            Po = torch.tensor(o["points"] @ T[:3, :3].T + T[:3, 3], dtype=torch.float32, device=self.dev)
            P = torch.cat([P, Po]); ids = torch.cat([ids, torch.full((len(Po),), self.G.ng + k, dtype=torch.long, device=self.dev)])
        return mesh.splat(P, ids, self.cam, dev=self.dev)[1].cpu().numpy()

    def occluder_depth(self, j, k, cam=None, t_state=None):
        """R17: depth (m) in `cam` (default the body camera) of the frontmost robot surface or proxy of an object other
        than k, robot at state time t_state (default: video frame j + lag), inf where there is none. The box fit uses it
        to decide whether an occluder is really in front of the box."""
        t = j + self.lag if t_state is None else t_state
        q = self.q_at(t); g = {s: float(interp_rows(self.sp["g" + s][:, None], np.array([t]))[0, 0]) for s in self.grip_v}
        Ms = self.G.placements(q, g); P = self.G.world(Ms); ids = self.G.gid
        rcam = getattr(cam, "fk", None) if cam is not None else None   # v3.6: robot (state FK) seen from the FK wrist camera
        if rcam is not None:
            Pn, gn = self.G.near_points(Ms, rcam)
            dr = mesh.splat(torch.cat([P, Pn]), torch.cat([ids, gn]), rcam, dev=self.dev)[0].cpu().numpy()
            P, ids = P[:0], ids[:0]
        for i, o in enumerate(self.objects):
            if i != k:
                T = self.obj_pose(i, t)
                Po = torch.tensor(o["points"] @ T[:3, :3].T + T[:3, 3], dtype=torch.float32, device=self.dev)
                P = torch.cat([P, Po]); ids = torch.cat([ids, torch.full((len(Po),), self.G.ng + i, dtype=torch.long, device=self.dev)])
        if rcam is not None:
            return np.minimum(dr, mesh.splat(P, ids, cam, dev=self.dev)[0].cpu().numpy()) if len(P) else dr
        if cam is not None:                                # v3.3: wrist view, own finger 8-10 cm away -> dense resample
            Pn, gn = self.G.near_points(Ms, cam); P = torch.cat([P, Pn]); ids = torch.cat([ids, gn])
        return mesh.splat(P, ids, cam or self.cam, dev=self.dev)[0].cpu().numpy()

    def wrist_views(self, k, T_est, dims, n=8, settle=5, min_px=600, ref=None, grid=4):
        """R17: views of object k from the wrist cameras (config `wrist_cameras_model`) before its grasp, when it still
        rests on the table and the camera moves with the arm: [(Camera, mask, video frame, state time)]. Frames: the
        estimated box (T_est, dims) is in front of the camera with >= min_px of it inside the image and not behind the
        rendered robot (v3.3; robot rendered densely near the camera, Geometry.near_points) (v3.2: a close, tall
        object may overflow the image; the fit compares in-image pixels only); n spread evenly. Mask (v3.2, proposals as
        in CNOS / SAM-6D): SAM2 candidates from the points inside the estimated box AND from a grid x grid of single points
        over the visible estimate (the estimate may be off by more than half the object at close range), minus the
        rendered robot parts in front of the box (own fingers; v3.2: not the other arm behind it); among those that look like the object (`looks_like` vs frame-0 colours `ref`), the
        one that best overlaps the projected estimate (IoU >= 0.3). v3.4: among the object-like proposals with IoU >= 0.3,
        the one with the highest `colour_score` (whole object rather than the single face a biased estimate overlaps best;
        falls back to the IoU pick). v3.5 dropped v3.4's ">= 90 % inside the grown estimate" filter: with a short estimate it
        excluded the whole-object mask (R17 handover ep0)."""
        from .wrist import load_spec, WristCam
        spec = {n_: s_ for n_, s_ in load_spec(self.ctx).items() if n_ in self.ctx.cfg["source"].get("wrist_cameras", [])}
        if not spec:
            return []
        o = self.objects[k]
        from .object_fit import DEF as OF_DEF          # v3.8: views are chosen for an estimate at least the fit's start size, so a
        dims = np.maximum(np.asarray(dims, float), OF_DEF["size_start_m"])   # collapsed first fit cannot hide the object
        Ck = np.array([[a, b, h] for a in (-dims[0] / 2, dims[0] / 2) for b in (-dims[1] / 2, dims[1] / 2) for h in (0, dims[2])]) @ T_est[:3, :3].T + T_est[:3, 3]
        cand = []
        for name, sp_ in spec.items():
            wc = WristCam(name, sp_, self.robot)
            for j in range(0, int(np.floor(o["grasp_frame"] - self.lag - settle)), 2):
                ts = j + wc.lag; self.robot.fk(self.q_at(ts)); Cf = self.robot.frame(wc.fid) @ wc.X
                cam = wc.camera(self._fix(wc.arm, ts) @ Cf)       # v3.6: measured hand; robot drawn in its FK camera
                if self.dfix is not None:
                    cam.fk = wc.camera(Cf)
                uv, z = cam.project(Ck)
                if (z <= 0.05).any():
                    continue
                m = np.zeros((cam.H, cam.W), np.uint8); cv2.fillConvexPoly(m, np.clip(cv2.convexHull(uv.astype(np.float32)), -1e4, 1e4).astype(np.int32), 1)
                if m.sum() >= min_px * cam.W * cam.H / (640 * 480):     # min_px is at 640x480
                    vis = (m > 0) & ~self._robot_cover(cam, ts, float(z.max()) + 0.01)   # v3.3: visible = not behind the robot
                    if vis.sum() >= min_px * cam.W * cam.H / (640 * 480):
                        cand.append((name, j, ts, cam, m > 0, float(z.max()) + 0.01))
        if not cand:
            return []
        cand = [cand[i] for i in np.unique(np.linspace(0, len(cand) - 1, min(n, len(cand))).astype(int))]
        from transformers import Sam2Model, Sam2Processor
        from .segment import MODEL
        if getattr(self, "_sam_img", None) is None:
            self._sam_img = (Sam2Model.from_pretrained(MODEL).to(self.dev).eval(), Sam2Processor.from_pretrained(MODEL))
        model, proc = self._sam_img; frames = {}
        inner = np.array([[0, 0, 0.5], [0.25, 0, 0.35], [-0.25, 0, 0.65]]) * [dims[0], dims[1], dims[2]] @ T_est[:3, :3].T + T_est[:3, 3]

        cache = self.__dict__.setdefault("_wrist_emb", {}) if self.ctx.cfg.get("reconstruction", {}).get("wrist_embed_cache", True) else None

        def sam(F, pts, key=None):                      # pts: list of point lists (one SAM2 object each, equal lengths)
            inp = proc(images=F, input_points=[[[[float(u), float(v)] for u, v in p] for p in pts]], input_labels=[[[1] * len(p) for p in pts]], return_tensors="pt").to(self.dev)
            with torch.inference_mode():
                if cache is None or key is None:
                    r = model(**inp, multimask_output=True)
                else:                                   # S4n: one image encoding per wrist frame (same masks: 36/36 identical)
                    emb = cache.pop(key, None)
                    emb = [e_.to(self.dev) for e_ in emb] if emb is not None else model.get_image_embeddings(inp["pixel_values"])
                    cache[key] = [e_.cpu() for e_ in emb]
                    while len(cache) > 24:              # LRU, ~17 MB per frame
                        cache.pop(next(iter(cache)))
                    r = model(**{k_: v_ for k_, v_ in inp.items() if k_ != "pixel_values"}, image_embeddings=emb, multimask_output=True)
            ms = proc.post_process_masks(r.pred_masks.cpu(), inp["original_sizes"])[0].numpy() > 0
            return ms.reshape(-1, *ms.shape[-2:])
        out = []
        for name, j, ts, cam, prior, zfar in cand:
            if name not in frames:
                frames[name] = self.ctx.src.load(self.e, cams=[name]).frames[name]
            F = frames[name][j]; uv, _ = cam.project(inner); ok = (uv[:, 0] >= 0) & (uv[:, 0] < cam.W) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.H)
            ys, xs = np.nonzero(prior); g = (np.arange(grid) + 0.5) / grid
            pts = [[(xs.min() + a * (xs.max() - xs.min()), ys.min() + b * (ys.max() - ys.min()))] for a in g for b in g]
            ms = sam(F, pts, (name, j)) if not ok.any() else np.concatenate([sam(F, [list(uv[ok])], (name, j)), sam(F, pts, (name, j))])
            ms = ms & ~self._robot_cover(cam, ts, zfar)     # v3.2: only robot parts nearer than the box's far corner
            best, bi = None, 0.3                              # v3.2: best IoU with the estimate (fallback)
            keep = []; LF = cv2.cvtColor(F, cv2.COLOR_RGB2LAB) if ref is not None else None   # S4r: one Lab conversion per frame (per-pixel, = _lab_px)
            for m_ in ms:
                if ref is not None and looks_like(F, m_, ref, LF) is False:
                    continue
                iou = (m_ & prior).sum() / max(1, (m_ | prior).sum())
                if iou >= bi:
                    best, bi = m_, iou
                if iou >= 0.3:                                # v3.5: no "inside the grown estimate" guard (it kept a
                    keep.append(m_)                           # short estimate's face mask; colour_score rejects halo)
            if ref is not None and keep:                      # v3.4: among object-like proposals overlapping the estimate,
                sc = [colour_score(F, m_, ref, L=LF) for m_ in keep]   # the one with the most object-coloured pixels (whole object,
                if np.isfinite(max(sc)):                       # not the face that matches a narrow estimate)
                    best = keep[int(np.argmax(sc))]
            if best is not None:
                out.append((cam, best, j, ts))
        del frames; return out

    def _robot_cover(self, cam, t, z_max=np.inf):
        """pixels where the rendered robot is nearer than z_max (m) in camera cam at state time t"""
        q = self.q_at(t); g = {s: float(interp_rows(self.sp["g" + s][:, None], np.array([t]))[0, 0]) for s in self.grip_v}
        cam = getattr(cam, "fk", None) or cam                                     # v3.6: robot in its FK wrist camera
        Ms = self.G.placements(q, g); Pn, gn = self.G.near_points(Ms, cam)      # v3.3: dense near the camera
        return mesh.splat(torch.cat([self.G.world(Ms), Pn]), torch.cat([self.G.gid, gn]), cam, dev=self.dev)[0].cpu().numpy() < z_max

    def _repair(self, j, sd, thr, skip=()):
        """R05 in-place repair of the arm masks of frame j with the projected URDF (reconstruction.mask_repair = thr):
        background: drop pixels farther than 25 px (at 640 px width) from the arm's projection; ownership: drop pixels
        where an object proxy is in front; occlusion: a prompted link whose visible silhouette is covered < thr gets
        that silhouette (eroded 2 px) added. Links and owners come from the URDF only. Returns the links added."""
        sc = self.W / 640; ker = lambda px: np.ones((2 * max(1, round(px * sc)) + 1,) * 2, np.uint8)  # noqa: E731
        lab = self.scene_labels(j); ng = self.G.ng; side = np.array(self.G.side); added = 0
        for s in self.arms:
            m = (self.masks[s][j] > 0) & (cv2.dilate((sd == s).astype(np.uint8), ker(25)) > 0) & (lab < ng)
            for i in np.flatnonzero(side == s):
                vis = lab == i; n = int(vis.sum())
                if n < 30 * sc * sc or any(x in self.robot.links[i][0] for x in skip):
                    continue
                if (m & vis).sum() < thr * n:
                    er = cv2.erode(vis.astype(np.uint8), ker(2)) > 0
                    m |= er if er.any() else vis; added += 1
            self.masks[s][j] = m
        for i, a in enumerate(self.arms):                    # one owner per pixel: the z-buffer winner
            for b in self.arms[i + 1:]:
                both = (self.masks[a][j] > 0) & (self.masks[b][j] > 0); wb = both & np.isin(lab, np.flatnonzero(side == b))
                self.masks[a][j][wb] = 0; self.masks[b][j][both & ~wb] = 0
        return added

    def _fg(self, j, plate, thr=None):
        img = self.F[j]
        if self.ctx.cfg.get("reconstruction", {}).get("photometric_align"):   # R07: auto exposure is not "change"
            img = match_exposure(img, plate, ~(cv2.dilate(self.robot_sil(j).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0))
        fg = np.abs(img.astype(np.int16) - plate.astype(np.int16)).max(2) > (thr or self.fg_thr)
        return cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0

    # ------------------------------------------------------------------ plate
    def _plate(self, objects, dil=15):
        cap = self.ctx.cfg.get("reconstruction", {}).get("plate_frames")   # v9d: calibration caps the frames (spread over the demo)
        idx = np.unique(np.linspace(0, self.T - 1, min(self.T, cap)).astype(int)) if cap else np.arange(self.T)
        key = (float(self.lag), dil, len(idx))   # speed (12-04): plate(objects=False) and (True) share the robot part (same lag and camera)
        if getattr(self, "_robot_occ", (None,))[0] != key:
            self._robot_occ = (key, np.stack([np.packbits(cv2.dilate(self.robot_sil(j).astype(np.uint8), np.ones((dil, dil), np.uint8)) > 0, axis=-1) for j in idx]))
        occ = np.zeros((len(idx), self.H, self.W), bool)
        for i, j in enumerate(idx):
            m = np.unpackbits(self._robot_occ[1][i], axis=-1, count=self.W).astype(bool)
            if objects:
                for k in range(len(self.objects)):
                    m |= self.obj_sil(k, self.obj_pose(k, j + self.lag), dil=31)
            occ[i] = m
        plate = np.zeros((self.H, self.W, 3), np.uint8)
        F = torch.tensor(self.F[idx], device=self.dev); O = torch.tensor(occ, device=self.dev)
        for c in range(3):
            x = F[..., c].half().masked_fill(O, float("nan"))
            med = torch.nanmedian(x.view(len(idx), -1), dim=0).values.view(self.H, self.W)
            plate[..., c] = torch.nan_to_num(med, nan=0).clamp(0, 255).byte().cpu().numpy()
        never = occ.all(0); self.info["plate_never_free_frac" + ("_2" if objects else "_1")] = float(never.mean())
        del F, O; torch.cuda.empty_cache()
        return cv2.inpaint(plate, never.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)

    def _lag_scan(self, lags):
        js = np.linspace(40, self.T - 40, 30).astype(int); fg = [self._fg(j, self.plate, 25) for j in js]; out = {}
        for L in lags:
            self.lag = float(L); self._video_states(); s = []
            for j, f in zip(js, fg):
                r = self.robot_sil(j); roi = cv2.dilate(r.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
                ff = f & roi; s.append((ff & r).sum() / max(1, (ff | r).sum()))
            out[round(float(L), 3)] = float(np.mean(s))
        return out

    def _photometric_lag(self, rng, k=6, n_pairs=16):
        """video/state lag = the value that best re-renders real frames from nearby real frames (mean PSNR inside the
        camera-independent foreground of both frames) over `n_pairs` motion pairs (j, j+k), j on a grid offset from the
        benchmark grid so that estimation and evaluation pairs never coincide."""
        from .render import Renderer
        from .gpu_slots import wait_idle
        self.info["photometric_waited_s"] = round(wait_idle("sam2"), 1)   # S2i: SAM2 queue first (scheduling only)
        med = torch.tensor(self.F[::3], device=self.dev).float().median(0).values.cpu().numpy()
        fgm = lambda j: cv2.morphologyEx((np.abs(self.F[j].astype(np.int16) - med.astype(np.int16)).max(2) > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0  # noqa: E731
        qd = np.abs(np.gradient(np.concatenate([self.sp[s] for s in self.arms], 1), axis=0)).max(1)
        fa, fb = self.fw or (0, self.T)   # rig_calib window: masks (used by the renderer) exist only there
        cand = np.arange(fa + 17, fb - k - 10, 7); cand = cand[np.argsort(-qd[cand])]
        regions = {}
        for j in cand:   # R23: a pair with an empty foreground region has no photometric evidence (its PSNR mean was NaN,
            r_ = cv2.dilate((fgm(j) | fgm(j + k)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0   # which made every lag NaN)
            if r_.any():
                regions[j] = r_
            if len(regions) == n_pairs:
                break
        cand = np.array(list(regions), int); self.info["lag_photometric_pairs"] = len(cand)
        if not len(cand):
            self.info["lag_photometric"] = {}; self.info["lag"] = self.lag
            return float(self.lag)
        R = Renderer(self, self.dev, {**self.ctx.cfg.get("render", {}), "part_fill": False}); base = self.lag; scores = {}
        grid = [round(float(L), 6) for L in np.arange(*rng)]; win = self.ctx.cfg.get("reconstruction", {}).get("lag_window")
        if win is not None and R.cfg.get("robot_texture"):   # the full scan builds the colour bank at its first lag: same here
            self.lag = grid[0]; self._video_states(); R._cache.clear(); R.__dict__.get('_lcache', {}).clear(); R.robot_atlas()

        nth = int(self.ctx.cfg.get("reconstruction", {}).get("photometric_threads", 4))

        def one(j):
            t = j + k; q = {s: self.gv[s][t] for s in self.arms}; g = {s: float(self.grip_v[s][t]) for s in self.grip_v}
            im, _ = R.render(int(j), q, g, [self.obj_pose(kk, t + self.lag) for kk in range(len(self.objects))], exclude=(t - 5, t + 5))
            return 10 * np.log10(255 ** 2 / max(float(((im.astype(float) - self.F[t]) ** 2)[regions[j]].mean()), 1e-6))

        def score(L):
            import gc, time as _tm
            for k_ in range(6):          # S2o: a CUDA OOM (peaks of other workers on the GPU) retries this lag only (same values)
                try:
                    return score1(L)
                except torch.OutOfMemoryError:
                    if k_ == 5:
                        raise
                    R._cache.clear(); R.__dict__.get('_lcache', {}).clear(); gc.collect(); torch.cuda.empty_cache()
                    self.info["photometric_oom_retries"] = self.info.get("photometric_oom_retries", 0) + 1; _tm.sleep(3 * (k_ + 1))

        def score1(L):
            self.lag = float(L); self._video_states(); R._cache.clear(); R.__dict__.get('_lcache', {}).clear()
            if nth > 1:   # S4o: pairs rendered by threads (renderer caches hold pure per-frame values); the first pair alone builds the atlases
                from concurrent.futures import ThreadPoolExecutor
                ps = [one(cand[0])]
                with ThreadPoolExecutor(nth) as ex:
                    ps += list(ex.map(one, cand[1:]))
            else:
                ps = [one(j) for j in cand]
            scores[round(float(L), 3)] = float(np.mean(ps))
        if win is not None and self.ctx.cfg.get("reconstruction", {}).get("lag_search") == "hill":   # S4h: climb from the scan lag
            def f(L):
                if round(L, 3) not in scores:
                    score(L)
                return scores[round(L, 3)]
            best, n_ev = hill_climb(grid, base, f)
            self.info["lag_photometric_window"] = {"center": float(base), "search": "hill", "evaluated": n_ev}
            self.lag = base; self._video_states(); del R; torch.cuda.empty_cache()
            self.info["lag_photometric"] = scores; self.info["lag"] = best
            return float(best)
        if win is not None:   # speed: photometric search only around the silhouette lag, widened while the best is on an edge
            lo, hi = base - win, base + win
            while True:
                W_ = [L for L in grid if lo - 1e-9 <= L <= hi + 1e-9] or [min(grid, key=lambda L: abs(L - base))]
                for L in W_:
                    if round(L, 3) not in scores:
                        score(L)
                b = max((round(L, 3) for L in W_), key=scores.get)
                if b == round(min(W_), 3) and min(W_) > grid[0]:
                    lo -= 0.25; continue
                if b == round(max(W_), 3) and max(W_) < grid[-1]:
                    hi += 0.25; continue
                break
            self.info["lag_photometric_window"] = {"center": float(base), "half_width": float(win), "evaluated": len(scores)}
        for L in (np.arange(*rng) if win is None else []):
            self.lag = float(L); self._video_states(); R._cache.clear(); R.__dict__.get('_lcache', {}).clear(); ps = []
            for j in cand:
                t = j + k; q = {s: self.gv[s][t] for s in self.arms}; g = {s: float(self.grip_v[s][t]) for s in self.grip_v}
                im, _ = R.render(int(j), q, g, [self.obj_pose(kk, t + self.lag) for kk in range(len(self.objects))], exclude=(t - 5, t + 5))
                ps.append(10 * np.log10(255 ** 2 / max(float(((im.astype(float) - self.F[t]) ** 2)[regions[j]].mean()), 1e-6)))
            scores[round(float(L), 3)] = float(np.mean(ps))
        self.lag = base; self._video_states(); del R; torch.cuda.empty_cache()
        best = max(scores, key=scores.get); self.info["lag_photometric"] = scores; self.info["lag"] = best
        return float(best)

    # ------------------------------------------------------------------ objects
    def _fit_table(self, objs):
        """table plane height: 1-D search that maximises the IoU of a known-size cylinder's projected silhouette (placed at
        the grasp point) with the frame-0 foreground; candidates from the lowest arm point down 15 cm. Without such an
        object: lowest arm point over the source demos - 5 mm (config-independent fallback)."""
        z_hi = float(self.ctx.table_height)
        cyl = [(n, o) for n, o in objs.items() if o["proxy"]["type"] == "cylinder" and {"radius", "length"} <= set(o["proxy"])]   # size known
        if not cyl:
            self.info["table"] = {"z": z_hi, "rule": "lowest arm point - 5 mm"}; return z_hi
        n, oc = cyl[0]; p = oc["proxy"]; arm = oc["grasped_by"]; tg = self.ev[arm]["closes"][oc.get("grasp_index", 0)]
        TG = self.tcp(arm, tg); r = cv2.dilate(self.robot_sil(0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        fg = self._fg(0, self.plate) & ~r; pts = cylinder_points(p["radius"], p["length"], 0.003)
        uv0, _ = self.cam.project(TG[:3, 3][None]); roi = np.zeros(fg.shape, np.uint8); cv2.circle(roi, (int(uv0[0, 0]), int(uv0[0, 1])), 160, 1, -1)
        best, scores = None, {}
        for z in np.arange(z_hi - 0.15, z_hi + 1e-9, 0.0025):
            T = np.eye(4)
            if p.get("axis", "vertical") == "horizontal":
                ax = TG[:3, 0].copy(); ax[2] = 0; ax /= np.linalg.norm(ax) + 1e-9
                T[:3, 0], T[:3, 2] = [0, 0, 1.0], ax; T[:3, 1] = np.cross(T[:3, 2], T[:3, 0]); T[:3, 3] = [TG[0, 3], TG[1, 3], z + p["radius"]] - ax * p["length"] / 2
            else:
                T[:3, 3] = [TG[0, 3], TG[1, 3], z]
            P = (T[:3, :3] @ pts.T).T + T[:3, 3]; uv, zc = self.cam.project(P)
            ok = (zc > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)
            m = np.zeros(fg.shape, np.uint8); m[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = 1
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
            f = fg & (roi > 0); scores[round(float(z), 4)] = float((f & m).sum() / max(1, (f | m).sum()))
        zb = max(scores, key=scores.get)
        self.info["table"] = {"z": zb, "rule": f"silhouette fit of '{n}' in frame 0", "iou": scores[zb], "upper_bound_lowest_arm": z_hi}
        return zb

    def _press_signature(self, arm, tg):
        """R26e: the lowest TCP point while closed (<= 60 frames) is >= 15 frames after the close and >= 2 cm below it."""
        op = [x for x in self.ev[arm]["opens"] if x > tg]; tend = min(op[0] if op else self.T, self.T)
        z = np.array([self.tcp(arm, t)[2, 3] for t in range(tg, min(tend, tg + 60))])
        return bool(len(z) and int(np.argmin(z)) >= 15 and z[0] - z.min() >= 0.02)

    def _segment_object(self, name, oc, seeds=(), uncut=(), contacts=()):
        """seeds: extra world points of this object (R24c, a second grasp); uncut: objects whose grasps are later grasps of
        this one (R24c: they do not end its after-reference window)."""
        arm = oc["grasped_by"]; tg = self.ev[arm]["closes"][oc.get("grasp_index", 0)]
        TG = self.tcp(arm, tg); uv, _ = self.cam.project(TG[:3, 3][None]); u0, v0 = uv[0]
        z_tab = float(self.z_table)
        r = cv2.dilate(self.robot_sil(0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        # the object = what disappears when it is picked up: frame 0 vs the median of robot-free pixels AFTER the grasp
        fit = self.ctx.cfg.get("reconstruction", {}).get("object_proxy") == "fit"
        t_to = None
        if fit:     # R17: only frames before the next OTHER object is picked (else later-picked objects also "disappear")
            later = [self.ev[c2["grasped_by"]]["closes"][c2.get("grasp_index", 0)] for n2, c2 in self.ctx.cfg["objects"].items()
                     if n2 != name and n2 not in uncut]
            later = [t for t in later if t > tg + 26]
            t_to = min(later) if later else None
        ref, valid = self._after_ref(tg + 20, t_to=t_to)
        f0 = match_exposure(self.F[0], ref, valid & ~r) if self.ctx.cfg.get("reconstruction", {}).get("photometric_align") else self.F[0]
        fg = (np.abs(f0.astype(np.int16) - ref.astype(np.int16)).max(2) > self.fg_thr) & valid
        if fit:     # R17 v3.7: a change that only scales brightness (a cast shadow, often the ARM's in the later frames) is not the object
            fg &= ~illumination_change(f0, ref)
        fg = (cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0) & ~r
        order = list(self.ctx.cfg["objects"])
        for o in self.objects:
            if order.index(o["name"]) < order.index(name):      # objects segmented before this one (R24c re-segmentation: same set)
                fg &= ~self.obj_sil(self.objects.index(o), o["table"], dil=9)
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
        rn, rf = oc.get("seed_radius_px", 45), oc.get("max_radius_px", 130)
        near = np.zeros(fg.shape, np.uint8); far = np.zeros(fg.shape, np.uint8)
        for uu, vv in [(u0, v0)] + ([tuple(x) for x in self.cam.project(np.asarray(seeds, float))[0]] if len(seeds) else []):
            cv2.circle(near, (int(uu), int(vv)), rn, 1, -1); cv2.circle(far, (int(uu), int(vv)), rf, 1, -1)
        keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 40 and (near[lab == k] > 0).any()]
        m = np.isin(lab, keep) & (far > 0); m0_info = None
        m0_rule = self.ctx.cfg.get("reconstruction", {}).get("object_mask0")
        if fit and name in getattr(self, "_r37_force", {}):      # R37: the cross-demo choice (re-segmentation)
            m2, m0_info = self._r37_force[name]
            if m2.sum() >= oc.get("min_pixels", 150):
                m = m2
        elif fit and m0_rule in ("sam2_contact", "sam2_fallback"):   # R18 (rejected) / R18b
            self._m0_name = name
            m2, m0_info = self._mask0_sam2_contact(arm, tg, f0, ref, valid, r, far > 0, rule=m0_rule, cur=m)
            if m2 is not None and m2.sum() >= oc.get("min_pixels", 150):
                m = m2
        static = False; press = self._press_signature(arm, tg)        # R26e: closed in the air, then descended onto it
        if fit:
            self._fg0_pre[name] = m.copy()                   # R26e: R24's same-object evidence = the mask before R26
        if fit and oc["proxy"]["type"] == "box" and (press or len(contacts)) and (self._mask_unusable(m, z_tab, oc.get("min_pixels", 150)) or self._window_cut(m, far > 0)):   # R26f: only touched or multi-hand objects
            m2, static, g_info = self._mask0_geometry(arm, tg, r, z_tab, contacts=contacts, press=press)   # R26: nothing usable vanished -> geometry picks
            static = bool(static and press); g_info["press"] = bool(press); g_info["static"] = static
            self.info.setdefault("r26", {})[name] = g_info
            if press:                                          # R32a: closed in the air -> the contact frame is the interaction
                tg = g_info["tc"]; TG = self.tcp(arm, tg)
            if m2 is not None:
                m = m2
                if static:                                     # touched, not carried
                    V = self._finger_pts(arm, tg)              # R26c: the fingertips rest on the object's top at the press
                    g_info["min_top_z"] = float(V[:, 2].min() - 0.01) if len(V) else None   # absolute: the table estimate may be off
        elif fit and oc["proxy"]["type"] == "box" and press and m.sum() >= oc.get("min_pixels", 150):   # R26g: touched object, usable mask
            op = [x for x in self.ev[arm]["opens"] if x > tg]; tend = min(op[0] if op else self.T, self.T)
            z = np.array([self.tcp(arm, t)[2, 3] for t in range(tg, min(tend, tg + 60))]); tc = tg + int(np.argmin(z))
            static, ds, dc = self._static_test(arm, tc, tend, m, z_tab, press=True)
            g_info = {"tc": int(tc), "status": "mask kept", "press": True, "static": bool(static), "diff_static": ds, "diff_carried": dc}
            tg = tc; TG = self.tcp(arm, tg)                    # R32a
            if static:
                V = self._finger_pts(arm, tg)
                g_info["min_top_z"] = float(V[:, 2].min() - 0.01) if len(V) else None
            self.info.setdefault("r26", {})[name] = g_info
        if fit and oc["proxy"]["type"] == "box" and not static and not press and m.sum() >= oc.get("min_pixels", 150):   # R30
            m3, i30 = self._superset_comotion(arm, tg, m, r, z_tab)
            self.info.setdefault("r30", {})[name] = i30
            if m3 is not None:
                m = m3; self._r30.add(name)
        if fit:
            self._fg0[name] = m.copy()                    # frame-0 "what disappears" mask, used by the R17 box fit
        p = oc["proxy"]
        if self.ctx.cfg.get("reconstruction", {}).get("object_footprint") == "sam2" and p["type"] != "cylinder":   # R07
            from .segment import footprint_mask
            m2 = footprint_mask(self.F[0], (u0, v0), fg, self.dev)
            if m2 is not None:
                m = m2 & ~r
        if p["type"] == "cylinder":
            h_obj = p["length"] if p.get("axis", "vertical") == "vertical" else 2 * p["radius"]
        else:
            h_obj = float(np.clip(2 * (TG[2, 3] - z_tab), p.get("min_height", 0.02), p.get("max_height", 0.08))) if p.get("height") is None else p["height"]
        info = {"name": name, "seg_px": int(m.sum()), "tcp_at_grasp": TG[:3, 3].tolist(), "grasp_frame": int(tg), "search_px": int((far > 0).sum())}
        if m0_info is not None:
            info["mask0"] = m0_info
        if p["type"] == "cylinder":
            # known-size object: render-and-compare pose fit constrained by the grasp kinematics (see _fit_cylinder)
            T, iou, z_fit, s_fit = self._fit_cylinder(TG, arm, tg, p, fg, int(u0), int(v0))
            z_tab = z_fit; self.z_table = z_fit; c = T[:2, 3] if p.get("axis", "vertical") == "vertical" else (T[:3, 3] + T[:3, 2] * p["length"] / 2)[:2]
            info.update({"source": "render-and-compare (grasp-constrained)", "silhouette_iou": iou, "table_z": z_fit, "offset_along_approach_m": s_fit})
            self.info["table"] = {"z": z_fit, "rule": f"joint pose + table fit of '{name}'", "iou": iou}
            self.info.setdefault("objects", {})[name] = {**info, "proxy": "cylinder", "dims": [p["radius"], p["length"]], "centre_xy": [float(c[0]), float(c[1])],
                                                         "centre_vs_tcp_xy_mm": float(1000 * np.linalg.norm(c - TG[:2, 3]))}
            return {"name": name, "arm": arm, "grasp_frame": int(tg), "table": T, "dims": [p["radius"], p["length"]], "proxy": "cylinder", "X": [],
                    "points": cylinder_points(p["radius"], p["length"])}
        elif m.sum() >= oc.get("min_pixels", 150):
            ys, xs = np.nonzero(m); P = self.cam.backproject_plane(np.stack([xs, ys], 1).astype(float), z_tab + 0.75 * h_obj)
            c = P[:, :2].mean(0); U = np.linalg.svd(P[:, :2] - c, full_matrices=False)[2]   # thin SVD: same Vt; full built an N x N U (5 GB)
            proj = (P[:, :2] - c) @ U.T; lo, hi = np.percentile(proj, 3, 0), np.percentile(proj, 97, 0)
            c = c + ((lo + hi) / 2) @ U; ext = hi - lo; info["source"] = "segmentation"
        else:                                    # not visible in frame 0: TCP position at the grasp, TCP x-axis as long axis
            c = TG[:2, 3].copy(); U = np.eye(2); ax = TG[:2, 0]; U[0] = ax / (np.linalg.norm(ax) + 1e-9); U[1] = [-U[0, 1], U[0, 0]]
            ext = np.array([p.get("length", 0.05), 2 * p.get("radius", 0.02)]); info["source"] = "tcp_fallback"
        T = np.eye(4)
        if p["type"] == "cylinder" and p.get("axis", "vertical") == "horizontal":
            zax = np.array([U[0, 0], U[0, 1], 0.0]); xax = np.array([0, 0, 1.0]); yax = np.cross(zax, xax)
            T[:3, 0], T[:3, 1], T[:3, 2] = xax, yax, zax
            T[:3, 3] = [c[0], c[1], z_tab + p["radius"]] - zax * p["length"] / 2
            pts = cylinder_points(p["radius"], p["length"]); dims = [p["radius"], p["length"]]
        elif p["type"] == "cylinder":
            T[:3, 3] = [c[0], c[1], z_tab]; pts = cylinder_points(p["radius"], p["length"]); dims = [p["radius"], p["length"]]
        else:
            T[:3, 0] = [U[0, 0], U[0, 1], 0]; T[:3, 1] = [U[1, 0], U[1, 1], 0]; T[:3, 2] = np.cross(T[:3, 0], T[:3, 1])
            if T[2, 2] < 0:
                T[:3, 1] *= -1; T[:3, 2] = np.cross(T[:3, 0], T[:3, 1])
            T[:3, 3] = [c[0], c[1], z_tab]; dims = [float(ext[0]), float(ext[1]), h_obj]; pts = box_points(dims)
        info.update({"proxy": p["type"], "dims": dims, "centre_xy": [float(c[0]), float(c[1])],
                     "centre_vs_tcp_xy_mm": float(1000 * np.linalg.norm(c - TG[:2, 3]))})
        self.info.setdefault("objects", {})[name] = info
        return {"name": name, "arm": arm, "grasp_frame": int(tg), "table": T, "dims": dims, "proxy": p["type"], "X": [], "points": pts,
                **({"static": True, "min_top_z": self.info["r26"][name].get("min_top_z")} if static else {})}

    def _mask_unusable(self, m, z_tab, min_px=150):
        """R26 trigger: the frame-0 mask is empty or wider than the G4 maximum (50 cm) on the table plane."""
        if m.sum() < min_px:
            return True
        ys, xs = np.nonzero(m); P = self.cam.backproject_plane(np.stack([xs, ys], 1).astype(float), z_tab)[:, :2]
        q = (P - P.mean(0)) @ np.linalg.svd(P - P.mean(0), full_matrices=False)[2].T
        return bool((np.percentile(q, 97, 0) - np.percentile(q, 3, 0)).max() > 0.50)

    def _comotion_vote(self, arm, tg, m, zt):
        """R30: share of the discriminative pixels of m that match frame 0 better when moved with the hand (first frame >= 5 cm
        after the grasp); None if < 30 such pixels."""
        op = [x for x in self.ev[arm]["opens"] if x > tg]; tend = min(op[0] if op else self.T, self.T); P0 = self.tcp(arm, tg)
        fl = [f for f in range(tg, tend) if np.linalg.norm(self.tcp(arm, f)[:3, 3] - P0[:3, 3]) >= 0.05]
        if not fl or m.sum() == 0:
            return None
        f = fl[0]; jf = int(round(min(self.T - 1, max(0, f - self.lag)))); rf = cv2.dilate(self.robot_sil(jf).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ys, xs = np.nonzero(m); h = zt + 0.5 * max(0.01, P0[2, 3] - zt); X = self.cam.backproject_plane(np.stack([xs, ys], 1).astype(float), h)
        Mv = self.tcp(arm, f) @ np.linalg.inv(P0); um, zc = self.cam.project(X @ Mv[:3, :3].T + Mv[:3, 3]); um = np.round(um).astype(int)
        ok = (um[:, 0] >= 0) & (um[:, 0] < self.W) & (um[:, 1] >= 0) & (um[:, 1] < self.H) & (zc > 0.05) & ~rf[ys, xs]
        ok[ok] &= ~rf[um[ok, 1], um[ok, 0]]
        F0, Ff = self.F[0].astype(np.int16), self.F[jf].astype(np.int16)
        ds = np.abs(Ff[ys[ok], xs[ok]] - F0[ys[ok], xs[ok]]).max(1); dc = np.abs(Ff[um[ok, 1], um[ok, 0]] - F0[ys[ok], xs[ok]]).max(1)
        disc = np.abs(ds - dc) > 10
        return float((dc[disc] < ds[disc]).mean()) if disc.sum() >= 30 else None

    def _superset_comotion(self, arm, tg, m, r, z_tab):
        """R30 (PROTOCOL.md): a SAM2 candidate at the contact that contains >= 90 % of m, is >= 1.5x larger and whose extra
        pixels move with the hand replaces m (part -> whole object). -> (mask or None, info)"""
        from .segment import point_candidates
        V = self._finger_pts(arm, tg)
        if not len(V):
            return None, {"status": "no fingers"}
        dv = self.tcp(arm, tg)[:3, 3] - V.mean(0); dv /= max(np.linalg.norm(dv), 1e-9); pr = V @ dv; Vt = V[pr >= pr.max() - 0.01]   # R30b
        ut = np.round(self.cam.project(Vt)[0]).astype(int); okt = (ut[:, 0] >= 0) & (ut[:, 0] < self.W) & (ut[:, 1] >= 0) & (ut[:, 1] < self.H)
        near = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        if okt.any() and near[ut[okt, 1], ut[okt, 0]].any():
            return None, {"status": "contact on mask"}
        V = V[V[:, 2] <= V[:, 2].min() + 0.01]; uv = np.round(self.cam.project(V)[0]).astype(int)
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)]
        uv = np.unique(uv[~r[uv[:, 1], uv[:, 0]]], axis=0) if len(uv) else uv
        if not len(uv):
            return None, {"status": "no prompt"}
        sel = uv[np.random.default_rng(0).choice(len(uv), min(3, len(uv)), replace=False)]
        c0 = self.cam.project(self.tcp(arm, tg)[:3, 3][None])[0][0]; far = np.zeros(r.shape, np.uint8); cv2.circle(far, (int(c0[0]), int(c0[1])), 130, 1, -1)
        cands, _ = point_candidates(self.F[0], sel, self.dev); best, tried = None, []
        for c in cands:
            _, lab = cv2.connectedComponents(c.astype(np.uint8)); ids = {int(lab[v, u]) for u, v in sel} - {0}
            B = np.isin(lab, list(ids)) & (far > 0) & ~r
            if B.sum() < max(150, 1.5 * m.sum()) or self._window_cut(B, far > 0) or (B & m).sum() < 0.9 * m.sum():
                continue
            ys, xs = np.nonzero(B); P = self.cam.backproject_plane(np.stack([xs, ys], 1).astype(float), z_tab)[:, :2]
            q = (P - P.mean(0)) @ np.linalg.svd(P - P.mean(0), full_matrices=False)[2].T; ext = np.percentile(q, 97, 0) - np.percentile(q, 3, 0)
            if ext.min() < 0.005 or ext.max() > 0.50:
                continue
            v = self._comotion_vote(arm, tg, B & ~m, z_tab); tried.append([int(B.sum()), None if v is None else round(v, 3)])
            if v is not None and v >= 0.5 and (best is None or B.sum() > best.sum()):
                best = B
        return best, {"status": "replaced" if best is not None else "kept", "px_before": int(m.sum()), "px_after": int(best.sum()) if best is not None else None, "supersets": tried}

    def _mask0_geometry(self, arm, tg, r, z_tab, contacts=(), press=False):
        """R26 (PROTOCOL.md): frame-0 object mask chosen by geometry among SAM2's candidates prompted at the fingers at the
        contact frame tc (lowest TCP point while closed, <= 60 frames), and whether the object moved with the hand.
        -> (mask or None, static, info)."""
        from .segment import point_candidates
        op = [x for x in self.ev[arm]["opens"] if x > tg]; tend = min(op[0] if op else self.T, self.T)
        z = np.array([self.tcp(arm, t)[2, 3] for t in range(tg, min(tend, tg + 60))]); tc = tg + int(np.argmin(z)) if len(z) else tg
        info = {"tc": int(tc)}
        V = self._finger_pts(arm, tc); V = V[V[:, 2] <= V[:, 2].min() + 0.01] if len(V) else V     # R26b: the touching region
        uv = np.round(self.cam.project(V)[0]).astype(int) if len(V) else np.zeros((0, 2), int)
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)]
        pts = np.unique(uv[~r[uv[:, 1], uv[:, 0]]], axis=0) if len(uv) else uv
        if len(pts) == 0:
            info["status"] = "no prompt"; return None, False, info
        sel = pts[np.random.default_rng(0).choice(len(pts), min(3, len(pts)), replace=False)]
        P0 = self.tcp(arm, tc); uv = self.cam.project(P0[:3, 3][None])[0][0]
        far = np.zeros(r.shape, np.uint8); cv2.circle(far, (int(uv[0]), int(uv[1])), 130, 1, -1)
        touch = [np.zeros(r.shape, np.uint8)]
        for u_, v_ in sel:
            cv2.circle(touch[0], (int(u_), int(v_)), 5, 1, -1)
        for Vc in contacts:                     # R26d: every other hand holding this object
            uc = np.round(self.cam.project(Vc)[0]).astype(int); uc = uc[(uc[:, 0] >= 0) & (uc[:, 0] < self.W) & (uc[:, 1] >= 0) & (uc[:, 1] < self.H)]
            uc = np.unique(uc[~r[uc[:, 1], uc[:, 0]]], axis=0) if len(uc) else uc
            if len(uc):
                sc_ = uc[np.random.default_rng(0).choice(len(uc), min(2, len(uc)), replace=False)]; sel = np.r_[sel, sc_]
                t_ = np.zeros(r.shape, np.uint8)
                for u_, v_ in sc_:
                    cv2.circle(t_, (int(u_), int(v_)), 5, 1, -1)
                touch.append(t_); cv2.circle(far, (int(sc_[0][0]), int(sc_[0][1])), 130, 1, -1)
        cands, sc = point_candidates(self.F[0], sel, self.dev); best = None
        for c in cands:
            _, lab = cv2.connectedComponents(c.astype(np.uint8)); ids = {int(lab[v, u]) for u, v in sel} - {0}
            mc = np.isin(lab, list(ids)) & (far > 0) & ~r
            if mc.sum() < 150 or self._window_cut(mc, far > 0) or any(not (mc & (t_ > 0)).any() for t_ in touch):
                continue
            ys, xs = np.nonzero(mc); P = self.cam.backproject_plane(np.stack([xs, ys], 1).astype(float), z_tab)[:, :2]
            q = (P - P.mean(0)) @ np.linalg.svd(P - P.mean(0), full_matrices=False)[2].T; ext = np.percentile(q, 97, 0) - np.percentile(q, 3, 0)
            if ext.min() >= 0.005 and ext.max() <= 0.50 and (best is None or mc.sum() > best.sum()):
                best = mc
        info.update({"scores": [round(float(x), 3) for x in sc], "px": int(best.sum()) if best is not None else 0})
        if best is None:
            info["status"] = "no plausible candidate"; return None, False, info
        static, ds, dc = self._static_test(arm, tc, tend, best, z_tab, press=press)
        info.update({"status": "ok", "static": bool(static), "diff_static": ds, "diff_carried": dc})
        return best, bool(static), info

    def _static_test(self, arm, tc, tend, mask, z_tab, press=False, far=False):
        """R26: at the first frame f where the TCP is >= 3 cm from its contact position, does frame f match frame 0 better at
        the mask's own pixels (static) or at the pixels moved with the hand (carried)? -> (static, diff_static, diff_carried)
        R32b (press: closed in the air, cannot hold): only a push can move the object, so f must keep the fingers at contact
        height (TCP z <= contact z + 1 cm) and be >= 3 cm away horizontally; no such frame -> static."""
        P0 = self.tcp(arm, tc)
        if press:
            fl = [i for i, f in enumerate(range(tc, tend)) if self.tcp(arm, f)[2, 3] <= P0[2, 3] + 0.01 and np.linalg.norm(self.tcp(arm, f)[:2, 3] - P0[:2, 3]) >= 0.03]
        else:
            d = [np.linalg.norm(self.tcp(arm, f)[:3, 3] - P0[:3, 3]) for f in range(tc, tend)]; fl = [i for i, x in enumerate(d) if x >= 0.03]
            if far and fl:                       # R33: the farthest hand position before release (a 3 cm shift leaves a large carried object mostly on itself)
                fl = [int(np.argmax(d))]
        static, ds, dc = True, None, None
        if fl:                                   # does frame f match frame 0 better in place or moved with the hand?
            f = tc + fl[0]; jf = int(round(min(self.T - 1, max(0, f - self.lag))))
            rf = cv2.dilate(self.robot_sil(jf).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            ys, xs = np.nonzero(mask); h = z_tab + 0.5 * max(0.01, P0[2, 3] - z_tab)
            X = self.cam.backproject_plane(np.stack([xs, ys], 1).astype(float), h); Mv = self.tcp(arm, f) @ np.linalg.inv(P0)
            um, zc = self.cam.project(X @ Mv[:3, :3].T + Mv[:3, 3]); um = np.round(um).astype(int)
            F0, Ff = self.F[0].astype(np.int16), self.F[jf].astype(np.int16)
            okm = (um[:, 0] >= 0) & (um[:, 0] < self.W) & (um[:, 1] >= 0) & (um[:, 1] < self.H) & (zc > 0.05)
            okm[okm] &= ~rf[um[okm, 1], um[okm, 0]]; oks = ~rf[ys, xs]
            ds = float(np.abs(Ff[ys[oks], xs[oks]] - F0[ys[oks], xs[oks]]).max(1).mean()) if oks.sum() >= 50 else None
            dc = float(np.abs(Ff[um[okm, 1], um[okm, 0]] - F0[ys[okm], xs[okm]]).max(1).mean()) if okm.sum() >= 50 else None
            static = ds is not None and (dc is None or ds < dc)
        return bool(static), ds, dc

    def _unanchored(self, k):
        """R32c: object k's frame-0 region was not anchored at a finger contact (the contact rule saw no fingertip in view), so
        nothing ties it to the touched object; its region then comes from the contact (R33)."""
        return (self.info.get("objects", {}).get(self.objects[k]["name"], {}).get("mask0") or {}).get("status") == "no finger contact in view"

    def _no_frame0(self, k):
        """R33d: the object has no frame-0 region (its box was fitted from carried frames / wrist views only)."""
        m = self._mask0(k)
        return m is None or not np.asarray(m).any()

    def _stays_put(self, arm, tc, tend, mask):
        """R33c: at the first frame where the TCP is >= 3 cm from its contact position, the fraction of the region's visible
        (non-robot) pixels within 25 grey levels of frame 0; static iff >= 0.5 (a carried object vacates its region, a held-in-place
        one stays). No such frame (the hand never moves away) -> static. -> (static, fraction, frame)"""
        P0 = self.tcp(arm, tc)[:3, 3]
        f = next((f for f in range(tc, tend) if np.linalg.norm(self.tcp(arm, f)[:3, 3] - P0) >= 0.03), None)
        if f is None:
            return True, None, None
        jf = int(round(min(self.T - 1, max(0, f - self.lag)))); v = mask & ~(cv2.dilate(self.robot_sil(jf).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        if v.sum() < 50:
            return False, None, int(f)
        fr = float((np.abs(self.F[jf].astype(np.int16) - self.F[0].astype(np.int16)).max(2)[v] < 25).mean())
        return fr >= 0.5, round(fr, 3), int(f)

    def _finger_sil(self, arm, t):
        """image silhouette (convex hull) of `arm`'s finger meshes (geometries on its configured finger joints) at state time t,
        fingers at the gripper value commanded while holding (minimum over the next 60 frames), placed like tcp()."""
        out = np.zeros((self.H, self.W), bool); V = self._finger_pts(arm, t)
        if not len(V):
            return out
        uv, z = self.cam.project(V); uv = uv[z > 0]
        if len(uv) >= 3:
            o8 = np.zeros((self.H, self.W), np.uint8); cv2.fillConvexPoly(o8, cv2.convexHull(np.round(uv).astype(np.int32)), 1); out = o8 > 0
        return out

    def _finger_pts(self, arm, t):
        """world vertices of `arm`'s finger meshes at state time t (fingers as commanded while holding), placed like tcp()."""
        R = self.robot; g = {arm: float(np.min(self.grip_v[arm][int(t):int(t) + 60]))} if arm in self.grip_v else None
        R.fk(self.q_at(t), g); fj = {R.m.getJointId(n) for n in (R.grip[arm] or {}).get("finger_joints", [])}
        V = [P for (n, s, P), gobj in zip(R.link_points(), R.vis.geometryObjects) if gobj.parentJoint in fj]
        if not V:
            return np.zeros((0, 3))
        F = self._fix(arm, t); return np.concatenate(V) @ F[:3, :3].T + F[:3, 3]

    @staticmethod
    def _window_cut(m, far):
        """R26b: >= 25 % of the mask's contour lies within 2 px of the search-disc edge (cut by the window, not an object)."""
        m8 = m.astype(np.uint8); con = m8 & ~cv2.erode(m8, np.ones((3, 3), np.uint8))
        f8 = far.astype(np.uint8); edge = cv2.dilate(f8 & ~cv2.erode(f8, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8))
        return bool(con.sum() and (con & edge).sum() >= 0.25 * con.sum())

    def _mask0_sam2_contact(self, arm, tg, f0, ref, valid, r, far, rule="sam2_contact", cur=None):
        """R18 (object_mask0: sam2_contact): frame-0 object mask = the SAM2 candidate, prompted with <= 3 points where the raw
        change touches the closed fingers, with the best IoU against that raw change. The raw change skips the shadow filter
        (illumination_change drops grey/white objects as shadows); SAM2 segments objects, not shadows. Kept: connected parts
        containing a prompt, within max_radius_px of the grasp point, not robot. -> (mask or None, info)."""
        from .segment import point_candidates
        raw = (np.abs(f0.astype(np.int16) - ref.astype(np.int16)).max(2) > self.fg_thr) & valid
        raw = (cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0) & ~r
        for o in self.objects:
            raw &= ~self.obj_sil(self.objects.index(o), o["table"], dil=9)
        fs = self._finger_sil(arm, tg); touch = raw & (cv2.dilate(fs.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
        pts = np.argwhere(touch)[:, ::-1] if touch.any() else np.argwhere(fs)[:, ::-1]
        if len(pts) == 0:
            return None, {"rule": "sam2_contact", "status": "no finger contact in view"}
        sel = pts[np.random.default_rng(0).choice(len(pts), min(3, len(pts)), replace=False)]
        cands, sc = point_candidates(self.F[0], sel, self.dev)
        self.__dict__.setdefault("_xref", {})[getattr(self, "_m0_name", None)] = [c for c in cands if c.sum() >= 150]   # R37 references
        kept = []
        for c in cands:
            n_, lab_ = cv2.connectedComponents(c.astype(np.uint8)); ids = {int(lab_[v, u]) for u, v in sel} - {0}
            kept.append(np.isin(lab_, list(ids)) & far & ~r if ids else np.zeros_like(c))
        ious = [float((c & raw).sum() / max((c | raw).sum(), 1)) for c in kept]; k = int(np.argmax(ious))
        if rule == "sam2_fallback":   # R18b: keep the current mask unless SAM2 is confident and it holds < half of that candidate
            k = int(np.argmax(sc)); use = bool(sc[k] >= 0.85 and cur.sum() < 0.5 * kept[k].sum()); r37 = None
            if not cur.any() and self.ctx.cfg.get("reconstruction", {}).get("xdemo_board"):   # R37: nothing vanished -> vote after all objects
                self.__dict__.setdefault("_r37_pending", {})[getattr(self, "_m0_name", None)] = ([c & ~r for c in cands], sc); r37 = {"pending": True}   # raw candidates (prototype), robot removed
            return (kept[k] if use else None), {"rule": rule, "status": "ok", "switched": use, "cur_px": int(cur.sum()), "prompts": sel.tolist(),
                                                "from": "finger contact" if touch.any() else "fingers", "ious": [round(x, 3) for x in ious],
                                                "scores": [round(float(x), 3) for x in sc], "pick": k, "px": int(kept[k].sum()), "raw_px": int(raw.sum()),
                                                **({"r37": r37} if r37 is not None else {})}
        return kept[k], {"rule": "sam2_contact", "status": "ok", "prompts": sel.tolist(), "from": "finger contact" if touch.any() else "fingers",
                         "ious": [round(x, 3) for x in ious], "scores": [round(float(x), 3) for x in sc], "pick": k, "px": int(kept[k].sum()), "raw_px": int(raw.sum())}

    def _xdemo_tag(self):
        from .sam3_board import board_tag
        return board_tag(self.ctx.work, self.e)

    def _xdemo_round(self, cfg, rc):
        """R37 (PROTOCOL 2026-12-08): publish this demo's frame-0 references (SAM2 multimask candidates at each object's R18
        prompts, >= 150 px), then for every object whose R18b 'what disappears' mask was empty choose by the other demos' vote
        (_xdemo_choose) and re-segment it with the chosen mask."""
        d = Path(rc["xdemo_board"]); d.mkdir(parents=True, exist_ok=True); A = self.H * self.W
        out = [np.packbits(c) for cs in getattr(self, "_xref", {}).values() for c in cs]
        tag = self._xdemo_tag(); tmp = d / f".{tag}.npz"
        np.savez_compressed(tmp, F0=self.F[0], cands=np.array(out) if out else np.zeros((0, (A + 7) // 8), np.uint8)); os.replace(tmp, d / f"{tag}.npz")
        self._r37_force = {}
        for name, (kept, sc) in getattr(self, "_r37_pending", {}).items():
            k, r37 = self._xdemo_choose(kept, sc); i = [o["name"] for o in self.objects].index(name)
            m0 = dict(self.info["objects"][name].get("mask0") or {}); m0["r37"] = r37
            if k is not None:
                m0.update({"switched": True, "pick": k, "px": int(kept[k].sum())}); self._r37_force[name] = (kept[k], m0)
                eg = self.objects[i].get("extra_grasps"); self.objects[i] = self._segment_object(name, cfg["objects"][name])
                if eg is not None:
                    self.objects[i]["extra_grasps"] = eg
            else:
                self.info["objects"][name]["mask0"] = m0

    def _xdemo_choose(self, kept, sc=None):
        """R37 (registered 2026-12-07): when nothing vanished at the grasp, choose the frame-0 candidate the other demos support.
        Every reference candidate of every other demo is carried into this frame 0 through SAM2 memory and back (kept when the
        round trip has IoU >= 0.8); a candidate here is supported by a demo when one of its kept transfers overlaps it with
        IoU >= 0.7. Choice: the largest candidate of 150 px .. 25 % of the image supported by >= max(2, half the other demos),
        else None (R18b unchanged). Waits up to xdemo_wait_s for all xdemo_expected references."""
        import time as _tm
        from .segment import transfer_masks
        rc = self.ctx.cfg.get("reconstruction", {}); d = Path(rc["xdemo_board"]); me = self._xdemo_tag(); t0 = _tm.time()
        ls = lambda: sorted(p for p in d.glob("*.npz") if not p.name.startswith("."))   # noqa: E731
        while len(ls()) < int(rc.get("xdemo_expected", 0)) and _tm.time() - t0 < float(rc.get("xdemo_wait_s", 120)):
            _tm.sleep(1)
        files = [p for p in ls() if p.stem != me]; A = self.H * self.W
        iou = lambda a, b: float((a & b).sum() / max(1, (a | b).sum()))   # noqa: E731
        need = max(2, int(np.ceil(0.5 * len(files)))); sup = np.zeros(len(kept), int)
        for p in files:
            z = np.load(p); fa = z["F0"]; refs = [np.unpackbits(r)[:A].reshape(self.H, self.W).astype(bool) for r in z["cands"]]
            t = transfer_masks(fa, refs, self.F[0], self.dev); keep = [(r, x) for r, x in zip(refs, t) if x.sum() >= 150]
            if not keep:
                continue
            back = transfer_masks(self.F[0], [x for _, x in keep], fa, self.dev); hit = np.zeros(len(kept), bool)
            for (r, x), b in zip(keep, back):
                if iou(b, r) >= 0.8:
                    hit |= np.array([iou(x, c) >= 0.7 for c in kept])
            sup += hit
        ok = [i for i, c in enumerate(kept) if sup[i] >= need and 150 <= c.sum() <= 0.25 * A]
        k = max(ok, key=lambda i: kept[i].sum()) if ok else None; how = "quorum" if ok else None
        if k is None and sc is not None:   # R37b: no quorum -> SAM2's top candidate when it is also the one most supported (>= 2 demos)
            el = [i for i, c in enumerate(kept) if sup[i] >= 2 and 150 <= c.sum() <= 0.25 * A]
            top = [i for i in el if sup[i] == max(sup[j] for j in el)] if el else []
            if len(top) == 1 and top[0] == int(np.argmax(sc)):
                k, how = top[0], "agreement"
        return k, {"refs": len(files), "need": need, "support": sup.tolist(), "choice": k, "rule": how, "s": round(_tm.time() - t0, 1)}

    def _fit_object_boxes(self, rc):
        """R17 (object_proxy = "fit"): replace each box proxy by the box fitted to the SAM2 object masks of frame 0 and of the
        frames after the grasp (sfagen/object_fit.py); a config height, when given, is kept fixed. Then holders, plate and
        masks are rebuilt from the new boxes."""
        from .object_fit import fit as fit_box
        changed = False; boxes = [k for k, o in enumerate(self.objects) if o["proxy"] == "box"]
        ofc = rc.get("object_fit", {}); wv, okk, ref = {}, {}, {}
        # two passes when several objects: the occluder proxies of pass 2 are the boxes fitted in pass 1
        for _pass in range(ofc.get("passes", 2) if len(self.objects) > 1 else 1):
            for k in boxes:
                o = self.objects[k]; h = self.ctx.cfg["objects"][o["name"]]["proxy"].get("height")
                cfg_k = {**ofc, **({"fixed_height_m": h} if h is not None else {}),
                         **({"min_top_z": o["min_top_z"]} if o.get("min_top_z") is not None else {})}; m0 = self._mask0(k)   # R26c
                if ofc.get("contact_enclose"):         # R41: finger centroids of the grasps made while the object is unmoved
                    cp_ = [V.mean(0).tolist() for _, f_, V in self._grasps0(k) if len(V) and f_ <= int(o["grasp_frame"]) + 10]
                    cfg_k["contact_pts"] = cp_; self.info.setdefault("r41", {})[o["name"]] = {"points": len(cp_)}
                prev = self.info.get("object_fit", {}).get(o["name"], {}).get("x_full")
                if k not in okk:                       # v3.2: carried-frame masks that do not look like the object are dropped
                    okk[k], ref[k] = self._appearance_ok(k, m0)
                    if o["name"] in self._r33s:        # R33 static: the frame-0 state only (a moving part is not the object's pose)
                        okk[k] = np.zeros_like(okk[k])
                T, d, inf = fit_box(self, k, okk[k], cfg_k, mask0=m0, wrist=wv.get(k), x_init=prev)
                if T is not None and k not in wv:      # wrist views chosen around the estimate, refit; v3.2: twice
                    wv[k] = []
                    for _ in range(ofc.get("wrist_rounds", 2)):
                        w_ = self.wrist_views(k, T, d, ref=ref[k])
                        T2, d2, inf2 = fit_box(self, k, okk[k], cfg_k, mask0=m0, wrist=w_, x_init=inf["x_full"]) if w_ else (None,) * 3
                        if T2 is None:
                            break
                        T, d, inf, wv[k] = T2, d2, inf2, w_
                if T is not None and ofc.get("frame0_consensus", True):     # R29
                    T, d, inf = self._frame0_consensus(k, T, d, inf, okk, cfg_k, m0, wv.get(k), fit_box)
                inf = {**inf, "carried_dropped_by_appearance": int((self.obj_ok[k] & ~okk[k]).sum())}
                self.info.setdefault("object_fit", {})[o["name"]] = inf
                if T is not None:
                    o["table"], o["dims"] = T, d; changed = True
                    self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": d, "centre_xy": T[:2, 3].tolist(), "source": "fit (R17)"})
            if changed:
                self._finish_objects()          # holders / proxy points follow the new boxes before the next pass
        if changed and ofc.get("support_planes", True):
            pre = {k: (np.asarray(self.objects[k]["table"]).copy(), list(self.objects[k]["dims"]), dict(self.info["object_fit"].get(self.objects[k]["name"], {}))) for k in boxes}
            self._support_planes(boxes, ofc, wv, okk, fit_box)
            for k in boxes:                      # R29c: a support plane that contradicts frame 0 is not taken
                o = self.objects[k]; m_ = self._mask0(k); m_ = m_ if m_ is not None else (self.masks[f"obj{k}"][0] > 0 if self.obj_ok[k][0] else None)
                if m_ is None or not np.asarray(m_).any():
                    continue
                cf_, cp_ = self._box_cover(o["table"], o["dims"], m_, 0, k), self._box_cover(pre[k][0], pre[k][1], m_, 0, k)
                if cf_ < ofc.get("robust_s", 0.5) <= cp_:
                    o["table"], o["dims"] = pre[k][0], pre[k][1]; self.info["object_fit"][o["name"]] = {**pre[k][2], "support_reverted": True}
                    self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": o["dims"], "centre_xy": o["table"][:2, 3].tolist()})
                    self.info.setdefault("frame0_consensus", {}).setdefault(o["name"], {})["support_reverted"] = [round(cp_, 3), round(cf_, 3)]
            self._finish_objects()
        if changed and ofc.get("contact_complete", True):
            self._contact_complete(boxes)        # R28
        if changed and ofc.get("contact_resegment", True):   # R33 (final check): the finished box still misses a contact
            for k in boxes:
                o = self.objects[k]
                if o["name"] in self._r33 or (max(self._box_gap(np.asarray(o["table"]), o["dims"], V) for _, _, V in self._grasps0(k)) <= 0.02
                                              and not self._no_frame0(k) and not self._unanchored(k)):   # R33d: or no frame-0 region; R32c: or one not anchored at a contact
                    continue
                h = self.ctx.cfg["objects"][o["name"]]["proxy"].get("height")
                cfg_k = {**ofc, **({"fixed_height_m": h} if h is not None else {}), **({"min_top_z": o["min_top_z"]} if o.get("min_top_z") is not None else {})}
                T, d, inf = self._contact_resegment(k, np.asarray(o["table"]), o["dims"], self.info.get("object_fit", {}).get(o["name"], {}), okk, ref, wv, cfg_k, ofc, fit_box)
                if not inf.get("r33"):
                    continue
                o["table"], o["dims"] = T, d; self.info.setdefault("object_fit", {})[o["name"]] = inf
                self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": d, "centre_xy": T[:2, 3].tolist(), "source": "fit (R17)"})
                self._finish_objects()
                if ofc.get("support_planes", True):
                    self._support_planes([k], ofc, wv, okk, fit_box); self._finish_objects()
                if ofc.get("contact_complete", True):
                    self._contact_complete([k])
        if changed and ofc.get("enclose_refit_beta"):
            self._enclose_refit(boxes, ofc, okk, ref, wv, fit_box)
        if changed and ofc.get("push_detect"):
            for k in boxes:
                self._r47_push(k, ofc, okk, wv, fit_box)
        for k in boxes:                          # R29b diagnostic: frame-0 cover of the final box
            m_ = self._mask0(k); m_ = m_ if m_ is not None else (self.masks[f"obj{k}"][0] > 0 if self.obj_ok[k][0] else None)
            if m_ is not None and np.asarray(m_).any():
                self.info.setdefault("frame0_consensus", {}).setdefault(self.objects[k]["name"], {})["cover0_final"] = round(
                    self._box_cover(self.objects[k]["table"], self.objects[k]["dims"], m_, 0, k), 3)
        if changed:
            self._finish_objects(); self.plate = self._plate(objects=True)
            if self._final_masks:
                self._masks()
            else:                                # S4r: nothing reads them before the cache is written
                self.masks = None

    def _pose3(self, T, d, mask, j, k):
        """(x, y, yaw) of the box (dims, bottom z kept) that best matches `mask` at frame j on the pixels not covered by an
        arm or another object (IoU of the filled hull of the 8 projected corners): yaw grid +-30 deg / 5, then Nelder-Mead."""
        from scipy.optimize import minimize
        from .object_fit import corners
        occ = cv2.dilate(np.any([self.masks[a][j] > 0 for a in self.arms] + [self.masks[f"obj{i}"][j] > 0 for i in range(len(self.objects)) if i != k], 0).astype(np.uint8),
                         np.ones((7, 7), np.uint8)) > 0
        ok = ~occ; m = np.asarray(mask, bool) & ok
        def pose(q):
            c_, s_ = np.cos(q[2]), np.sin(q[2]); R = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]]); P = np.asarray(T, float).copy()
            P[:3, :3] = R @ P[:3, :3]; P[0, 3] += q[0]; P[1, 3] += q[1]; return P
        def f(q):
            P = pose(q); L = np.array([[x, y, z] for x in (-d[0] / 2, d[0] / 2) for y in (-d[1] / 2, d[1] / 2) for z in (0, d[2])])
            uv, _ = self.cam.project(L @ P[:3, :3].T + P[:3, 3]); sil = np.zeros(m.shape, np.uint8)
            cv2.fillConvexPoly(sil, cv2.convexHull(np.round(uv).astype(np.int32)), 1); sil = sil.astype(bool) & ok
            return 1 - (sil & m).sum() / max(1, (sil | m).sum())
        q0 = min(([0.0, 0.0, np.radians(a_)] for a_ in range(-30, 31, 5)), key=f)
        r = minimize(f, q0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "initial_simplex": np.array(q0) + np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.05]])})
        return pose(r.x), float(1 - r.fun)

    def _ecc_motion(self, k, js, m0, T, h):
        """R47b: rigid 2-D motion of the frame-0 object patch between frame 0 and js. ECC (Euclidean warp) on the blurred grey
        image over the frame-0 mask (dilated 4 px) minus every arm / other object at 0 or js (dilated 10 px). Returns (median
        displacement of the patch pixels in metres on the plane at the object's mid-height, ECC correlation gain over the identity warp);
        (0, 0) when ECC fails or < 50 px remain (no evidence of motion)."""
        occ = lambda j: np.any([self.masks[a][j] > 0 for a in self.arms] + [self.masks[f"obj{i}"][j] > 0 for i in range(len(self.objects)) if i != k], 0).astype(np.uint8)  # noqa: E731
        bad = cv2.dilate(occ(js) | occ(0), np.ones((21, 21), np.uint8)) > 0
        M = ((cv2.dilate(np.asarray(m0, np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~bad).astype(np.uint8)
        if M.sum() < 50:
            return 0.0, 0.0
        g = lambda j: cv2.GaussianBlur(cv2.cvtColor(self.F[j], cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0)  # noqa: E731
        g0, g1 = g(0), g(js); W = np.eye(2, 3, dtype=np.float32)
        try:
            cc_id = cv2.computeECC(g0, g1, M)
            cc, W = cv2.findTransformECC(g0, g1, W, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), M, 5)
        except cv2.error:
            return 0.0, 0.0
        ys, xs = np.nonzero(M); P = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float64); z = float(T[2, 3]) + float(h) / 2
        X0, X1 = self.cam.backproject_plane(P[:, :2], z), self.cam.backproject_plane(P @ W.T.astype(np.float64), z)   # on the plane at mid-height
        return float(np.median(np.linalg.norm((X1 - X0)[:, :2], axis=1))), float(cc - cc_id)

    def _r47_push(self, k, ofc, okk, wv, fit_box):
        """R47 (PROTOCOL 2026-12-08): an object pushed before its grasp (e.g. a basket turned by the object placed into it) has
        two table poses. js = the least-occluded frame in [grasp-30, grasp-5]; 3-DoF box poses at frame 0 and at js
        (_pose3); pushed iff they differ by >= 1.5 cm or >= 5 deg and both match (IoU >= 0.6). Then: refit with the static
        view at js (mask = SAM2 at js; wrist views after the push only) -> pose at the grasp T1 + dims; frame-0 pose T0 =
        _pose3 of that box at frame 0; holders table (T0) until the push frame tp -> placed (T1) -> the arm."""
        o = self.objects[k]; info = self.info.setdefault("r47", {})
        if o.get("static") or o["proxy"] != "box" or not self.obj_ok[k][0]:
            return
        g = int(o["grasp_frame"]); cand = [j for j in range(max(1, g - 30), max(1, g - 4)) if self.obj_ok[k][j]]
        if not cand:
            return
        def vis(j):
            occ = np.any([self.masks[a][j] > 0 for a in self.arms] + [self.masks[f"obj{i}"][j] > 0 for i in range(len(self.objects)) if i != k], 0)
            return int(((self.masks[f"obj{k}"][j] > 0) & ~occ).sum())
        js = max(cand, key=lambda j: (vis(j), j)); T, d = np.asarray(o["table"], float), list(o["dims"])
        m0 = self._mask0(k); m0 = np.asarray(m0, bool) if m0 is not None else self.masks[f"obj{k}"][0] > 0
        P0, i0 = self._pose3(T, d, m0, 0, k); Ps, is_ = self._pose3(T, d, self.masks[f"obj{k}"][js] > 0, js, k)
        dxy = float(np.linalg.norm(P0[:2, 3] - Ps[:2, 3])); dyaw = float(np.degrees(abs(np.arctan2(np.sin(np.arctan2(P0[1, 0], P0[0, 0]) - np.arctan2(Ps[1, 0], Ps[0, 0])),
                                                                                                np.cos(np.arctan2(P0[1, 0], P0[0, 0]) - np.arctan2(Ps[1, 0], Ps[0, 0]))))))
        occ = cv2.dilate(np.any([self.masks[a][js] > 0 for a in self.arms] + [self.masks[f"obj{i}"][js] > 0 for i in range(len(self.objects)) if i != k], 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ms = self.masks[f"obj{k}"][js] > 0; mio = float((m0 & ms & ~occ).sum() / max(1, ((m0 | ms) & ~occ).sum()))   # the object's own pixels changed
        rec_ = {"js": js, "dxy_cm": round(100 * dxy, 2), "dyaw_deg": round(dyaw, 1), "iou0": round(i0, 3), "iou_js": round(is_, 3), "mask_iou": round(mio, 3)}
        if ofc.get("push_ecc", True):            # R47b: the object's own pixels moved (mask-free; box yaw / mask noise near the fingers ignored)
            disp, gain = self._ecc_motion(k, js, m0, T, d[2]); rec_.update(ecc_disp_cm=round(100 * disp, 2), ecc_gain=round(gain, 3))
            moved = disp >= 0.01 and gain >= 0.1
        else:
            moved = (dxy >= 0.015 or dyaw >= 5) and mio < 0.9
        if not (moved and min(i0, is_) >= 0.6):
            info[o["name"]] = {**rec_, "pushed": False}; return
        tp = js                                  # first frame (every 2nd) whose unoccluded mask differs from frame 0 twice in a row
        prev = False
        for j in range(2, js, 2):
            occ = cv2.dilate(np.any([self.masks[a][j] > 0 for a in self.arms] + [self.masks[f"obj{i}"][j] > 0 for i in range(len(self.objects)) if i != k], 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            mj = self.masks[f"obj{k}"][j] > 0; ok = ~occ; low = (m0 & mj & ok).sum() < 0.9 * max(1, ((m0 | mj) & ok).sum())
            if low and prev:
                tp = j - 2; break
            prev = low
        h = self.ctx.cfg["objects"][o["name"]]["proxy"].get("height")
        cfg_k = {**ofc, **({"fixed_height_m": h} if h is not None else {}), **({"min_top_z": o["min_top_z"]} if o.get("min_top_z") is not None else {}), "static_frame": js}
        if ofc.get("contact_enclose"):
            cfg_k["contact_pts"] = [V.mean(0).tolist() for _, f_, V in self._grasps0(k) if len(V) and f_ <= g + 10]
        o["table"] = Ps; self._finish_objects()   # carried motions relative to the pose at the grasp
        T1, d1, inf = fit_box(self, k, okk[k], cfg_k, mask0=self.masks[f"obj{k}"][js] > 0, wrist=[w for w in (wv.get(k) or []) if w[2] >= tp],
                              x_init=[Ps[0, 3], Ps[1, 3], float(np.arctan2(Ps[1, 0], Ps[0, 0])), d[0], d[1], d[2], Ps[2, 3]])
        rel = lambda a_, b_: abs(a_ - b_) / max(b_, 1e-3)
        if T1 is None or max(rel(sorted(d1[:2])[0], sorted(d[:2])[0]), rel(sorted(d1[:2])[1], sorted(d[:2])[1]), rel(d1[2], d[2])) > 0.3:   # implausible refit
            o["table"] = T; self._finish_objects(); info[o["name"]] = {**rec_, "pushed": True, "status": "refit rejected", "dims_cm": None if d1 is None else [round(100 * x, 1) for x in d1]}; return
        T0, i00 = self._pose3(T1, d1, m0, 0, k)
        o["table"], o["dims"], o["push"] = T0, d1, {"t": int(tp), "T1": np.asarray(T1).tolist()}; self._finish_objects()
        self.info.setdefault("object_fit", {})[o["name"]] = {**inf, "r47_static_frame": js}
        self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": d1, "centre_xy": T0[:2, 3].tolist(), "source": "fit (R17+R47)"})
        info[o["name"]] = {**rec_, "pushed": True, "tp": int(tp), "iou0_final": round(i00, 3), "dims_cm": [round(100 * x, 1) for x in d1]}

    def _enclose_refit(self, boxes, ofc, okk, ref, wv, fit_box):
        """R43 (PROTOCOL 2026-12-08): the IoU fit trims thin parts that ARE in the masks (handles, caps, heads: an excluded part
        costs fewer pixels than the empty box corners including it). One last fit per box object, from its finished box, with
        its height and bottom fixed (an oblique camera cannot tell a tall box from a deep one under a strong enclosure), the
        Tversky enclosure (object pixels outside the box weigh beta) on every body-camera view (R43b: not on wrist views, whose
        close-range masks leak and inflated blocks / bottles in r43dev; wrist views keep the plain loss), extra yaw starts every yaw_sweep_deg
        (a round body gives the IoU fit no yaw; the thin parts decide it). Same masks, wrist views and contacts as the fit."""
        for k in boxes:
            o = self.objects[k]; T = np.asarray(o["table"], float); d = [float(x) for x in o["dims"]]
            cfg_k = {**ofc, "fixed_height_m": d[2], "wrist_min_views": 10 ** 9, "warm_only": True, "settle_best_only": True,
                     "enclose_all": bool(ofc.get("enclose_refit_all", False)), "enclose_beta0": float(ofc["enclose_refit_beta"]), "yaw_sweep_deg": float(ofc.get("enclose_yaw_step_deg", 15))}
            if ofc.get("contact_enclose"):
                cfg_k["contact_pts"] = [V.mean(0).tolist() for _, f_, V in self._grasps0(k) if len(V) and f_ <= int(o["grasp_frame"]) + 10]
            if k not in okk:
                okk[k], ref[k] = self._appearance_ok(k, self._mask0(k))
            x0 = [T[0, 3], T[1, 3], float(np.arctan2(T[1, 0], T[0, 0])), d[0], d[1], d[2], T[2, 3]]
            z0 = self.z_table; self.z_table = T[2, 3]           # bottom stays on its own support (as _support_planes)
            try:
                T2, d2, inf = fit_box(self, k, okk[k], cfg_k, mask0=self._mask0(k), wrist=wv.get(k), x_init=x0)
            finally:
                self.z_table = z0
            rec43 = {"before_cm": [round(100 * x, 1) for x in d], "after_cm": None if d2 is None else [round(100 * x, 1) for x in d2]}
            self.info.setdefault("r43", {})[o["name"]] = rec43
            if T2 is not None:
                o["table"], o["dims"] = T2, d2
                self.info.setdefault("object_fit", {})[o["name"]] = {**self.info.get("object_fit", {}).get(o["name"], {}), "r43": rec43, "x_full": inf["x_full"]}
                self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": d2, "centre_xy": T2[:2, 3].tolist()})
        self._finish_objects()

    @staticmethod
    def _box_gap(T, d, V):
        """distance (m) of the nearest of the points V to the box (T, d) (0 inside), as G3 measures it."""
        if not len(V):
            return float("inf")
        b = (np.linalg.inv(T) @ np.c_[V, np.ones(len(V))].T).T[:, :3]
        g = np.maximum(np.c_[np.abs(b[:, 0]) - d[0] / 2, np.abs(b[:, 1]) - d[1] / 2, np.maximum(-b[:, 2], b[:, 2] - d[2])], 0)
        return float(np.linalg.norm(g, axis=1).min())

    def _grasps0(self, k, tips=False):
        """R33: [(arm, frame, finger points in frame-0 world)] for every grasp of object k (extra grasps mapped back with the
        object's pose then); tips: only the R28b tip region (vertices within 1 cm of the farthest along TCP - finger centroid)."""
        o = self.objects[k]; out = []
        for a, f, x in [(o["arm"], int(o["grasp_frame"]), False)] + [(a_, int(f_), True) for a_, f_, _ in o.get("extra_grasps", [])]:
            V = self._finger_pts(a, f)
            if tips and len(V):
                dv = self.tcp(a, f)[:3, 3] - V.mean(0); dv /= max(np.linalg.norm(dv), 1e-9); pr = V @ dv; V = V[pr >= pr.max() - 0.01]
            if x and len(V):
                M = np.asarray(o["table"]) @ np.linalg.inv(self.obj_pose(k, f + 3)); V = V @ M[:3, :3].T + M[:3, 3]
            out.append((a, f, V))
        return out

    def _contact_mask(self, k, r):
        """R33: the coarsest plausible SAM2 frame-0 region at the fingertip contacts of object k: point prompts on the tips of
        every grasp (3 main + 2 per extra grasp, seed 0), the candidate's components holding a prompt, minus robot and other
        objects' frame-0 masks; plausible = >= 150 px, touches every contact, extents 0.5-50 cm on the table plane (no search
        disc). -> (mask or None, info)"""
        from .segment import point_candidates
        z_tab = float(self.z_table); sel, touch = [], []
        others = np.zeros(r.shape, bool)
        for i, oo in enumerate(self.objects):
            if i != k and self._fg0.get(oo["name"]) is not None:
                others |= self._fg0[oo["name"]]
        for i, (a, f, V) in enumerate(self._grasps0(k, tips=True)):
            uv = np.round(self.cam.project(V)[0]).astype(int) if len(V) else np.zeros((0, 2), int)
            uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)]
            uv = np.unique(uv[~r[uv[:, 1], uv[:, 0]]], axis=0) if len(uv) else uv
            if not len(uv):
                continue
            s_ = uv[np.random.default_rng(0).choice(len(uv), min(3 if i == 0 else 2, len(uv)), replace=False)]; sel += s_.tolist()
            t_ = np.zeros(r.shape, np.uint8)
            for u_, v_ in s_:
                cv2.circle(t_, (int(u_), int(v_)), 5, 1, -1)
            touch.append(t_ > 0)
        if not sel:
            return None, {"status": "no contact in view"}
        cands, sc = point_candidates(self.F[0], np.array(sel), self.dev); best, exts = None, []
        for c in cands:
            _, lab = cv2.connectedComponents(c.astype(np.uint8)); ids = {int(lab[v, u]) for u, v in sel} - {0}
            mc = np.isin(lab, list(ids)) & ~r & ~others
            if mc.sum() < 150 or any(not (mc & t_).any() for t_ in touch):
                exts.append(None); continue
            ys, xs = np.nonzero(mc); P = self.cam.backproject_plane(np.stack([xs, ys], 1).astype(float), z_tab)[:, :2]
            q = (P - P.mean(0)) @ np.linalg.svd(P - P.mean(0), full_matrices=False)[2].T; ext = np.percentile(q, 97, 0) - np.percentile(q, 3, 0)
            exts.append([round(100 * float(x), 1) for x in ext])
            if ext.min() >= 0.005 and ext.max() <= 0.50 and (best is None or mc.sum() > best.sum()):
                best = mc
        return best, {"scores": [round(float(x), 3) for x in sc], "ext_cm": exts, "px": int(best.sum()) if best is not None else 0}

    def _contact_resegment(self, k, T, d, inf, okk, ref, wv, cfg_k, ofc, fit_box):
        """R33 (PROTOCOL.md): a fitted box that misses a fingertip contact by > 2 cm was fitted to a part (handle, lid, door,
        table patch). Once per object: the coarsest SAM2 frame-0 region at the contacts (_contact_mask), the R26 static test
        on it (R32b for press objects; static -> the frame-0 state only, no carried frames), refit with the wrist rounds;
        taken only if the new box covers >= 50 % of that region at frame 0 (R29's tau), else the old box stays."""
        o = self.objects[k]; name = o["name"]; gap = max(self._box_gap(T, d, V) for _, _, V in self._grasps0(k)); no0 = self._no_frame0(k)
        if gap <= 0.02 and not no0 and not self._unanchored(k):
            return T, d, inf
        self._r33.add(name); r = cv2.dilate(self.robot_sil(0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        cm, rec_ = self._contact_mask(k, r); rec_ = {"gap_cm": round(100 * gap, 2), "no_frame0": no0, **rec_}; self.info.setdefault("r33", {})[name] = rec_
        if cm is None:
            rec_["status"] = rec_.get("status", "no plausible candidate"); return T, d, inf
        arm, tg = o["arm"], int(o["grasp_frame"]); op = [x for x in self.ev[arm]["opens"] if x > tg]; tend = min(op[0] if op else self.T, self.T)
        press = bool(self.info.get("r26", {}).get(name, {}).get("press"))
        static, ds, dc = self._stays_put(arm, tg, tend, cm)   # R33c: a held-in-place object's visible pixels stay unchanged
        coupled = any(kind == "coupled" for _, _, kind in o.get("extra_grasps", []))
        if press:                                      # R33e: a press keeps R32b (static unless pushed) unless its region clearly left
            static = self._static_test(arm, tg, tend, cm, float(self.z_table), press=True)[0] and not (ds is not None and ds < 0.2)
        elif no0:                                      # R33e: no frame-0 region = the box was fitted from frames where it moved with the hand
            static = bool(o.get("static"))
        static = bool(static and not coupled)          # two hands closed on it and moving together: carried by both
        keep, ref_k = self._appearance_ok(k, cm)
        if static or no0:                              # R33f: no0 -> its carried-frame tracks are what gave the partial box; frame 0 + wrist only
            keep = np.zeros_like(keep)
        was = o.get("static")
        if static:
            o["static"] = True
        TN, dN, iN = fit_box(self, k, keep, cfg_k, mask0=cm, wrist=None, x_init=None); wN = []   # a new object hypothesis: cold search
        for _ in range(ofc.get("wrist_rounds", 2)):
            w_ = self.wrist_views(k, TN, dN, ref=ref_k) if TN is not None else None
            T2, d2, i2 = fit_box(self, k, keep, cfg_k, mask0=cm, wrist=w_, x_init=iN["x_full"]) if w_ else (None,) * 3
            if T2 is None:
                break
            TN, dN, iN, wN = T2, d2, i2, w_
        c0 = self._box_cover(TN, dN, cm, 0, k) if TN is not None else 0.0
        rec_.update({"press": press, "coupled": coupled, "static": bool(static), "unchanged_frac": ds, "frame": dc, "cover0": round(float(c0), 3),
                     "dims_new_cm": [round(100 * float(x), 1) for x in dN] if TN is not None else None})
        if TN is None or c0 < 0.5:
            if was is None:
                o.pop("static", None)
            rec_["status"] = "kept (new box does not cover the region)"; return T, d, inf
        self._fg0[name] = cm; self._r33r.add(name); self._r30.discard(name); okk[k] = keep; ref[k] = ref_k; wv[k] = wN
        if static or no0:                              # R33f: later fit rounds keep frame 0 + wrist only for it too
            self._r33s.add(name)
        rec_["status"] = "replaced"; return TN, dN, {**iN, "r33": True}

    def _box_cover(self, T, d, mask, j, k):
        """R29: fraction of `mask` (video frame j) inside the projected box (T, d); robot / other-object pixels excluded."""
        x, y, h = d[0] / 2, d[1] / 2, d[2]; T = np.asarray(T)
        P = np.array([[sx * x, sy * y, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0, h)]) @ T[:3, :3].T + T[:3, 3]
        uv, zc = self.cam.project(P)
        if (zc <= 0.01).any():
            return 0.0
        B = np.zeros((self.H, self.W), np.uint8); cv2.fillConvexPoly(B, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
        un = np.any([self.masks[s][j] > 0 for s in self.arms] + [self.masks[f"obj{i}"][j] > 0 for i in range(len(self.objects)) if i != k], 0)
        M = np.asarray(mask) > 0; M = M & ~un
        return float((M & (B > 0)).sum() / M.sum()) if M.sum() >= 30 else 1.0

    def _frame0_consensus(self, k, T, d, inf, okk, cfg_k, m0, wv, fit_box):
        """R29 (PROTOCOL.md): when the box covers < 50 % of the frame-0 object mask, refit anchored on frame 0 (+ wrist views)
        and keep only the carried frames whose masks that box (moved with the hand) covers >= 50 %."""
        tau = cfg_k.get("robust_s", 0.5); M0 = m0 if m0 is not None else (self.masks[f"obj{k}"][0] > 0 if self.obj_ok[k][0] else None)
        if M0 is None or not np.asarray(M0).any():
            return T, d, inf
        c0 = self._box_cover(T, d, M0, 0, k); r = {"cover0": round(c0, 3)}; rec_ = self.info.setdefault("frame0_consensus", {})
        rec_[self.objects[k]["name"]] = r
        if c0 >= tau:
            return T, d, inf
        none = np.zeros_like(okk[k]); TB, dB, iB = fit_box(self, k, none, cfg_k, mask0=m0, wrist=wv, x_init=inf.get("x_full"))
        if TB is None:
            r["refit"] = "failed"; return T, d, inf
        iT0 = np.linalg.inv(np.asarray(self.objects[k]["table"])); keep = okk[k].copy(); g0 = int(self.objects[k]["grasp_frame"] - self.lag)
        for j in np.nonzero(keep)[0]:
            if j >= g0:
                keep[j] = self._box_cover(self.obj_pose(k, j + self.lag) @ iT0 @ TB, dB, self.masks[f"obj{k}"][j] > 0, j, k) >= tau
        TC, dC, iC = fit_box(self, k, keep, cfg_k, mask0=m0, wrist=wv, x_init=iB.get("x_full"))
        cC = self._box_cover(TC, dC, M0, 0, k) if TC is not None else 0.0; cB = self._box_cover(TB, dB, M0, 0, k)
        r.update({"cover0_B": round(cB, 3), "cover0_C": round(cC, 3), "carried_kept": int(keep.sum()), "carried_before": int(okk[k].sum())})
        if TC is not None and cC >= tau:
            okk[k] = keep; r["chosen"] = "C"; return TC, dC, iC      # R29b: later passes / support planes use the kept frames
        if cB >= tau:
            okk[k] = keep; r["chosen"] = "B"; return TB, dB, iB
        r["chosen"] = "A (frame 0 not explained by a box)"; return T, d, inf   # R29c

    def _contact_complete(self, boxes):
        """R28 (PROTOCOL.md): grow each box minimally (own frame, yaw and bottom kept) to contain the finger contact region of
        every grasp of it, counted only when that region projects onto the object's frame-0 mask (<= 5 px). <= 50 cm."""
        out = self.info.setdefault("contact_complete", {})
        for k in boxes:
            o = self.objects[k]; m = self._fg0.get(o["name"]); T = np.asarray(o["table"]); d = np.asarray(o["dims"], float)
            if m is None or not m.any():
                out[o["name"]] = {"applied": False, "why": "no frame-0 mask"}; continue
            near = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0; iT = np.linalg.inv(T); pts = []; used = []
            for arm, fr, kind in [(o["arm"], o["grasp_frame"], "main")] + [tuple(x) for x in o.get("extra_grasps", [])]:
                V = self._finger_pts(arm, fr)
                if not len(V):
                    continue
                dvec = self.tcp(arm, fr)[:3, 3] - V.mean(0); dvec /= max(np.linalg.norm(dvec), 1e-9)   # R28b: approach direction
                pr = V @ dvec; V = V[pr >= pr.max() - 0.01]
                X = T @ np.linalg.inv(self.obj_pose(k, fr + 3)) if kind != "main" else np.eye(4)   # to the frame-0 pose
                V0 = V @ X[:3, :3].T + X[:3, 3]; uv = np.round(self.cam.project(V0)[0]).astype(int)
                okp = (uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)
                on = bool(okp.any() and near[uv[okp, 1], uv[okp, 0]].any())
                if not okp.any() and self.ctx.cfg.get("reconstruction", {}).get("object_fit", {}).get("contact_offimage"):   # R56
                    side = {"l": (uv[:, 0] < 0).any() and m[:, :2].sum() >= 5, "r": (uv[:, 0] >= self.W).any() and m[:, -2:].sum() >= 5,
                            "t": (uv[:, 1] < 0).any() and m[:2].sum() >= 5, "b": (uv[:, 1] >= self.H).any() and m[-2:].sum() >= 5}
                    on = any(side.values())
                used.append([arm, int(fr), on])
                if on:
                    pts.append(V0 @ iT[:3, :3].T + iT[:3, 3])
            if not pts:
                out[o["name"]] = {"applied": False, "grasps": used}; continue
            P = np.concatenate(pts); lo = np.minimum([-d[0] / 2, -d[1] / 2], P[:, :2].min(0)); hi = np.maximum([d[0] / 2, d[1] / 2], P[:, :2].max(0))
            top = max(d[2], float(P[:, 2].max())); nd = np.r_[hi - lo, top]; grow = (100 * (nd - d)).round(2).tolist()
            if nd.max() > 0.50:
                out[o["name"]] = {"applied": False, "why": "would exceed 50 cm", "grow_cm": grow, "grasps": used}; continue
            if max(grow) > 0:
                S_ = np.eye(4); S_[:2, 3] = (lo + hi) / 2; o["table"] = T @ S_; o["dims"] = [float(x) for x in nd]
                self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": o["dims"], "centre_xy": o["table"][:2, 3].tolist()})
            out[o["name"]] = {"applied": bool(max(grow) > 0), "grow_cm": grow, "dims_before": d.tolist(), "table_before": T.tolist(), "grasps": used}
        self._finish_objects()

    def _support_planes(self, boxes, ofc, wv, okk, fit_box):
        """R17 v3.2: the bottom of a resting box as a discrete choice among support-plane hypotheses. With the bottom free,
        bottom / height / in-gripper settle are coupled and the search can stop at a box sunk into the table (made taller);
        with the bottom FIXED the views separate the planes clearly. Candidates: every box's free-fit bottom (objects resting
        on one table share it; v3.2: the table rule only when no box has a free, wrist-observed bottom - it is a heuristic,
        1.7 cm low on the stack tasks); each box is refitted with its bottom fixed at each candidate (fixed fits only are
        compared). v3.8: the scene takes the candidate with the lowest SUMMED loss over the boxes (v3.2-v3.7: each box its own
        lowest, which let a poorly observed box sit 1.6 cm below the others)."""
        fi = self.info["object_fit"]; z0 = self.z_table
        free = {round(float(fi[self.objects[k]["name"]]["bottom_z"]), 4) for k in boxes if fi.get(self.objects[k]["name"], {}).get("bottom_free")}
        cands = sorted(free) if free else [round(float(z0), 4)]     # the table rule only as fallback (no image evidence)
        rp = self.ctx.work / "rig_plane.json"         # T1b: the rig's table plane (tools/rig_table.py) is always a candidate
        if rp.exists():
            cands = sorted(set(cands) | {round(float(json.loads(rp.read_text())["z"]), 4)})
        zr = Recon._rig_support(self, ofc)           # R19: None unless object_fit.support == "physical" and the plane is valid
        free_b = {k: fi.get(self.objects[k]["name"], {}).get("bottom_z") for k in boxes}   # R19: free-fit bottoms (before any choice)
        res = {}

        def fit_at(k, zs):
            o = self.objects[k]; x0 = fi.get(o["name"], {}).get("x_full"); h = self.ctx.cfg["objects"][o["name"]]["proxy"].get("height")
            cfg_k = {**ofc, **({"fixed_height_m": h} if h is not None else {}), "wrist_min_views": 10 ** 9,
                     **({"min_top_z": o["min_top_z"]} if o.get("min_top_z") is not None else {})}   # R26c''
            self.z_table = zs; xi = list(x0); xi[5] = max(x0[5], x0[5] + x0[6] - zs); xi[6] = zs   # R29d: keep the free fit's top
            T, d, inf = fit_box(self, k, okk[k], cfg_k, mask0=self._mask0(k), wrist=wv.get(k), x_init=xi); self.z_table = z0
            if T is not None:
                res[k][zs] = (T, d, inf, zs)
        fitted = [k for k in boxes if fi.get(self.objects[k]["name"], {}).get("x_full") is not None]
        for k in fitted:
            res[k] = {}
        todo = [(k, zs) for k in fitted for zs in cands]
        if zr is not None and zr in cands:   # S4g (exact under R19): only the rig plane and planes at the top of a lower box can be chosen
            for k in fitted:
                fit_at(k, zr)
            if all(zr in res[k] for k in fitted):
                tol = ofc.get("stack_tol_m", 0.015)
                tops = {j: res[j][zr][3] + res[j][zr][1][2] for j in fitted}
                todo = [(k, zs) for k in fitted for zs in cands if zs != zr and free_b.get(k) is not None and any(
                    j != k and free_b.get(j) is not None and free_b[j] < free_b[k] - tol and abs(tops[j] - zs) <= tol for j in fitted)]
                self.info.setdefault("support_fits", {})["pruned"] = len(fitted) * (len(cands) - 1) - len(todo)
            else:
                todo = [(k, zs) for k, zs in todo if zs != zr]
        for k, zs in todo:
            fit_at(k, zs)
        # v3.8: the scene's plane = lowest summed loss over the boxes; a box takes it unless its own best candidate explains its
        # views clearly better (by more than object_fit's equal-explanation tolerance unobserved_tol): a poorly observed box
        # no longer sits 1.6 cm below the others, a box resting on something else keeps its own plane.
        from .object_fit import DEF as OF_DEF
        tol = ofc.get("unobserved_tol", OF_DEF["unobserved_tol"])
        common = [zs for zs in cands if all(zs in r for r in res.values() if r)]
        shared = min(common, key=lambda zs: sum(r[zs][2]["loss"] for r in res.values() if r)) if common else None
        for k, r in res.items():
            o = self.objects[k]; tried = {zs: round(float(v[2]["loss"]), 6) for zs, v in r.items()}
            own = min(r.values(), key=lambda v: v[2]["loss"]) if r else None
            best = r[shared] if shared in r and r[shared][2]["loss"] <= own[2]["loss"] + tol else own
            sup = None
            if zr is not None and zr in r:              # R19: only supported planes (rig table, or the top of a box under it)
                sup = [zs for zs in r if abs(zs - zr) < 1e-6 or Recon._on_top_of(self, k, r[zs][0], zs, res, ofc, zr, free_b)]
                best = min((r[zs] for zs in sup), key=lambda v: v[2]["loss"])
            if best is not None:
                T, d, inf, zs = best
                fi[o["name"]] = {**inf, "carried_dropped_by_appearance": fi[o["name"]].get("carried_dropped_by_appearance"), "bottom_z": float(zs),
                                 "support_plane": {"chosen": float(zs), "fixed_losses": tried, "free_bottom": fi[o["name"]].get("bottom_z"),
                                                   **({"rule": "physical (R19)", "rig_plane": zr, "supported": sup} if sup is not None else {})}}
                o["table"], o["dims"] = T, d
                self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": d, "centre_xy": T[:2, 3].tolist(), "source": "fit (R17)"})

    def _rig_support(self, ofc):
        """R19: the rig table plane as THE support of resting boxes (object_fit.support == "physical"), or None. Valid only
        when it is not above the lowest point the robot reached in the task's demos (+ rig_support_tol_m: URDF / FK error);
        a task whose table differs from the rig's (RoboTwin place_dual_shoes: 10 cm lower) then keeps the v3.8 rule."""
        rp, la = self.ctx.work / "rig_plane.json", self.ctx.work / "lowest_arm.json"
        if ofc.get("support") != "physical" or not rp.exists():
            return None
        zr = round(float(json.loads(rp.read_text())["z"]), 4)
        if la.exists() and zr > float(json.loads(la.read_text())["z"]) + ofc.get("rig_support_tol_m", 0.03):
            self.info["rig_support"] = {"rig_plane": zr, "valid": False, "lowest_arm": float(json.loads(la.read_text())["z"])}
            return None
        self.info["rig_support"] = {"rig_plane": zr, "valid": True}
        return zr

    def _on_top_of(self, k, T, zs, res, ofc, zr, free_b):
        """R19: box k with bottom zs rests on another box j: zs within stack_tol_m of j's top (j at the rig plane fit) and
        k's centre inside j's footprint, and j observed lower than k (free-fit bottoms; two boxes cannot carry each other)."""
        tol = ofc.get("stack_tol_m", 0.015)
        for j, r in res.items():
            if j == k or not r or free_b.get(j) is None or free_b.get(k) is None or free_b[j] >= free_b[k] - tol:
                continue
            Tj, dj, _, zj = r[zr] if zr in r else min(r.values(), key=lambda v: v[2]["loss"])
            if abs(zj + dj[2] - zs) <= tol:
                p = np.linalg.inv(Tj) @ np.array([T[0, 3], T[1, 3], zs, 1.0])
                if abs(p[0]) <= dj[0] / 2 and abs(p[1]) <= dj[1] / 2:
                    return True
        return False

    def _appearance_ok(self, k, m0, min_contrast=10.0):
        """R17 v3.2: (obj_ok of object k with frames dropped whose SAM2 mask does not look like the object, frame-0 Lab
        colour or None). The video track can slide onto a shadow or table patch next to the gripper; such masks fail
        `looks_like` against the object's frame-0 colour (m0, else the SAM2 frame-0 mask). Gate off (unchanged, None) when
        there is no frame-0 mask or the object's colour is within min_contrast (Lab units) of its frame-0 surroundings."""
        ok = np.asarray(self.obj_ok[k], bool).copy(); m = m0 if m0 is not None else (self.masks[f"obj{k}"][0] > 0 if ok[0] else None)
        if m is None or np.sum(m) < 20:
            return ok, None
        m = np.asarray(m) > 0; ref = colour_lab(self.F[0], m)
        if np.linalg.norm(ref - colour_lab(self.F[0], ring(m, self.W))) < min_contrast:
            return ok, None
        for j in np.nonzero(ok)[0]:
            if j > 0 and looks_like(self.F[j], self.masks[f"obj{k}"][j] > 0, ref) is False:
                ok[j] = False
        return ok, ref

    def _mask0(self, k):
        """R39 (PROTOCOL 2026-12-08): the R17 frame-0 mask (_mask0_base) completed by SAM 3: the 'object' instance of frame 0
        (sfagen.sam3_board, robot removed) with the largest overlap replaces it when it holds >= 90 % of it, is >= 1.1x as large,
        <= 25 % of the image and does not touch the image border (2 px)."""
        m = self._mask0_base(k); rc = self.ctx.cfg.get("reconstruction", {})
        if not rc.get("sam3_board") or m is None or np.asarray(m).sum() < 150:
            return m
        m = np.asarray(m, bool); name = self.objects[k]["name"]; key = (name, int(m.sum()), hash(np.packbits(m).tobytes()))
        cache = self.__dict__.setdefault("_r39", {})
        if key not in cache:
            cache[key] = self._r39_complete(m, rc)
            self.info.setdefault("r39", {})[name] = cache[key][1]
        return cache[key][0]

    def _r46(self, k, sam):
        """R46 (PROTOCOL 2026-12-08): the SAM2 prompt frame can leak (cast shadows, table) while the tracked masks of the same
        static period are clean. Consensus c = per-pixel majority of the object's SAM2 masks over frames 0.. end of its first
        table interval (every 2nd, <= 40; votes only where the 7 px dilated arm masks do not cover the pixel; >= 3
        observations, else frame 0). If IoU(frame 0, c) < 0.8, the SAM 3 board instance (hole-filled, robot removed) that
        best matches either one decides (2 of 3): c replaces frame 0 when IoU(c, S3) >= 0.8 and >= IoU(frame 0, S3) + 0.1."""
        o = self.objects[k]; info = self.info.setdefault("r46", {}); ck = self.__dict__.setdefault("_r46c", {})
        if k in ck:
            return ck[k]
        ck[k] = sam   # unmoved until the grasp (holders are set later, in _finish_objects)
        b = o["holder"][0][2] if o.get("holder") and o["holder"][0][0] == "table" else (o["grasp_frame"] + 3 if o.get("grasp_frame") is not None else 1)
        js = np.arange(0, max(1, min(int(b), self.T)), 2)[:40]
        if len(js) < 3:
            return sam
        V = np.zeros(sam.shape, np.int32); N = np.zeros(sam.shape, np.int32)
        for j in js:
            obs = ~(cv2.dilate(np.any([self.masks[s_][j] > 0 for s_ in self.arms], 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
            V += (sam if j == 0 else self.masks[f"obj{k}"][j] > 0) & obs; N += obs
        c = np.where(N >= 3, 2 * V >= N, sam); iou = lambda a_, b_: float((a_ & b_).sum() / max(1, (a_ | b_).sum()))
        i0 = iou(sam, c)
        if i0 >= 0.8:
            return sam
        S = self._sam3_instances()
        if not S:
            info[o["name"]] = {"status": "no board", "iou_f0_cons": round(i0, 3)}; return sam
        x = max(S, key=lambda x_: max(iou(x_, sam), iou(x_, c))); ic, i3 = iou(c, x), iou(sam, x)
        use = ic >= 0.8 and ic >= i3 + 0.1
        info[o["name"]] = {"status": "consensus" if use else "kept", "iou_f0_cons": round(i0, 3), "iou_cons_s3": round(ic, 3), "iou_f0_s3": round(i3, 3),
                           "px_f0": int(sam.sum()), "px_cons": int(c.sum())}
        ck[k] = c if use else sam; return ck[k]

    def _sam3_instances(self):
        """SAM 3 board instances of frame 0 (hole-filled, robot removed); [] if no board (waits like R39)."""
        if "_s3inst" in self.__dict__:
            return self._s3inst
        import time as _tm
        from scipy.ndimage import binary_fill_holes
        from .sam3_board import board_tag
        rc = self.ctx.cfg.get("reconstruction", {}); self._s3inst = []
        if not rc.get("sam3_board"):
            return self._s3inst
        p = Path(rc["sam3_board"]) / f"{board_tag(self.ctx.work, self.e)}.npz"; t0 = _tm.time()
        while not p.exists() and _tm.time() - t0 < float(rc.get("sam3_wait_s", 180)):
            _tm.sleep(1)
        if not p.exists():
            return self._s3inst
        z = np.load(p); H, W = (int(x) for x in z["shape"])
        if not len(z["masks"]) or z["masks"].shape[1] < 2:
            return self._s3inst
        rob = cv2.dilate(np.asarray(self.robot_sil(0)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        self._s3inst = [binary_fill_holes(np.unpackbits(r)[:H * W].reshape(H, W).astype(bool)) & ~rob for r in z["masks"]]
        return self._s3inst

    def _r39_complete(self, m, rc):
        import time as _tm
        from .sam3_board import board_tag
        p = Path(rc["sam3_board"]) / f"{board_tag(self.ctx.work, self.e)}.npz"; t0 = _tm.time()
        while not p.exists() and _tm.time() - t0 < float(rc.get("sam3_wait_s", 180)):
            _tm.sleep(1)
        if not p.exists():
            return m, {"status": "no board file", "waited_s": round(_tm.time() - t0, 1)}
        z = np.load(p); H, W = (int(x) for x in z["shape"]); A = H * W
        if not len(z["masks"]) or z["masks"].shape[1] < 2:
            return m, {"status": "no instances"}
        if not hasattr(self, "_rob39"):
            self._rob39 = cv2.dilate(np.asarray(self.robot_sil(0)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        from scipy.ndimage import binary_fill_holes
        S = [np.unpackbits(r)[:A].reshape(H, W).astype(bool) for r in z["masks"]]
        if rc.get("sam3_fill_holes"):                  # R39b: a solid object's silhouette has no holes (SAM 3 leaves interiors out)
            S = [binary_fill_holes(x) for x in S]
        ov = [(x & m).sum() for x in S]; i = int(np.argmax(ov))
        s = S[i] & ~self._rob39; bands = (np.s_[:2], np.s_[-2:], np.s_[:, :2], np.s_[:, -2:])
        edge = any(s[b].any() and not (rc.get("sam3_edge_if_cut") and m[b].any()) for b in bands)   # R57b: borders m already touches are allowed
        cont = float((s & m).sum() / m.sum()); ok = cont >= 0.9 and s.sum() >= 1.1 * m.sum() and s.sum() <= 0.25 * A and not edge
        return (s if ok else m), {"status": "completed" if ok else "kept", "contain": round(cont, 3), "px_before": int(m.sum()),
                                  "px_sam3": int(s.sum()), "edge": edge, "instances": len(S), "waited_s": round(_tm.time() - t0, 1)}

    def _mask0_base(self, k):
        """R17 frame-0 object mask for the box fit: the SAM2 track (tight, no cast shadow) when >= 50 % of it lies on the
        "what disappears" region (identity guard only; v3.2: the whole SAM2 mask is kept - the intersection cut 12-20 px
        off the bottom of tall blocks, where the disappear mask is short), else the "what disappears" mask; None = use the
        SAM2 track."""
        dis = self._fg0.get(self.objects[k]["name"]); sam = (self.masks[f"obj{k}"][0] > 0) if self.obj_ok[k][0] else None
        if self.objects[k]["name"] in self._r30 or self.objects[k]["name"] in self._r33r:   # R30 superset / R33 contact region = whole object
            return dis
        if sam is not None and self.ctx.cfg.get("reconstruction", {}).get("static_consensus"):
            sam = self._r46(k, sam)
        if sam is None or dis is None:
            return dis
        inter = sam & (cv2.dilate(dis.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        return sam if inter.sum() >= 0.5 * sam.sum() else dis

    def _after_ref(self, t_from, dil=15, step=2, t_to=None):
        """per-pixel median of frames t_from <= t < t_to (default: to the end) where the pixel is free of the (dilated)
        robot; valid = observed."""
        js = np.arange(min(t_from, self.T - 1), min(self.T, t_to or self.T), step)
        if len(js) < 3:
            js = np.arange(min(t_from, self.T - 1), self.T, step)
        cap = self.ctx.cfg.get("reconstruction", {}).get("plate_frames")   # v9e: calibration caps these frames like the plate
        if cap and len(js) > cap:
            js = js[np.unique(np.linspace(0, len(js) - 1, cap).astype(int))]
        occ = np.stack([cv2.dilate(self.robot_sil(j).astype(np.uint8), np.ones((dil, dil), np.uint8)) > 0 for j in js])
        F = torch.tensor(self.F[js], device=self.dev); O = torch.tensor(occ, device=self.dev); out = np.zeros((self.H, self.W, 3), np.uint8)
        for c in range(3):
            x = F[..., c].half().masked_fill(O, float("nan"))
            out[..., c] = torch.nan_to_num(torch.nanmedian(x.view(len(js), -1), dim=0).values.view(self.H, self.W), nan=0).clamp(0, 255).byte().cpu().numpy()
        valid = ~occ.all(0); del F, O; torch.cuda.empty_cache()
        return out, valid

    def _fit_cylinder(self, TG, arm, tg, p, fg, u0, v0):
        """Pose of a known-size cylinder resting on the table, from the grasp + frame 0:
        centre = TCP + s * a + l * b (a: horizontal component of the gripper approach axis, b: horizontal closing axis,
        s in [-8, 8] cm, l in [-4, 4] cm), axis vertical, or for a lying cylinder horizontal and perpendicular to the finger
        closing axis (fingers close across the diameter); table height z fixed for the rig (`sfagen table`) or searched; maximise the IoU of the projected proxy
        silhouette with the frame-0 foreground (not robot) within 160 px of the grasp point."""
        self.robot.fk(self.q_at(tg)); fa = self.robot.finger_axis(arm)
        b_ = (fa if fa is not None else TG[:3, 1]).copy(); b_[2] = 0; b_ /= np.linalg.norm(b_) + 1e-9
        a_ = TG[:3, 2].copy(); a_[2] = 0; a_ = a_ - b_ * (a_ @ b_); a_ /= np.linalg.norm(a_) + 1e-9
        horiz = p.get("axis", "vertical") == "horizontal"
        pts = cylinder_points(p["radius"], p["length"], spacing=0.004)
        roi = np.zeros(fg.shape, np.uint8); cv2.circle(roi, (u0, v0), 160, 1, -1); f = fg & (roi > 0)
        z_hi = float(self.ctx.lowest_arm_z) - 0.005
        zs_coarse = [float(self.ctx.table_height)] if self.ctx.table_fixed else np.arange(z_hi - 0.15, z_hi + 1e-9, 0.01)
        best = (-1.0, None, None, None)
        def pose(cxy, z):
            T = np.eye(4)
            if horiz:
                zax = np.cross([0, 0, 1.0], b_); zax /= np.linalg.norm(zax); xax = np.array([0, 0, 1.0]); yax = np.cross(zax, xax)
                T[:3, 0], T[:3, 1], T[:3, 2] = xax, yax, zax; T[:3, 3] = np.array([cxy[0], cxy[1], z + p["radius"]]) - zax * p["length"] / 2
            else:
                T[:3, 3] = [cxy[0], cxy[1], z]
            return T
        def score(T):
            uv, zc = self.cam.project((T[:3, :3] @ pts.T).T + T[:3, 3]); ok = (zc > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)
            sil = np.zeros((self.H, self.W), np.uint8); sil[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = 1
            sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
            return float((sil & f).sum() / max(1, (sil | f).sum()))
        for z in zs_coarse:                                                     # coarse
            for s_ in np.arange(-0.08, 0.081, 0.01):
                for l_ in np.arange(-0.04, 0.041, 0.01):
                    cxy = TG[:2, 3] + s_ * a_[:2] + l_ * b_[:2]; sc = score(pose(cxy, z))
                    if sc > best[0]:
                        best = (sc, z, s_, l_)
        _, z0, s0, l0 = best
        for z in ([z0] if self.ctx.table_fixed else np.arange(z0 - 0.01, z0 + 0.0101, 0.0025)):    # fine
            for s_ in np.arange(s0 - 0.01, s0 + 0.0101, 0.0025):
                for l_ in np.arange(l0 - 0.01, l0 + 0.0101, 0.005):
                    if z > z_hi + 1e-9:
                        continue
                    cxy = TG[:2, 3] + s_ * a_[:2] + l_ * b_[:2]; sc = score(pose(cxy, z))
                    if sc > best[0]:
                        best = (sc, z, s_, l_)
        sc, z, s_, l_ = best
        return pose(TG[:2, 3] + s_ * a_[:2] + l_ * b_[:2], z), sc, float(z), float(s_)

    def _finish_objects(self):
        """holders: table -> grasping arm -> (hand-over to a closed arm | released on the spot)."""
        for o in self.objects:
            o["points"] = cylinder_points(o["dims"][0], o["dims"][1]) if o["proxy"] == "cylinder" else box_points(o["dims"])
            seg, arm, t = [], o["arm"], o["grasp_frame"] + 3
            seg.append(("table", 0, t)); X = []
            pose_at = lambda arm_, t_, Xm: self.tcp(arm_, t_) @ Xm  # noqa: E731
            if o.get("static"):                   # R26: touched, never carried
                o["holder"] = [("table", 0, self.T)]; o["X"] = []; continue
            pz = o.get("push")                    # R47: pushed before the grasp -> table (frame-0 pose) until tp, then placed at T1
            if pz and pz["t"] < t:
                seg[-1] = ("table", 0, pz["t"]); seg.append(("placed", pz["t"], t)); X.append(np.asarray(pz["T1"]))
            cur = np.linalg.inv(self.tcp(arm, t)) @ (np.asarray(pz["T1"]) if pz and pz["t"] < t else o["table"])
            while True:
                opens = [x for x in self.ev[arm]["opens"] if x > t]
                t_end = opens[0] if opens else self.T
                seg.append((arm, t, t_end)); X.append(cur)
                if t_end >= self.T:
                    break
                Tw = pose_at(arm, t_end, cur)
                others = [s for s in self.ev if s != arm and any(c <= t_end for c in self.ev[s]["closes"]) and
                          (lambda s_: max([c for c in self.ev[s_]["closes"] if c <= t_end] + [-1]) > max([q for q in self.ev[s_]["opens"] if q <= t_end] + [-1]))(s)]
                if others and np.linalg.norm(self.tcp(others[0], t_end)[:3, 3] - Tw[:3, 3]) < 0.25:
                    arm, t = others[0], t_end; cur = np.linalg.inv(self.tcp(arm, t)) @ Tw
                    continue
                rg = sorted(g[:2] for g in o.get("extra_grasps", []) if g[2] == "regrasp" and g[1] > t_end)   # R24: set down, picked up again
                if rg:
                    seg.append(("placed", t_end, rg[0][1] + 3)); X.append(Tw)
                    arm, t = rg[0][0], rg[0][1] + 3; cur = np.linalg.inv(self.tcp(arm, t)) @ Tw
                    continue
                seg.append(("placed", t_end, self.T)); X.append(Tw); break
            o["holder"] = seg; o["X"] = [np.asarray(x) for x in X]

    def _bridge(self, c):
        """R35: is the two-hand hold at frame c one rigid object spanning the hands? SAM2 frame-0 candidates prompted on both
        hands' fingertips (3 each, seed 0, robot excluded): bridged iff one connected component holds prompts of both hands
        and spans <= 50 cm on the table plane. -> 1.0 / 0.0 (None: a hand's tips not in view)"""
        from .segment import point_candidates
        r = cv2.dilate(self.robot_sil(0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; sel, hand = [], []
        for h, a in enumerate(sorted(self.ev)[:2]):
            V = self._finger_pts(a, c)
            if not len(V):
                return None
            dv = self.tcp(a, c)[:3, 3] - V.mean(0); dv /= max(np.linalg.norm(dv), 1e-9); pr = V @ dv; V = V[pr >= pr.max() - 0.01]
            uv = np.round(self.cam.project(V)[0]).astype(int); uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)]
            uv = np.unique(uv[~r[uv[:, 1], uv[:, 0]]], axis=0) if len(uv) else uv
            if not len(uv):
                return None
            s_ = uv[np.random.default_rng(0).choice(len(uv), min(3, len(uv)), replace=False)]; sel += s_.tolist(); hand += [h] * len(s_)
        cands, _ = point_candidates(self.F[0], np.array(sel), self.dev)
        for cnd in cands:
            _, lab = cv2.connectedComponents((cnd & ~r).astype(np.uint8))
            ids = [int(lab[v, u]) for u, v in sel]
            for i in set(ids) - {0}:
                if {h for h, j in zip(hand, ids) if j == i} == {0, 1}:
                    ys, xs = np.nonzero(lab == i); P = self.cam.backproject_plane(np.stack([xs, ys], 1).astype(float), float(self.z_table))[:, :2]
                    if np.ptp(P, 0).max() <= 0.50:
                        return 1.0
        return 0.0

    def _resolve_same_object(self, objs):
        """R24: a new grasp that autoconfig marked as possibly the other arm's object (sfagen/same_object.py) is that object in
        this demo when the kinematic test holds here and its frame-0 'what disappears' mask is empty, degenerate (nothing
        identifiable vanished there) or, for a two-handed hold, touches that object's region (R24b). It is then an extra grasp
        of the object (no box of its own) and the object is re-segmented from all its grasps (R24c)."""
        marked = {n: oc["same_object"] for n, oc in objs.items() if oc.get("same_object")}
        if not marked:
            return
        from .same_object import candidate
        tcp = {s: self.robot.tcp_from_state(self.state, s) for s in self.ev}
        for name, so in marked.items():
            k = next((o for o in self.objects if o["name"] == name), None); j = next((o for o in self.objects if o["name"] == so["of"]), None)
            if k is None or j is None:
                continue
            kind, o_arm = candidate(self.ev, tcp, k["arm"], k["grasp_frame"], len(self.action))
            mk, mj = self._fg0_pre.get(name, self._fg0.get(name)), self._fg0_pre.get(so["of"], self._fg0.get(so["of"])); ik = self.info["objects"][name]
            if mk is None or mj is None:      # frame-0 masks exist only with the R17 box fit
                continue
            px, pj = int(mk.sum()), int(mj.sum())
            empty, degen = px < objs[name].get("min_pixels", 150), px >= 0.9 * ik["search_px"]
            # R24b: k's mask was computed with j's region removed (obj_sil(j, dil=9)), so 'same thing' = it touches that region
            sil_j = cv2.dilate(self.obj_sil(self.objects.index(j), j["table"], dil=9).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            touch = int((mk & sil_j).sum()) if px and pj else 0
            bridge = self._bridge(int(k["grasp_frame"])) if kind == "coupled" and touch < 20 else None
            merged = kind == so["kind"] and o_arm == j["arm"] and (empty or degen or (kind == "coupled" and (touch >= 20 or (bridge or 0) >= 0.8)))
            self.info.setdefault("same_object", {})[name] = {"of": so["of"], "kind_marked": so["kind"], "kind_here": kind, "px": px,
                                                             "degenerate": bool(degen), "touch_px": touch, "bridge": bridge, "merged": bool(merged)}
            if merged:
                c = int(k["grasp_frame"]); j.setdefault("extra_grasps", []).append([k["arm"], c, kind])
                if kind == "coupled":     # R24c: k's grasp point carried back rigidly to frame 0 with o's TCP
                    p0 = self.tcp(o_arm, j["grasp_frame"]) @ np.linalg.inv(self.tcp(o_arm, c)) @ np.r_[self.tcp(k["arm"], c)[:3, 3], 1.0]
                    j.setdefault("_seeds", []).append(p0[:3].tolist())
                    Vk = self._finger_pts(k["arm"], c)                   # R26d: k's contact region at frame 0
                    if len(Vk):
                        M = self.tcp(o_arm, j["grasp_frame"]) @ np.linalg.inv(self.tcp(o_arm, c)); Vk = Vk[Vk[:, 2] <= Vk[:, 2].min() + 0.01]
                        j.setdefault("_contacts", []).append((Vk @ M[:3, :3].T + M[:3, 3]).tolist())
                j.setdefault("_uncut", []).append(name); self.objects.remove(k); self._fg0.pop(name, None)
        for i, j in enumerate(self.objects):      # R24c: re-segment a merged object from all its grasps
            if "_uncut" in j:
                eg, sd, uc, ct = j["extra_grasps"], j.pop("_seeds", []), j.pop("_uncut"), j.pop("_contacts", [])
                self.objects[i] = self._segment_object(j["name"], objs[j["name"]], seeds=sd, uncut=set(uc), contacts=[np.asarray(x) for x in ct])
                self.objects[i]["extra_grasps"] = eg
                self.info["objects"][j["name"]]["r24c"] = {"seeds": sd, "uncut": uc}

    def obj_pose(self, k, t_state):
        o = self.objects[k]; t = float(t_state); xi = 0
        for (h, a, b) in o["holder"]:
            if h == "table" and t < b:
                return o["table"]
            if h in self.arms:
                if t < b:
                    return self.tcp(h, t) @ o["X"][xi]
                xi += 1
            if h == "placed":
                if t < b or b >= self.T:
                    return o["X"][xi]
                xi += 1                       # R24: placed, then picked up again
        return o["table"]

    def holder_at(self, k, t):
        for (h, a, b) in self.objects[k]["holder"]:
            if a <= t < b:
                return h
        return "table"

    def obj_sil(self, k, Tw, dil=1):
        o = self.objects[k]; P = (Tw[:3, :3] @ o["points"][::4].T).T + Tw[:3, 3]
        uv, zc = self.cam.project(P); ok = (zc > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)
        m = np.zeros((self.H, self.W), np.uint8); m[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        return cv2.dilate(m, np.ones((dil, dil), np.uint8)) > 0 if dil > 1 else m > 0

    # ------------------------------------------------------------------ masks
    def _masks(self):
        """arm masks: SAM2 video segmentation prompted from the URDF (reconstruction.robot_masks = "sam2", default) or the
        z-buffered mesh silhouettes ("mesh"); object masks: plate-difference foreground in the dilated proxy silhouette."""
        rc = self.ctx.cfg.get("reconstruction", {}); mode = rc.get("robot_masks", "sam2")
        self.masks = {s: np.zeros((self.T, self.H, self.W), np.uint8) for s in self.arms}
        for k in range(len(self.objects)):
            self.masks[f"obj{k}"] = np.zeros((self.T, self.H, self.W), np.uint8)
        sam = None; cut = rc.get("prompt_object_cut", "neighbourhood"); rep = rc.get("mask_repair"); skip = tuple(rc.get("sam2_exclude_links", []))
        if mode == "sam2":
            so = rc.get("object_masks", "plate") == "sam2" and bool(self.objects)   # R06: objects as SAM2 tracks
            from .segment import cache_name
            cp = self.ctx.cache_dir / cache_name(rc, self.e, bool(self.objects))
            if cp.exists():
                z = np.load(cp); sam = {s: z[s] for s in z.files}
            else:
                from .segment import segment_arms
                from . import segment
                seed0 = {k: self._fg0[o["name"]] for k, o in enumerate(self.objects) if o["name"] in self._fg0} if rc.get("object_track_seed") == "mask0" else None   # R20
                cover = None
                if rc.get("object_track_seed") == "mask0_if_missed":   # R21: candidates = frame-0 masks that hold a finger-contact prompt
                    cover = rc.get("object_track_seed_cover", 0.4); seed0 = {}
                    for k, o in enumerate(self.objects):
                        m0 = self._fg0.get(o["name"]); pr0 = (self.info.get("objects", {}).get(o["name"], {}).get("mask0") or {}).get("prompts") or []
                        if m0 is None or not pr0:
                            continue
                        md = cv2.dilate(np.asarray(m0, np.uint8), np.ones((7, 7), np.uint8)) > 0
                        if any(md[int(v), int(u)] for u, v in pr0 if 0 <= int(v) < self.H and 0 <= int(u) < self.W):
                            seed0[k] = m0
                from .gpu_slots import gpu_slot
                import time; _tq = time.time()
                with gpu_slot("sam2"):   # S2b: at most SFAGEN_SAM2_SLOTS demos per GPU in SAM2 video at once (memory peak; no numeric change)
                    _tr = time.time()
                    sam, meta = segment_arms(self, self.dev, rc.get("sam2_keyframe_every", 15), skip, cut=cut, objects=so, object_prompt_kind=rc.get("object_prompt", "mask"), arm_prompt_kind=rc.get("arm_prompt", "hull"), model_name=rc.get("sam2_model") or segment.MODEL, frames=self.fw, seed0=seed0, seed0_cover=cover)
                from .gpu_slots import leave_order_nice   # S2g: the last demo out of the SAM2 queue keeps the highest CPU priority
                self.info["sam2_leave_order"] = leave_order_nice("sam2", re.sub(r"[^A-Za-z0-9_.-]", "_", str(self.ctx.work.parent))[-80:])
                meta = {**meta, "slot_wait_s": round(_tr - _tq, 1), "run_s": round(time.time() - _tr, 1)}   # timing only
                np.savez_compressed(cp, **sam); self.info["sam2"] = meta
        self.obj_ok = {k: (np.asarray(sam[f"objok{k}"], bool) if sam is not None and f"objok{k}" in sam else np.zeros(self.T, bool)) for k in range(len(self.objects))}
        self.repaired_links = 0
        for j in range(*(self.fw or (0, self.T))):     # rig_calib window: masks outside it are never read (stay 0)
            sd = self.robot_sil(j, sides=True); robot = np.isin(sd, self.arms)
            for s in self.arms:
                self.masks[s][j] = sam[s][j] if sam is not None else (sd == s)
            if sam is not None and rep:
                self.repaired_links += self._repair(j, sd, float(rep), skip)
            if sam is not None:
                robot = robot | np.any([self.masks[s][j] > 0 for s in self.arms], axis=0)
            fg = self._fg(j, self.plate, 25)
            for k in range(len(self.objects)):
                if sam is not None and f"objok{k}" in sam and sam[f"objok{k}"][j]:
                    self.masks[f"obj{k}"][j] = sam[f"obj{k}"][j] & ~np.any([self.masks[s][j] > 0 for s in self.arms], axis=0)
                else:
                    self.masks[f"obj{k}"][j] = self.obj_sil(k, self.obj_pose(k, j + self.lag), dil=21) & fg & ~robot
                for s in self.arms:
                    self.masks[s][j][self.masks[f"obj{k}"][j] > 0] = 0
