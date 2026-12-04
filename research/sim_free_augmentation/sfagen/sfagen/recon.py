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
import json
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


def colour_lab(img, m):
    """R17 v3.2: median Lab colour (OpenCV 8-bit scale) of the pixels of RGB img under mask m."""
    return np.median(cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[np.asarray(m) > 0].astype(np.float32), axis=0)


def ring(m, img_w, px=15):
    k = 2 * max(1, round(px * img_w / 640)) + 1; m = np.asarray(m) > 0
    return (cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~m


def looks_like(img, m, ref):
    """R17 v3.2 appearance gate (proposal scoring as in CNOS / SAM-6D, here by colour): mask m shows the object when its
    median Lab colour is closer to the object's frame-0 colour `ref` than to the ring of pixels around m in the same
    image. None (cannot judge: tiny mask or ring) is treated by callers as a pass."""
    m = np.asarray(m) > 0; r = ring(m, img.shape[1])
    if m.sum() < 20 or r.sum() < 20:
        return None
    c = colour_lab(img, m); return bool(np.linalg.norm(c - ref) < np.linalg.norm(c - colour_lab(img, r)))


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


def colour_score(img, m, ref, margin=0.5):
    """R17 v3.4 per-pixel version of looks_like: pixels of m clearly of the object's colour (Lab distance to `ref` below
    `margin` x the distance to the colour of the ring around m) minus the others. Ranks SAM2 granularities (one face vs the
    whole object vs object + tinted halo) without using the box estimate, so a biased estimate cannot pick a part mask.
    -inf when the ring is too small to judge."""
    m = np.asarray(m) > 0; r = ring(m, img.shape[1])
    if m.sum() < 20 or r.sum() < 20:
        return -np.inf
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[m].astype(np.float32)
    o = np.linalg.norm(lab - ref, axis=1) < margin * np.linalg.norm(lab - colour_lab(img, r), axis=1)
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


class Recon:
    def __init__(self, ctx, e, device="cuda:0", verbose=False):
        self.ctx, self.e, self.dev = ctx, e, device; self._fg0 = {}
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
            return
        self.info = {"tool_fix": getattr(self, "tool_fix_info", None)}
        fixed = rc.get("lag_fixed")   # speed: rig timing calibration (like the per-rig camera, R16); no per-demo lag search
        self.lag = float(fixed if fixed is not None else rc.get("lag_default", 0.0)); self._video_states()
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
        self.info["lag"] = self.lag
        self.z_table = self._fit_table(cfg["objects"])
        for name, oc in cfg["objects"].items():
            self.objects.append(self._segment_object(name, oc))
        self._finish_objects()
        self.plate = self._plate(objects=True)
        self._masks()
        masks_only = rc.get("masks_only", False)   # speed (camera calibration): arm/object masks + scan lag only, no box fit / photometric lag
        if masks_only:
            self.info["masks_only"] = True
        if rc.get("object_proxy") == "fit" and self.objects and not masks_only:        # R17: box from render-and-compare over the trajectory
            self._fit_object_boxes(rc)
        if fixed is not None:
            self.info["lag_source"] = "lag_fixed (rig)"
        elif masks_only and rc.get("masks_only_lag", "scan") == "scan":
            self.info["lag_source"] = "scan only (masks_only)"
        elif rc.get("lag_method", "photometric") == "photometric":
            L = self._photometric_lag(rc.get("lag_candidates", [-3.0, 0.51, 0.25]), n_pairs=rc.get("lag_pairs", 16))
            if L != self.lag:
                self.lag = L; self._video_states(); self.plate = self._plate(objects=True); self._masks()
        if rc.get("object_proxy") == "fit" and self.objects and not masks_only:    # R17 v3.2: refit once at the final lag on the masks rebuilt
            self.info["object_fit_round1"] = {o["name"]: {"dims": np.asarray(o["dims"]).tolist(), "lag": float(self.lag)} for o in self.objects}
            self._fit_object_boxes(rc)                          # around the fitted boxes (warm start; masks rebuilt again)
        np.savez_compressed(cache, lag=self.lag, plate=self.plate, info=json.dumps(self.info),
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

        def sam(F, pts):                                # pts: list of point lists (one SAM2 object each, equal lengths)
            inp = proc(images=F, input_points=[[[[float(u), float(v)] for u, v in p] for p in pts]], input_labels=[[[1] * len(p) for p in pts]], return_tensors="pt").to(self.dev)
            with torch.inference_mode():
                r = model(**inp, multimask_output=True)
            ms = proc.post_process_masks(r.pred_masks.cpu(), inp["original_sizes"])[0].numpy() > 0
            return ms.reshape(-1, *ms.shape[-2:])
        out = []
        for name, j, ts, cam, prior, zfar in cand:
            if name not in frames:
                frames[name] = self.ctx.src.load(self.e, cams=[name]).frames[name]
            F = frames[name][j]; uv, _ = cam.project(inner); ok = (uv[:, 0] >= 0) & (uv[:, 0] < cam.W) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.H)
            ys, xs = np.nonzero(prior); g = (np.arange(grid) + 0.5) / grid
            pts = [[(xs.min() + a * (xs.max() - xs.min()), ys.min() + b * (ys.max() - ys.min()))] for a in g for b in g]
            ms = sam(F, pts) if not ok.any() else np.concatenate([sam(F, [list(uv[ok])]), sam(F, pts)])
            ms = ms & ~self._robot_cover(cam, ts, zfar)     # v3.2: only robot parts nearer than the box's far corner
            best, bi = None, 0.3                              # v3.2: best IoU with the estimate (fallback)
            keep = []
            for m_ in ms:
                if ref is not None and looks_like(F, m_, ref) is False:
                    continue
                iou = (m_ & prior).sum() / max(1, (m_ | prior).sum())
                if iou >= bi:
                    best, bi = m_, iou
                if iou >= 0.3:                                # v3.5: no "inside the grown estimate" guard (it kept a
                    keep.append(m_)                           # short estimate's face mask; colour_score rejects halo)
            if ref is not None and keep:                      # v3.4: among object-like proposals overlapping the estimate,
                sc = [colour_score(F, m_, ref) for m_ in keep]   # the one with the most object-coloured pixels (whole object,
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
        med = torch.tensor(self.F[::3], device=self.dev).float().median(0).values.cpu().numpy()
        fgm = lambda j: cv2.morphologyEx((np.abs(self.F[j].astype(np.int16) - med.astype(np.int16)).max(2) > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0  # noqa: E731
        qd = np.abs(np.gradient(np.concatenate([self.sp[s] for s in self.arms], 1), axis=0)).max(1)
        fa, fb = self.fw or (0, self.T)   # rig_calib window: masks (used by the renderer) exist only there
        cand = np.arange(fa + 17, fb - k - 10, 7); cand = cand[np.argsort(-qd[cand])][:n_pairs]
        R = Renderer(self, self.dev, {**self.ctx.cfg.get("render", {}), "part_fill": False}); base = self.lag; scores = {}
        regions = {j: cv2.dilate((fgm(j) | fgm(j + k)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0 for j in cand}
        grid = [round(float(L), 6) for L in np.arange(*rng)]; win = self.ctx.cfg.get("reconstruction", {}).get("lag_window")
        if win is not None and R.cfg.get("robot_texture"):   # the full scan builds the colour bank at its first lag: same here
            self.lag = grid[0]; self._video_states(); R._cache.clear(); R.__dict__.get('_lcache', {}).clear(); R.robot_atlas()

        def score(L):
            self.lag = float(L); self._video_states(); R._cache.clear(); R.__dict__.get('_lcache', {}).clear(); ps = []
            for j in cand:
                t = j + k; q = {s: self.gv[s][t] for s in self.arms}; g = {s: float(self.grip_v[s][t]) for s in self.grip_v}
                im, _ = R.render(int(j), q, g, [self.obj_pose(kk, t + self.lag) for kk in range(len(self.objects))], exclude=(t - 5, t + 5))
                ps.append(10 * np.log10(255 ** 2 / max(float(((im.astype(float) - self.F[t]) ** 2)[regions[j]].mean()), 1e-6)))
            scores[round(float(L), 3)] = float(np.mean(ps))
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

    def _segment_object(self, name, oc):
        arm = oc["grasped_by"]; tg = self.ev[arm]["closes"][oc.get("grasp_index", 0)]
        TG = self.tcp(arm, tg); uv, _ = self.cam.project(TG[:3, 3][None]); u0, v0 = uv[0]
        z_tab = float(self.z_table)
        r = cv2.dilate(self.robot_sil(0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        # the object = what disappears when it is picked up: frame 0 vs the median of robot-free pixels AFTER the grasp
        fit = self.ctx.cfg.get("reconstruction", {}).get("object_proxy") == "fit"
        t_to = None
        if fit:     # R17: only frames before the next OTHER object is picked (else later-picked objects also "disappear")
            later = [self.ev[c2["grasped_by"]]["closes"][c2.get("grasp_index", 0)] for n2, c2 in self.ctx.cfg["objects"].items() if n2 != name]
            later = [t for t in later if t > tg + 26]
            t_to = min(later) if later else None
        ref, valid = self._after_ref(tg + 20, t_to=t_to)
        f0 = match_exposure(self.F[0], ref, valid & ~r) if self.ctx.cfg.get("reconstruction", {}).get("photometric_align") else self.F[0]
        fg = (np.abs(f0.astype(np.int16) - ref.astype(np.int16)).max(2) > self.fg_thr) & valid
        if fit:     # R17 v3.7: a change that only scales brightness (a cast shadow, often the ARM's in the later frames) is not the object
            fg &= ~illumination_change(f0, ref)
        fg = (cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0) & ~r
        for o in self.objects:
            fg &= ~self.obj_sil(self.objects.index(o), o["table"], dil=9)
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
        rn, rf = oc.get("seed_radius_px", 45), oc.get("max_radius_px", 130)
        near = np.zeros(fg.shape, np.uint8); cv2.circle(near, (int(u0), int(v0)), rn, 1, -1)
        far = np.zeros(fg.shape, np.uint8); cv2.circle(far, (int(u0), int(v0)), rf, 1, -1)
        keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 40 and (near[lab == k] > 0).any()]
        m = np.isin(lab, keep) & (far > 0)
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
        info = {"name": name, "seg_px": int(m.sum()), "tcp_at_grasp": TG[:3, 3].tolist(), "grasp_frame": int(tg)}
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
        return {"name": name, "arm": arm, "grasp_frame": int(tg), "table": T, "dims": dims, "proxy": p["type"], "X": [], "points": pts}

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
                cfg_k = {**ofc, **({"fixed_height_m": h} if h is not None else {})}; m0 = self._mask0(k)
                prev = self.info.get("object_fit", {}).get(o["name"], {}).get("x_full")
                if k not in okk:                       # v3.2: carried-frame masks that do not look like the object are dropped
                    okk[k], ref[k] = self._appearance_ok(k, m0)
                T, d, inf = fit_box(self, k, okk[k], cfg_k, mask0=m0, wrist=wv.get(k), x_init=prev)
                if T is not None and k not in wv:      # wrist views chosen around the estimate, refit; v3.2: twice
                    wv[k] = []
                    for _ in range(ofc.get("wrist_rounds", 2)):
                        w_ = self.wrist_views(k, T, d, ref=ref[k])
                        T2, d2, inf2 = fit_box(self, k, okk[k], cfg_k, mask0=m0, wrist=w_, x_init=inf["x_full"]) if w_ else (None,) * 3
                        if T2 is None:
                            break
                        T, d, inf, wv[k] = T2, d2, inf2, w_
                inf = {**inf, "carried_dropped_by_appearance": int((self.obj_ok[k] & ~okk[k]).sum())}
                self.info.setdefault("object_fit", {})[o["name"]] = inf
                if T is not None:
                    o["table"], o["dims"] = T, d; changed = True
                    self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": d, "centre_xy": T[:2, 3].tolist(), "source": "fit (R17)"})
            if changed:
                self._finish_objects()          # holders / proxy points follow the new boxes before the next pass
        if changed and ofc.get("support_planes", True):
            self._support_planes(boxes, ofc, wv, okk, fit_box); self._finish_objects()
        if changed:
            self._finish_objects(); self.plate = self._plate(objects=True); self._masks()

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
        res = {}
        for k in boxes:
            o = self.objects[k]; x0 = fi.get(o["name"], {}).get("x_full")
            if x0 is None:
                continue
            h = self.ctx.cfg["objects"][o["name"]]["proxy"].get("height")
            cfg_k = {**ofc, **({"fixed_height_m": h} if h is not None else {}), "wrist_min_views": 10 ** 9}; m0 = self._mask0(k); res[k] = {}
            for zs in cands:
                self.z_table = zs; xi = list(x0); xi[6] = zs
                T, d, inf = fit_box(self, k, okk[k], cfg_k, mask0=m0, wrist=wv.get(k), x_init=xi)
                if T is not None:
                    res[k][zs] = (T, d, inf, zs)
            self.z_table = z0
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
            if best is not None:
                T, d, inf, zs = best
                fi[o["name"]] = {**inf, "carried_dropped_by_appearance": fi[o["name"]].get("carried_dropped_by_appearance"), "bottom_z": float(zs),
                                 "support_plane": {"chosen": float(zs), "fixed_losses": tried, "free_bottom": fi[o["name"]].get("bottom_z")}}
                o["table"], o["dims"] = T, d
                self.info.setdefault("objects", {}).setdefault(o["name"], {}).update({"dims": d, "centre_xy": T[:2, 3].tolist(), "source": "fit (R17)"})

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
        """R17 frame-0 object mask for the box fit: the SAM2 track (tight, no cast shadow) when >= 50 % of it lies on the
        "what disappears" region (identity guard only; v3.2: the whole SAM2 mask is kept - the intersection cut 12-20 px
        off the bottom of tall blocks, where the disappear mask is short), else the "what disappears" mask; None = use the
        SAM2 track."""
        dis = self._fg0.get(self.objects[k]["name"]); sam = (self.masks[f"obj{k}"][0] > 0) if self.obj_ok[k][0] else None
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
            cur = np.linalg.inv(self.tcp(arm, t)) @ o["table"]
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
                seg.append(("placed", t_end, self.T)); X.append(Tw); break
            o["holder"] = seg; o["X"] = [np.asarray(x) for x in X]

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
                return o["X"][xi]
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
                sam, meta = segment_arms(self, self.dev, rc.get("sam2_keyframe_every", 15), skip, cut=cut, objects=so, object_prompt_kind=rc.get("object_prompt", "mask"), arm_prompt_kind=rc.get("arm_prompt", "hull"), model_name=rc.get("sam2_model") or segment.MODEL, frames=self.fw)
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
