"""R17 object box from render-and-compare over the trajectory (reconstruction.object_proxy = "fit").

Unknowns: box centre x, y, yaw, width, length, height, and its bottom height zb (free when wrist views exist, else the
table plane from `sfagen table`).
Evidence, every camera pose and object motion from the URDF and the recorded joints:
  head frame 0        the object mask at frame 0 (SAM2 track, identity-guarded by the "what disappears" mask)
  head, carried       frames of the first grip: the object is rigid in the gripper, so it moved by
                      M(t) = pose(t) @ pose(0)^-1 (plus one small in-gripper "settle" correction fitted jointly)
  wrist, before grasp the object is still on the table and the wrist camera moves with the arm: C(t) = FK(t) @ X_mount.
                      Wide baseline at close range; the only views that see the top of a tall object.
Objective = weighted mean over views of a robust 1 - IoU(projected box, object mask) (s*e/(s+e): a view whose mask
tracked the wrong thing cannot drag the box), + a small Occam size term. Occlusion is depth-aware: a pixel covered by the
robot or another object is unknown only if that occluder is in FRONT of the box there (z-buffer of the URDF and the other
proxies); where the box would be in front, the pixel counts as "box should be seen here".
Why a parametric box and not a free voxel hull: one fixed camera plus the object's motion spans only ~20 deg of viewpoint,
so a hull stays elongated along the view ray (rejected R17 attempt 1).
Related: render-and-compare pose fitting (FoundationPose / EasyHeC family), object motion from robot kinematics
(Real2Render2Real arXiv 2505.09601; in-hand scanning, Berkeley EECS-2025-98), hand-eye wrist views as in
active-perception reconstruction. No new model and no per-task constant."""
import numpy as np
import cv2
from scipy.optimize import minimize
from ._native import fitcore, fitloss
from scipy.spatial.transform import Rotation as Rot
import os, pickle


def pmap(fns, procs):
    """speed S4c: call the zero-argument callables, in up to `procs` forked processes (os.fork: works inside daemonic
    workers; the children only run numpy / OpenCV / SciPy on inherited memory, same code and inputs -> identical results).
    S4f: one fork per child, child c runs callables c, c + procs, ... (forking the large Recon process cost ~50 ms each).
    Results in input order; a child's exception is raised here."""
    if procs <= 1 or len(fns) <= 1:
        return [f() for f in fns]
    out, run = [None] * len(fns), []
    for c_ in range(min(procs, len(fns))):
        r, w = os.pipe(); pid = os.fork()
        if pid == 0:                                     # child: compute its share, send, exit without any parent cleanup
            os.close(r)
            try:
                data = pickle.dumps((True, [(i, fns[i]()) for i in range(c_, len(fns), procs)]))
            except BaseException as e:                   # noqa: BLE001 - reported in the parent
                data = pickle.dumps((False, repr(e)))
            with os.fdopen(w, "wb") as f:
                f.write(data)
            os._exit(0)
        os.close(w); run.append((pid, r))
    err = None
    for pid, r in run:
        with os.fdopen(r, "rb") as f:
            ok, val = pickle.loads(f.read())
        os.waitpid(pid, 0)
        if not ok:
            err = err or val
            continue
        for i, v in val:
            out[i] = v
    if err is not None:
        raise RuntimeError(f"object_fit child failed: {err}")
    return out

DEF = {"frames": 12, "settle_frames": 5, "downscale": 2, "occluder_dilate_px": 3, "size_start_m": 0.05,
       "min_size_m": 0.01, "max_size_m": 0.40, "yaw_starts_deg": [0, 22.5, 45, 67.5], "frame0_weight": 2.0,
       "size_penalty_per_m": 0.02, "unobserved_tol": 0.002,   # Occam: smallest box that explains the masks (decides only unobservable sizes)
       "grasp_settle": True, "settle_max_m": 0.03, "settle_max_deg": 20.0, "settle_rounds": 3, "robust_s": 0.5, "enclose_beta0": 1.0, "contact_weight_per_m": 10.0, "enclose_all": False, "yaw_sweep_deg": None,
       "occlusion_depth": True, "occlusion_margin_m": 0.01, "wrist_weight": 1.0, "wrist_min_views": 3, "zb_range_m": 0.05,
       "zb_scan_m": [-0.03, -0.02, -0.01, 0.01, 0.02, 0.03],
       # speed S4b (off by default = frozen v3.8 search): in-gripper settle only from the best refined start; bottom scan settles
       # only the zb_settle_top offsets with the lowest unsettled refined loss; warm_only: a warm start replaces the cold multistart
       "settle_best_only": False, "zb_settle_top": None, "warm_only": False, "warm_fallback_rel": None, "batch_views": True, "split_jobs": True,
       "procs": 4}   # speed S4c: forked processes for the independent fit chains (1 = serial; identical results)


def corners(p):
    x, y, yaw, w, l, h, z = p; c, s = np.cos(yaw), np.sin(yaw)
    P = np.array([[a, b, d] for a in (-w / 2, w / 2) for b in (-l / 2, l / 2) for d in (0.0, h)])
    return P @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]


def pose_dims(p, z):
    x, y, yaw, w, l, h = p; T = np.eye(4); c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T[:3, 3] = [x, y, z]
    return T, [float(w), float(l), float(h)]


def fit(rec, k, obj_ok, cfg=None, mask0=None, wrist=None, x_init=None):
    """`_fit`, plus S4w2: with warm_only, a warm fit that changes any box dimension by more than warm_fallback_rel
    (relative to x_init) or fails is redone with the full cold multistart (as without warm_only); info.warm_fallback."""
    c = {**DEF, **(cfg or {})}; T, d, inf = _fit(rec, k, obj_ok, cfg, mask0, wrist, x_init)
    tol = c["warm_fallback_rel"]
    if c["warm_only"] and x_init is not None and tol is not None:
        rel = None if T is None else np.abs(np.asarray(inf["x_full"][3:6]) / np.maximum(np.asarray(x_init[3:6], float), 1e-6) - 1)
        if rel is None or (rel > tol).any():
            T, d, inf2 = _fit(rec, k, obj_ok, {**(cfg or {}), "warm_only": False}, mask0, wrist, x_init)
            inf = {**inf2, "warm_fallback": None if rel is None else rel.round(3).tolist()}
    return T, d, inf


def _fit(rec, k, obj_ok, cfg=None, mask0=None, wrist=None, x_init=None):
    """Box of object k (pose on the table at frame 0, dims). obj_ok[j]: SAM2 object track valid at video frame j (other
    frames would use masks drawn from the proxy itself and are skipped). mask0: frame-0 object mask to use instead of the
    SAM2 track. wrist: [(Camera, mask, video frame, state time)] views of the static object before its grasp.
    x_init: [x, y, yaw, w, l, h, zb] of an earlier estimate (an extra start).
    Returns (T, dims, info) or (None, None, info)."""
    c = {**DEF, **(cfg or {})}; o = rec.objects[k]; z_tab = float(rec.z_table); ds = c["downscale"]
    iT0 = np.linalg.inv(np.asarray(o["table"])); TG = rec.tcp(o["arm"], o["grasp_frame"])
    seg = next(((a_, b_) for h_, a_, b_ in o.get("holder", []) if h_ == o["arm"]), (o["grasp_frame"], rec.T + rec.lag))
    j_end = min(rec.T, int(np.floor(seg[1] - rec.lag - c["settle_frames"])))   # first grip only: rigid until it opens / hands over
    after = [j for j in range(int(np.ceil(o["grasp_frame"] - rec.lag + c["settle_frames"])), j_end) if obj_ok[j]]
    pick = [after[i] for i in np.linspace(0, len(after) - 1, min(c["frames"], len(after))).astype(int)] if after else []
    use_dz = c["occlusion_depth"] and hasattr(rec, "occluder_depth"); dil = np.ones((2 * c["occluder_dilate_px"] + 1,) * 2, np.uint8)
    views = []                                   # dict(w, cam, M, ob, uk = occluder pixels not object, dz = occluder depth, kind)
    ok0 = bool(obj_ok[0]) or mask0 is not None
    j0 = int(c.get("static_frame", 0))          # R47: the static view of a pushed object is taken after the push
    for j, w in ([(j0, c["frame0_weight"])] if ok0 else []) + [(j, 1.0) for j in pick]:
        M = np.eye(4) if j == j0 else rec.obj_pose(k, j + rec.lag) @ iT0
        ob = (np.asarray(mask0) > 0) if (j == j0 and mask0 is not None) else rec.masks[f"obj{k}"][j] > 0
        un = np.any([rec.masks[s][j] > 0 for s in rec.arms] + [rec.masks[f"obj{i}"][j] > 0 for i in range(len(rec.objects)) if i != k], 0)
        un = cv2.dilate(un.astype(np.uint8), dil) > 0
        if ob.sum() < 30:
            continue
        dz = None
        if use_dz:                                # no occluder geometry at a masked pixel -> stays unknown (-inf)
            dz = np.asarray(rec.occluder_depth(j, k), np.float32); dz = np.where(np.isfinite(dz), dz, -np.inf)
        views.append({"w": w, "cam": rec.cam, "M": M, "ob": ob, "uk": un & ~ob, "dz": dz, "kind": "f0" if j == j0 else ("static" if o.get("static") else "carried")})   # R26 static: no in-gripper correction
    for cam, ob, j, ts in (wrist or []):           # static object, moving camera; occluders = rendered robot + other proxies
        dz = np.asarray(rec.occluder_depth(j, k, cam=cam, t_state=ts), np.float32) if hasattr(rec, "occluder_depth") else np.full((cam.H, cam.W), np.inf, np.float32)
        cov = np.isfinite(dz)
        ring = (cv2.dilate(cov.astype(np.uint8), dil) > 0) & ~cov; dz = np.where(cov, dz, -np.inf)
        ob = np.asarray(ob) > 0
        if ob.sum() >= 100 * cam.W * cam.H / (640 * 480):
            views.append({"w": c["wrist_weight"], "cam": cam, "M": np.eye(4), "ob": ob, "uk": (cov | ring) & ~ob, "dz": dz if use_dz else None, "kind": "wrist"})
    nw = sum(v["kind"] == "wrist" for v in views); zfree = nw >= c["wrist_min_views"]
    info = {"views": len(views), "wrist_views": nw, "frame0": ok0, "frame0_mask": "given" if mask0 is not None else "sam2",
            "first_grip_frames": [int(pick[0]), int(pick[-1])] if pick else None, "bottom_free": bool(zfree)}
    if not views or (len(views) < 2 and not ok0):
        return None, None, {**info, "status": "too few views"}
    fh = c.get("fixed_height_m"); has0 = any(v["kind"] == "f0" for v in views)
    idx = [0, 1, 2, 3, 4] + ([5] if fh is None else []) + ([6] if zfree else [])       # free entries of [x, y, yaw, w, l, h, zb]
    rays = {}

    def cam_rays(cam, d):                         # camera-frame ray per (downscaled) pixel, z component 1 (t = depth)
        key = (cam.K.tobytes(), cam.W, cam.H, d)
        if key not in rays:
            v_, u_ = np.mgrid[0:cam.H:d, 0:cam.W:d]; rays[key] = np.stack([u_, v_, np.ones_like(u_)], -1).astype(float) @ np.linalg.inv(cam.K).T
        return rays[key]
    lv = {d: [{**v, "ob": v["ob"][::d, ::d], "uk": v["uk"][::d, ::d], "dz": None if v["dz"] is None else v["dz"][::d, ::d], "rc": cam_rays(v["cam"], d),
               "ob_n": int(v["ob"][::d, ::d].sum())} for v in views] for d in {ds, 1}}
    core = fitcore() if c.get("native", True) else None   # speed S4a: per-view counting in C (same arithmetic), numpy fallback
    cnt = np.zeros(4, np.int64); prm = np.zeros(18); keep = []; I4 = np.eye(4)
    if core is not None:            # contiguous copies held in `keep`, their addresses taken once
        for d in lv:
            for v in lv[d]:
                arrs = [np.ascontiguousarray(v["ob"], np.uint8), np.ascontiguousarray(v["uk"], np.uint8),
                        None if v["dz"] is None else np.ascontiguousarray(v["dz"], np.float32), np.ascontiguousarray(v["rc"], np.float64),
                        np.ascontiguousarray(v["cam"].R, np.float64)]
                keep.append(arrs); v["c"] = [None if a_ is None else a_.ctypes.data for a_ in arrs]
        p_cnt, p_prm = cnt.ctypes.data, prm.ctypes.data
    bat = {}                        # S4m: per-view constants stacked once; the projection is batched (same values, tested)
    if c["batch_views"]:
        for d in lv:
            V_ = lv[d]
            bat[d] = {"M": np.stack([np.asarray(v["M"], float) for v in V_]), "Kt": np.stack([np.asarray(v["cam"].t, float) for v in V_]),
                      "KR": np.stack([np.asarray(v["cam"].R, float) for v in V_]), "car": np.array([v["kind"] == "carried" for v in V_]),
                      "f0": np.array([v["kind"] == "f0" for v in V_]),
                      **{n_: np.array([float(v["cam"].K[i_, j_]) for v in V_])[:, None] for n_, i_, j_ in (("fx", 0, 0), ("cx", 0, 2), ("fy", 1, 1), ("cy", 1, 2))}}

    nat = {}                        # S4n: the whole per-view loop (hull, fill, counts, robust sum) in one C call (exact, tested)
    lossv = fitloss() if (core is not None and bat and c.get("native_loss", True) and max(len(V_) for V_ in lv.values()) <= 64) else None
    if lossv is not None:
        lossv, wrays, proj = lossv; wcache = {}

        def wr_of(v):                 # world ray per pixel (rc @ R.T), once per camera and resolution
            key = (v["c"][3], v["c"][4] and v["cam"].R.tobytes())
            if key not in wcache:
                rc_ = keep_rc[v["c"][3]]; w_ = np.empty(rc_.shape, np.float64); wrays(v["c"][3], v["c"][4], rc_.size // 3, w_.ctypes.data)
                wcache[key] = w_; keep.append([w_])
            return wcache[key].ctypes.data
        keep_rc = {a_[3].ctypes.data: a_[3] for a_ in keep}
        for d in lv:
            V_ = lv[d]; q = lambda xs, t: np.ascontiguousarray(np.array(xs, t))
            nat[d] = {"n": len(V_), "Kt": q(bat[d]["Kt"], np.float64), "ob": q([v["c"][0] for v in V_], np.int64), "uk": q([v["c"][1] for v in V_], np.int64),
                      "dz": q([v["c"][2] or 0 for v in V_], np.int64), "rc": q([wr_of(v) for v in V_], np.int64), "R": q([v["c"][4] for v in V_], np.int64),
                      "W": q([v["ob"].shape[1] for v in V_], np.int32), "H": q([v["ob"].shape[0] for v in V_], np.int32),
                      "obn": q([v["ob_n"] for v in V_], np.int64), "w": q([v["w"] for v in V_], np.float64), "f0": q([v["kind"] == "f0" for v in V_], np.int32),
                      "tv": q([1 if v["kind"] == "f0" else 2 * bool(c["enclose_all"] and v["kind"] != "wrist") for v in V_], np.int32),
                      "scr": np.zeros(max(v["ob"].size for v in V_), np.uint8), "ga": np.zeros(3 * max(v["ob"].size for v in V_)),
                      "gz": np.zeros(max(v["ob"].size for v in V_), np.float32)}
            nat[d]["args"] = [nat[d][k_].ctypes.data for k_ in ("Kt", "ob", "uk", "dz", "rc", "R", "W", "H", "obn", "w", "tv")]   # tv: views with the Tversky enclosure (R40 frame 0; R42 all)
            bb = bat[d]; nat[d].update({"M": q(bb["M"], np.float64), "car": q(bb["car"], np.int32), "KR": q(bb["KR"], np.float64),
                                        **{n_: q(bb[n_][:, 0], np.float64) for n_ in ("fx", "cx", "fy", "cy")},
                                        "BA": np.zeros((len(V_), 4, 4)), "UV": np.zeros((len(V_), 8, 2), np.float32)})
            nd = nat[d]; nd["pa"] = [nd[k_].ctypes.data for k_ in ("M",)]; nd["pb"] = [nd[k_].ctypes.data for k_ in ("car",)]
            nd["pc"] = [nd[k_].ctypes.data for k_ in ("Kt", "KR", "fx", "cx", "fy", "cy")]; nd["pd"] = [nd[k_].ctypes.data for k_ in ("f0", "BA", "UV")]
        lohi = np.zeros(6); tw = np.zeros(2); p_lohi, p_tw = lohi.ctypes.data, tw.ctypes.data

    mtop = c.get("min_top_z")                     # R26c: the box top reaches the pressing fingertips (static touched object)

    def full(p):
        f = np.array([0, 0, 0, 0, 0, fh if fh is not None else 0.0, z_tab], float); f[idx] = p
        if mtop is not None:
            f[5] = max(f[5], mtop - f[6])
        return f

    cpts = np.asarray(c["contact_pts"], float).reshape(-1, 3) if c.get("contact_pts") else None   # R41

    def loss(p, d=ds, delta=None, only0=False):
        x, y, yaw, w_, l_, h_, zb = full(p)
        if min(w_, l_, h_) < c["min_size_m"] or max(w_, l_, h_) > c["max_size_m"] or abs(zb - z_tab) > c["zb_range_m"]:
            return 2.0
        T0, _ = pose_dims([x, y, yaw, w_, l_, h_], zb); D = np.eye(4); tot = 0.0; wt = 0.0; cpen = 0.0
        if cpts is not None:                         # R41: footprint distance of each contact centroid outside the box
            q = (cpts - T0[:3, 3]) @ T0[:3, :3]
            cpen = c["contact_weight_per_m"] * float(np.hypot(np.maximum(np.abs(q[:, 0]) - w_ / 2, 0), np.maximum(np.abs(q[:, 1]) - l_ / 2, 0)).sum())
        if lossv is not None:                            # S4n: projection + per-view loop in C (same values, tested)
            nd = nat[d]; lohi[0] = -w_ / 2; lohi[1] = -l_ / 2; lohi[2] = 0.0; lohi[3] = w_ / 2; lohi[4] = l_ / 2; lohi[5] = h_
            if delta is not None:
                D[:3, :3] = Rot.from_rotvec(delta[3:]).as_matrix(); D[:3, 3] = delta[:3]
            if proj(nd["n"], *nd["pa"], T0.ctypes.data, D.ctypes.data if delta is not None else None, *nd["pb"], p_lohi, *nd["pc"],
                    float(d), int(only0), *nd["pd"]):
                return 2.0
            lossv(nd["n"], nd["pd"][2], nd["pd"][1], *nd["args"], int(only0), p_lohi, float(c["occlusion_margin_m"]), float(c["robust_s"]), float(c["enclose_beta0"]),
                  nd["scr"].ctypes.data, nd["ga"].ctypes.data, nd["gz"].ctypes.data, nd["gz"].size, p_tw)
            return float(tw[0]) / max(float(tw[1]), 1e-9) + c["size_penalty_per_m"] * float(w_ + l_ + h_) + cpen
        lo, hi = np.array([-w_ / 2, -l_ / 2, 0.0]), np.array([w_ / 2, l_ / 2, h_])
        Lc = np.array([[a_, b_, d_] for a_ in (lo[0], hi[0]) for b_ in (lo[1], hi[1]) for d_ in (0.0, h_)])   # corners, box frame
        if delta is not None:                            # grasp settling: object moved in the gripper by D (object frame)
            D[:3, :3] = Rot.from_rotvec(delta[3:]).as_matrix(); D[:3, 3] = delta[:3]
        if bat:                                          # S4m: all views at once (the per-view expressions, batched)
            bb = bat[d]; MT = bb["M"] @ T0
            BA = MT @ (np.where(bb["car"][:, None, None], D, I4) if delta is not None else I4)
            CC = np.matmul(np.matmul(Lc[None], np.swapaxes(BA[:, :3, :3], 1, 2)) + BA[:, None, :3, 3] - bb["Kt"][:, None], bb["KR"]); ZC = CC[..., 2]
            if (ZC[bb["f0"]] if only0 else ZC).min() <= 0.02:
                return 2.0
            UVf = (np.stack([bb["fx"] * CC[..., 0] / ZC + bb["cx"], bb["fy"] * CC[..., 1] / ZC + bb["cy"]], -1) / d).astype(np.float32)
        for i_v, v in enumerate(lv[d]):
            if only0 and v["kind"] != "f0":
                continue
            K = v["cam"]
            if bat:
                B = BA[i_v]
            else:
                B = v["M"] @ T0 @ (D if (delta is not None and v["kind"] == "carried") else I4)
                cc_ = (np.atleast_2d(Lc @ B[:3, :3].T + B[:3, 3]) - K.t) @ K.R; zc = cc_[:, 2]   # = Camera.project, same arithmetic
                uv = np.stack([K.K[0, 0] * cc_[:, 0] / zc + K.K[0, 2], K.K[1, 1] * cc_[:, 1] / zc + K.K[1, 2]], 1)
                if (zc <= 0.02).any():
                    return 2.0
            ob, uk, dz = v["ob"], v["uk"], v["dz"]
            # speed (2026-12-02): rasterise and count only inside the box's bounding window (same pixels, same counts as the
            # full-image version; |m | ob| = |m| + |ob| - |m & ob| with |ob| precomputed)
            Hh, Ww = ob.shape
            if bat:                                      # S4m: same hull; bounding box of the integer hull = (min, max + 1)
                hp = cv2.convexHull(UVf[i_v]).astype(np.int32); bx, by, bw, bh = cv2.boundingRect(hp)
                x0, x1, y0, y1 = max(bx, 0), min(bx + bw, Ww), max(by, 0), min(by + bh, Hh)
            else:
                hp = cv2.convexHull((uv / d).astype(np.float32)).astype(np.int32)
                x0, x1 = max(int(hp[..., 0].min()), 0), min(int(hp[..., 0].max()) + 1, Ww)
                y0, y1 = max(int(hp[..., 1].min()), 0), min(int(hp[..., 1].max()) + 1, Hh)
            inter = n_m = n_amb = n_vis = 0
            if x0 < x1 and y0 < y1 and core is not None:
                m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(m, (hp - np.array([x0, y0], np.int32)).astype(np.int32), 1)
                obu, uku, dzc, rcc, Rc = v["c"]; prm[0:9] = B[:3, :3].ravel(); prm[9:12] = (K.t - B[:3, 3]) @ B[:3, :3]; prm[12:15] = lo; prm[15:18] = hi
                core(m.ctypes.data, x0, x1, y0, y1, Ww, obu, uku, dzc, rcc, Rc, p_prm, float(c["occlusion_margin_m"]), p_cnt)
                inter, n_m, n_amb, n_vis = cnt.tolist()
                if dz is None:
                    n_vis = 0
            elif x0 < x1 and y0 < y1:
                m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(m, (hp - np.array([x0, y0], np.int32)).astype(np.int32), 1); m = m > 0
                amb = m & uk[y0:y1, x0:x1]                   # box over an occluder pixel: unknown only if the occluder is in front
                if dz is not None and amb.any():
                    vy, vx = np.nonzero(amb); vy = vy + y0; vx = vx + x0
                    r = (v["rc"][vy, vx] @ K.R.T) @ B[:3, :3]; o_ = (K.t - B[:3, 3]) @ B[:3, :3]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        t1, t2 = (lo - o_) / r, (hi - o_) / r
                    tn = np.nanmax(np.minimum(t1, t2), 1)       # front depth of the box along each pixel ray
                    n_vis = int((dz[vy, vx] >= tn + c["occlusion_margin_m"]).sum())
                inter = int((m & ob[y0:y1, x0:x1]).sum()); n_m = int(m.sum()); n_amb = int(amb.sum())
            uni = n_m + v["ob_n"] - inter - n_amb + n_vis
            if c["enclose_beta0"] != 1.0 and (v["kind"] == "f0" or (c["enclose_all"] and v["kind"] != "wrist")):   # R40 (as the C path); R43b: all body-camera views
                uni = (uni - v["ob_n"] + inter) + c["enclose_beta0"] * (v["ob_n"] - inter)
            e_ = 1 - inter / max(1, uni); tot += v["w"] * c["robust_s"] * e_ / (c["robust_s"] + e_); wt += v["w"]
        return tot / max(wt, 1e-9) + c["size_penalty_per_m"] * float(w_ + l_ + h_) + cpen

    s0 = c["size_start_m"]; h0 = float(np.clip(2 * (TG[2, 3] - z_tab), 0.02, 0.3))
    a = TG[:3, 0]; yaw_g = float(np.arctan2(a[1], a[0])); steps = np.array([0.02, 0.02, 0.3, 0.02, 0.02, 0.03, 0.01])

    def nm(f, x0, st, **kw):
        r = minimize(f, x0, method="Nelder-Mead", options={"initial_simplex": [x0] + [x0 + d_ for d_ in np.diag(st)], "xatol": 5e-4, "fatol": 1e-4, "maxiter": 1500, **kw})
        return minimize(f, r.x, method="Nelder-Mead", options={"xatol": 2e-4, "fatol": 2e-5, "maxiter": 1500})   # restart: NM stalls

    NP = int(c["procs"])

    def multistart_jobs(f):
        return [lambda dy=dy: nm(f, np.array([TG[0, 3], TG[1, 3], yaw_g + np.radians(dy), s0, s0, h0, z_tab])[idx], steps[idx])
                for dy in c["yaw_starts_deg"]]

    def best_of(rs):                     # same choice as the serial loop: the first start with the strictly lowest value
        best = None
        for r in rs:
            best = r if best is None or r.fun < best.fun else best
        return best.x

    def settle(xx):                     # alternate: in-gripper correction (shift + rotation) <-> box shape + frame-0 pose
        lim = np.r_[[c["settle_max_m"]] * 3, [np.radians(c["settle_max_deg"])] * 3]; q = np.zeros(6)
        for it in range(c["settle_rounds"]):
            dd = 1 if it == c["settle_rounds"] - 1 else ds
            q = minimize(lambda v: 2.0 if (np.abs(v) > lim).any() else loss(xx, dd, v), q, method="Nelder-Mead",
                         options={"initial_simplex": [q] + [q + e for e in np.diag([0.006, 0.006, 0.006, 0.1, 0.1, 0.1])], "xatol": 1e-4, "fatol": 1e-5, "maxiter": 1500}).x
            xx = minimize(lambda v: loss(v, dd, q), xx, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 1500}).x
        return xx, q, loss(xx, 1, q)

    warm = c["warm_only"] and x_init is not None
    jobs = [] if warm else multistart_jobs(loss) + (multistart_jobs(lambda q: loss(q, ds, None, True)) if has0 else [])   # all views | frame 0 only
    n0 = len(jobs)                                # jobs from n0 on start at x_init (+ R43 yaw-swept copies)
    if x_init is not None:
        xi = np.array(x_init, float); xi[6] = xi[6] if zfree else z_tab; jobs.append(lambda: nm(loss, xi[idx], steps[idx] / 2))
        for dy in (np.arange(c["yaw_sweep_deg"], 90 - 1e-9, c["yaw_sweep_deg"]) if c["yaw_sweep_deg"] else []):   # R43: extra yaw starts
            xr = xi.copy(); xr[2] += np.radians(dy); xr[3] = xr[4] = max(xi[3], xi[4])             # square start holding the box
            jobs.append(lambda xr=xr: nm(loss, xr[idx], steps[idx] / 2))
    rs = pmap(jobs, NP); ny = len(c["yaw_starts_deg"]); starts = []
    if not warm:
        starts.append(best_of(rs[:ny]))
        if has0:
            starts.append(best_of(rs[ny:2 * ny]))
    if x_init is not None:
        starts += [r_.x for r_ in rs[n0:]]
    has_c = any(v["kind"] == "carried" for v in views)    # every candidate scored at full resolution; lowest wins

    def per_start(x0):
        xp = minimize(lambda q: loss(q, 1), x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800}).x
        return [(xp, None, loss(xp, 1))] + ([settle(x0)] if c["grasp_settle"] and has_c and not c["settle_best_only"] else [])
    if c["split_jobs"]:       # S4q: refine and settle of a start are independent: separate jobs, same candidate order
        def refine1(x0):
            xp = minimize(lambda q: loss(q, 1), x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800}).x
            return xp, None, loss(xp, 1)
        sj = []
        for x0 in starts:
            sj.append(lambda x0=x0: refine1(x0))
            if c["grasp_settle"] and has_c and not c["settle_best_only"]:
                sj.append(lambda x0=x0: settle(x0))
        cands = pmap(sj, NP)
    else:
        cands = [r_ for rr in pmap([lambda x0=x0: per_start(x0) for x0 in starts], NP) for r_ in rr]
    if c["grasp_settle"] and has_c and c["settle_best_only"]:
        cands.append(settle(min(cands, key=lambda r: r[2])[0]))
    xx, dl, fun = min(cands, key=lambda r: r[2])
    if zfree:          # every start sat at the (possibly wrong) table plane: search the bottom along the top-fixed direction
        x0f = full(xx); offs = [d_ for d_ in c["zb_scan_m"] if x0f[5] - d_ >= c["min_size_m"]]; top = c["zb_settle_top"]
        if top is not None and c["grasp_settle"] and has_c:   # S4b: cheap unsettled refit per offset, settle only the best `top`
            def pre1(dz_):
                xt = x0f.copy(); xt[6] += dz_; xt[5] -= dz_
                q = minimize(lambda v: loss(v, 1, dl), xt[idx], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800}).x
                return loss(q, 1, dl), dz_
            pre = pmap([lambda d_=d_: pre1(d_) for d_ in offs], NP if c["split_jobs"] else 1)   # S4q: independent offsets in parallel
            offs = [d_ for _, d_ in sorted(pre)[:int(top)]]
        def per_offset(dz_):
            xt = x0f.copy(); xt[6] += dz_; xt[5] -= dz_                 # bottom moves, top stays (top-down views cannot tell)
            if xt[5] < c["min_size_m"]:
                return None
            if c["grasp_settle"] and has_c:              # the in-gripper correction is coupled to the bottom: refit it too
                return settle(xt[idx])
            q = minimize(lambda v: loss(v, 1), xt[idx], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800}).x
            return q, None, loss(q, 1)
        for r_ in pmap([lambda d_=d_: per_offset(d_) for d_ in offs], NP):    # compared in offset order, as before
            if r_ is not None and r_[2] < fun:
                xx, dl, fun = r_
    x = full(xx)
    top_seen = 0                                  # views where the whole top face is in the image
    for v in views:
        T0, _ = pose_dims(x[:6], x[6]); B = v["M"] @ T0; Lc = corners([0, 0, 0, *x[3:6], 0])[1::2]
        uv, _ = v["cam"].project(Lc @ B[:3, :3].T + B[:3, 3]); K = v["cam"]
        top_seen += bool(((uv[:, 0] >= 2) & (uv[:, 0] < K.W - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < K.H - 2)).all())
    if top_seen == 0 and fh is None:              # height unobservable: smallest height that explains the masks as well
        base = loss(xx, 1, dl)
        for h in np.arange(max(c["min_size_m"], (mtop - x[6]) if mtop is not None else 0.0), x[5], 0.005):
            xt = x.copy(); xt[5] = h
            if loss(xt[idx], 1, dl) <= base + c["unobserved_tol"]:
                x = xt; break
    T, dims = pose_dims(x[:6], x[6])
    return T, dims, {**info, "status": "ok", "loss": float(fun), "dims": dims, "centre_xy": [float(x[0]), float(x[1])], "bottom_z": float(x[6]),
                     "height_observed": top_seen > 0 or fh is not None, "views_top_in_image": top_seen, "height_from_config": fh is not None,
                     "grasp_settle": None if dl is None else {"shift_cm": (100 * dl[:3]).round(2).tolist(), "rot_deg": np.degrees(dl[3:]).round(2).tolist()},
                     "x_full": [float(v_) for v_ in x]}
