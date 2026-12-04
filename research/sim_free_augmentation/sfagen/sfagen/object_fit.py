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
from ._native import fitcore
from scipy.spatial.transform import Rotation as Rot

DEF = {"frames": 12, "settle_frames": 5, "downscale": 2, "occluder_dilate_px": 3, "size_start_m": 0.05,
       "min_size_m": 0.01, "max_size_m": 0.40, "yaw_starts_deg": [0, 22.5, 45, 67.5], "frame0_weight": 2.0,
       "size_penalty_per_m": 0.02, "unobserved_tol": 0.002,   # Occam: smallest box that explains the masks (decides only unobservable sizes)
       "grasp_settle": True, "settle_max_m": 0.03, "settle_max_deg": 20.0, "settle_rounds": 3, "robust_s": 0.5,
       "occlusion_depth": True, "occlusion_margin_m": 0.01, "wrist_weight": 1.0, "wrist_min_views": 3, "zb_range_m": 0.05,
       "zb_scan_m": [-0.03, -0.02, -0.01, 0.01, 0.02, 0.03],
       # speed S4b (off by default = frozen v3.8 search): in-gripper settle only from the best refined start; bottom scan settles
       # only the zb_settle_top offsets with the lowest unsettled refined loss; warm_only: a warm start replaces the cold multistart
       "settle_best_only": False, "zb_settle_top": None, "warm_only": False}


def corners(p):
    x, y, yaw, w, l, h, z = p; c, s = np.cos(yaw), np.sin(yaw)
    P = np.array([[a, b, d] for a in (-w / 2, w / 2) for b in (-l / 2, l / 2) for d in (0.0, h)])
    return P @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]


def pose_dims(p, z):
    x, y, yaw, w, l, h = p; T = np.eye(4); c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T[:3, 3] = [x, y, z]
    return T, [float(w), float(l), float(h)]


def fit(rec, k, obj_ok, cfg=None, mask0=None, wrist=None, x_init=None):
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
    for j, w in ([(0, c["frame0_weight"])] if ok0 else []) + [(j, 1.0) for j in pick]:
        M = np.eye(4) if j == 0 else rec.obj_pose(k, j + rec.lag) @ iT0
        ob = (np.asarray(mask0) > 0) if (j == 0 and mask0 is not None) else rec.masks[f"obj{k}"][j] > 0
        un = np.any([rec.masks[s][j] > 0 for s in rec.arms] + [rec.masks[f"obj{i}"][j] > 0 for i in range(len(rec.objects)) if i != k], 0)
        un = cv2.dilate(un.astype(np.uint8), dil) > 0
        if ob.sum() < 30:
            continue
        dz = None
        if use_dz:                                # no occluder geometry at a masked pixel -> stays unknown (-inf)
            dz = np.asarray(rec.occluder_depth(j, k), np.float32); dz = np.where(np.isfinite(dz), dz, -np.inf)
        views.append({"w": w, "cam": rec.cam, "M": M, "ob": ob, "uk": un & ~ob, "dz": dz, "kind": "f0" if j == 0 else "carried"})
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

    def full(p):
        f = np.array([0, 0, 0, 0, 0, fh if fh is not None else 0.0, z_tab], float); f[idx] = p; return f

    def loss(p, d=ds, delta=None, only0=False):
        x, y, yaw, w_, l_, h_, zb = full(p)
        if min(w_, l_, h_) < c["min_size_m"] or max(w_, l_, h_) > c["max_size_m"] or abs(zb - z_tab) > c["zb_range_m"]:
            return 2.0
        T0, _ = pose_dims([x, y, yaw, w_, l_, h_], zb); D = np.eye(4); tot = 0.0; wt = 0.0
        lo, hi = np.array([-w_ / 2, -l_ / 2, 0.0]), np.array([w_ / 2, l_ / 2, h_])
        Lc = np.array([[a_, b_, d_] for a_ in (lo[0], hi[0]) for b_ in (lo[1], hi[1]) for d_ in (0.0, h_)])   # corners, box frame
        if delta is not None:                            # grasp settling: object moved in the gripper by D (object frame)
            D[:3, :3] = Rot.from_rotvec(delta[3:]).as_matrix(); D[:3, 3] = delta[:3]
        for v in lv[d]:
            if only0 and v["kind"] != "f0":
                continue
            K = v["cam"]; B = v["M"] @ T0 @ (D if (delta is not None and v["kind"] == "carried") else I4)
            cc_ = (np.atleast_2d(Lc @ B[:3, :3].T + B[:3, 3]) - K.t) @ K.R; zc = cc_[:, 2]   # = Camera.project, same arithmetic
            uv = np.stack([K.K[0, 0] * cc_[:, 0] / zc + K.K[0, 2], K.K[1, 1] * cc_[:, 1] / zc + K.K[1, 2]], 1)
            if (zc <= 0.02).any():
                return 2.0
            ob, uk, dz = v["ob"], v["uk"], v["dz"]
            # speed (2026-12-02): rasterise and count only inside the box's bounding window (same pixels, same counts as the
            # full-image version; |m | ob| = |m| + |ob| - |m & ob| with |ob| precomputed)
            hp = cv2.convexHull((uv / d).astype(np.float32)).astype(np.int32); Hh, Ww = ob.shape
            x0, x1 = max(int(hp[..., 0].min()), 0), min(int(hp[..., 0].max()) + 1, Ww)
            y0, y1 = max(int(hp[..., 1].min()), 0), min(int(hp[..., 1].max()) + 1, Hh)
            inter = n_m = n_amb = n_vis = 0
            if x0 < x1 and y0 < y1 and core is not None:
                m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(m, (hp - np.array([x0, y0], np.int32)).astype(np.int32), 1)
                obu, uku, dzc, rcc, Rc = v["c"]; prm[0:9] = B[:3, :3].ravel(); prm[9:12] = (K.t - B[:3, 3]) @ B[:3, :3]; prm[12:15] = lo; prm[15:18] = hi
                core(m.ctypes.data, x0, x1, y0, y1, Ww, obu, uku, dzc, rcc, Rc, p_prm, float(c["occlusion_margin_m"]), p_cnt)
                inter, n_m, n_amb, n_vis = (int(x) for x in cnt) if dz is not None else (int(cnt[0]), int(cnt[1]), int(cnt[2]), 0)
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
            e_ = 1 - inter / max(1, uni); tot += v["w"] * c["robust_s"] * e_ / (c["robust_s"] + e_); wt += v["w"]
        return tot / max(wt, 1e-9) + c["size_penalty_per_m"] * float(w_ + l_ + h_)

    s0 = c["size_start_m"]; h0 = float(np.clip(2 * (TG[2, 3] - z_tab), 0.02, 0.3))
    a = TG[:3, 0]; yaw_g = float(np.arctan2(a[1], a[0])); steps = np.array([0.02, 0.02, 0.3, 0.02, 0.02, 0.03, 0.01])

    def nm(f, x0, st, **kw):
        r = minimize(f, x0, method="Nelder-Mead", options={"initial_simplex": [x0] + [x0 + d_ for d_ in np.diag(st)], "xatol": 5e-4, "fatol": 1e-4, "maxiter": 1500, **kw})
        return minimize(f, r.x, method="Nelder-Mead", options={"xatol": 2e-4, "fatol": 2e-5, "maxiter": 1500})   # restart: NM stalls

    def multistart(f):
        best = None
        for dy in c["yaw_starts_deg"]:
            x0 = np.array([TG[0, 3], TG[1, 3], yaw_g + np.radians(dy), s0, s0, h0, z_tab])[idx]
            r = nm(f, x0, steps[idx]); best = r if best is None or r.fun < best.fun else best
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
    starts = [] if warm else [multistart(loss)] + ([multistart(lambda q: loss(q, ds, None, True))] if has0 else [])   # all views | frame 0 only
    if x_init is not None:
        xi = np.array(x_init, float); xi[6] = xi[6] if zfree else z_tab; starts.append(nm(loss, xi[idx], steps[idx] / 2).x)
    has_c = any(v["kind"] == "carried" for v in views); cands = []    # every candidate scored at full resolution; lowest wins
    for x0 in starts:
        xp = minimize(lambda q: loss(q, 1), x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800}).x
        cands.append((xp, None, loss(xp, 1)))
        if c["grasp_settle"] and has_c and not c["settle_best_only"]:
            cands.append(settle(x0))
    if c["grasp_settle"] and has_c and c["settle_best_only"]:
        cands.append(settle(min(cands, key=lambda r: r[2])[0]))
    xx, dl, fun = min(cands, key=lambda r: r[2])
    if zfree:          # every start sat at the (possibly wrong) table plane: search the bottom along the top-fixed direction
        x0f = full(xx); offs = [d_ for d_ in c["zb_scan_m"] if x0f[5] - d_ >= c["min_size_m"]]; top = c["zb_settle_top"]
        if top is not None and c["grasp_settle"] and has_c:   # S4b: cheap unsettled refit per offset, settle only the best `top`
            pre = []
            for dz_ in offs:
                xt = x0f.copy(); xt[6] += dz_; xt[5] -= dz_
                q = minimize(lambda v: loss(v, 1, dl), xt[idx], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800}).x
                pre.append((loss(q, 1, dl), dz_))
            offs = [d_ for _, d_ in sorted(pre)[:int(top)]]
        for dz_ in offs:
            xt = x0f.copy(); xt[6] += dz_; xt[5] -= dz_                 # bottom moves, top stays (top-down views cannot tell)
            if xt[5] < c["min_size_m"]:
                continue
            if c["grasp_settle"] and has_c:              # the in-gripper correction is coupled to the bottom: refit it too
                q, dq, fq = settle(xt[idx])
            else:
                q = minimize(lambda v: loss(v, 1), xt[idx], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800}).x
                dq, fq = None, loss(q, 1)
            if fq < fun:
                xx, dl, fun = q, dq, fq
    x = full(xx)
    top_seen = 0                                  # views where the whole top face is in the image
    for v in views:
        T0, _ = pose_dims(x[:6], x[6]); B = v["M"] @ T0; Lc = corners([0, 0, 0, *x[3:6], 0])[1::2]
        uv, _ = v["cam"].project(Lc @ B[:3, :3].T + B[:3, 3]); K = v["cam"]
        top_seen += bool(((uv[:, 0] >= 2) & (uv[:, 0] < K.W - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < K.H - 2)).all())
    if top_seen == 0 and fh is None:              # height unobservable: smallest height that explains the masks as well
        base = loss(xx, 1, dl)
        for h in np.arange(c["min_size_m"], x[5], 0.005):
            xt = x.copy(); xt[5] = h
            if loss(xt[idx], 1, dl) <= base + c["unobserved_tol"]:
                x = xt; break
    T, dims = pose_dims(x[:6], x[6])
    return T, dims, {**info, "status": "ok", "loss": float(fun), "dims": dims, "centre_xy": [float(x[0]), float(x[1])], "bottom_z": float(x[6]),
                     "height_observed": top_seen > 0 or fh is not None, "views_top_in_image": top_seen, "height_from_config": fh is not None,
                     "grasp_settle": None if dl is None else {"shift_cm": (100 * dl[:3]).round(2).tolist(), "rot_deg": np.degrees(dl[3:]).round(2).tolist()},
                     "x_full": [float(v_) for v_ in x]}
