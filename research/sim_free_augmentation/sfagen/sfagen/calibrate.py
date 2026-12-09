"""Body-camera calibration by render-and-compare (cf. CtRNet, RoboPose): maximise IoU between the z-buffered URDF
silhouette and a camera-independent foreground (|frame - temporal median of all frames| > 30) on near-static frames.
Stage 0 (optional, for a new rig): coarse random search around the configured initial guess (+-search_deg, +-search_m).
Stage 1: Powell on (rotation 3, translation 3, log focal 1). Fit on even source episodes, evaluated on odd ones."""
from __future__ import annotations
import json
import time
from pathlib import Path
import cv2, pinocchio as pin, numpy as np, torch
from scipy.optimize import minimize
from . import mesh


def load_frames(ctx, max_eps=10, per_ep=14, device="cuda:0"):
    fr = []
    for i, e in enumerate(ctx.episodes()[:max_eps]):
        S, _ = ctx.src.arrays(e); F = ctx.src.decode(ctx.src.body, e)
        med = torch.tensor(F[::3], device=device).float().median(0).values.cpu().numpy()
        sp = ctx.robot.split(S); qd = np.abs(np.gradient(np.concatenate([sp[s] for s in ctx.robot.arms], 1), axis=0)).max(1) * ctx.src.fps
        sel = ctx.cfg.get("calibration", {}).get("frame_select", "still")
        if sel == "visible":  # R13: slow frames (sharp, small state-image lag) where most of the image differs from the background
            cand = np.flatnonzero(qd < 0.5); cand = cand[(cand > 5) & (cand < len(S) - 5)]
            area = np.array([(np.abs(F[j].astype(np.int16) - med.astype(np.int16)).max(2) > 30).sum() for j in cand])
            top = cand[np.argsort(-area)[:4 * per_ep]] if len(cand) else cand  # most visible, then spread over the episode
            top = np.sort(top); js = top[np.linspace(0, len(top) - 1, min(per_ep, len(top))).astype(int)] if len(top) else []
        else:  # "still": the original rule (qd < 0.05 rad/s)
            cand = np.flatnonzero(qd < 0.05); cand = cand[(cand > 5) & (cand < len(S) - 5)]
            js = cand[np.linspace(0, len(cand) - 1, min(per_ep, len(cand))).astype(int)] if len(cand) else []
        for j in js:
            img = F[j]
            if ctx.cfg.get("reconstruction", {}).get("photometric_align"):   # R07: camera auto exposure
                from .recon import match_exposure
                img = match_exposure(img, med.astype(np.uint8))
            fg = cv2.morphologyEx((np.abs(img.astype(np.int16) - med.astype(np.int16)).max(2) > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            fr.append({"e": e, "fit": i % 2 == 0, "q": {s: sp[s][j] for s in ctx.robot.arms}, "g": {s: float(sp["g" + s][j]) for s in ctx.robot.arms if "g" + s in sp},
                       "fg": torch.tensor(fg, device=device)})
    return fr


def ious(ctx, G, cam, frames, device):
    k = torch.ones(1, 1, 41, 41, device=device); out = []; arm = torch.tensor([s != "B" for s in G.side] + [False], device=device)
    for f in frames:
        _, lab, _ = mesh.splat(G.world(G.placements(f["q"], f["g"])), G.gid, cam, foot=1, dev=device)
        r = arm[lab.clamp(min=0)] & (lab >= 0)
        roi = torch.nn.functional.conv2d(r.float()[None, None], k, padding=20)[0, 0] > 0; a = f["fg"] & roi
        out.append(float((a & r).sum() / (a | r).sum().clamp(min=1)))
    return np.array(out)


def run(ctx, device="cuda:0", search=False, log=print):
    t0 = time.time(); G = mesh.Geometry(ctx.robot, device=device, spacing=0.003)
    frames = load_frames(ctx, device=device); fit = [f for f in frames if f["fit"]]; val = [f for f in frames if not f["fit"]]
    sc = np.r_[[0.02] * 3, [0.02] * 3, 0.02]; start = np.zeros(7)
    nf = 7 if ctx.cfg.get("calibration", {}).get("fit_focal", True) else 6   # R05: trusted intrinsics keep the focal length
    base_fit, base_val = ious(ctx, G, ctx.cam0, fit, device).mean(), ious(ctx, G, ctx.cam0, val, device)
    log(f"initial camera: fit IoU {base_fit:.4f}, held-out IoU {base_val.mean():.4f}")
    if search:
        cs = ctx.cfg.get("calibration", {}); deg, m = cs.get("search_deg", 15), cs.get("search_m", 0.15); rng = np.random.default_rng(0)
        best = (base_fit, np.zeros(7))
        sub = fit[::3]
        for _ in range(cs.get("search_samples", 400)):
            p = np.r_[rng.uniform(-1, 1, 3) * np.radians(deg), rng.uniform(-1, 1, 3) * m, rng.uniform(-0.1, 0.1) * (nf == 7)]
            s_ = ious(ctx, G, ctx.cam0.perturbed(p), sub, device).mean()
            if s_ > best[0]:
                best = (s_, p)
        start = best[1] / sc; log(f"coarse search best IoU {best[0]:.4f}")
    full = lambda x: np.r_[x, np.zeros(7 - nf)] * sc  # noqa: E731
    r = minimize(lambda x: -ious(ctx, G, ctx.cam0.perturbed(full(x)), fit, device).mean(), start[:nf], method="Powell",
                 options={"maxfev": ctx.cfg.get("calibration", {}).get("maxfev", 900), "xtol": 1e-2, "ftol": 1e-5})
    p = full(r.x); v = ious(ctx, G, ctx.cam0.perturbed(p), val, device)
    rep = {"params7": p.tolist(), "fit_iou": {"initial": float(base_fit), "fitted": float(-r.fun)},
           "heldout_iou": {"initial": float(base_val.mean()), "fitted": float(v.mean())}, "heldout_frames_improved": float((v > base_val).mean()),
           "n_fit": len(fit), "n_heldout": len(val), "runtime_s": time.time() - t0,
           "adopted": bool(v.mean() > base_val.mean() + 0.005),
           "rule": "adopted if held-out IoU improves by > 0.005; confirm with `sfagen bench --compare-camera`"}
    (ctx.work / "calibration.json").write_text(json.dumps(rep, indent=1)); log(json.dumps({k: rep[k] for k in ("fit_iou", "heldout_iou", "adopted")}))
    return rep


# ---------------------------------------------------------------- R06: refinement on the reconstruction's arm masks
def contour_frames(rec, every=4, slow=None):
    """per frame: robot link placements (URDF points = G.world of them), and for the union of the final arm masks the nearest-edge lookup; pixels next to an
    object mask are excluded (occlusion edges are not robot edges). slow = f in (0, 1]: keep only the fraction f of frames
    with the lowest joint speed (a video/state lag error moves the arm by speed x lag: still frames do not care)."""
    from scipy.ndimage import distance_transform_edt
    out, k3 = [], np.ones((3, 3), np.uint8); sc = rec.W / 640; ko = np.ones((2 * round(5 * sc) + 1,) * 2, np.uint8)
    fa, fb = getattr(rec, "fw", None) or (0, rec.T)   # rig_calib window: SAM2 masks exist only there
    js = list(range(fa + 3, fb - 3, every))
    if slow:
        v = np.max([np.abs(rec.gv[s][1:] - rec.gv[s][:-1]).max(1) for s in rec.arms], 0); v = np.r_[v, v[-1]]
        sp = np.array([max(v[j - 1], v[j]) for j in js]); js = [j for j, x in zip(js, sp) if x <= np.quantile(sp, slow)]
    for j in js:
        m = np.any([rec.masks[s][j] > 0 for s in rec.arms], 0)
        if m.sum() < 400 * sc * sc:
            continue
        edge = m & ~(cv2.erode(m.astype(np.uint8), k3) > 0)
        ob = np.any([rec.masks[f"obj{k}"][j] > 0 for k in range(len(rec.objects))], 0) if rec.objects else np.zeros_like(m)
        iy, ix = distance_transform_edt(~edge, return_distances=False, return_indices=True).astype(np.uint16)   # RAM: distance = from the indices
        Ms = rec.G.placements({s: rec.gv[s][j] for s in rec.arms}, {s: float(rec.grip_v[s][j]) for s in rec.grip_v})
        out.append((Ms, iy, ix, None, cv2.dilate(ob.astype(np.uint8), ko) > 0, m))   # RAM: link poses, points rebuilt on use; m: arm mask
    return out


def edge_distance(iy, ix, ys, xs):
    """distance to the nearest mask edge at (ys, xs) from the stored nearest-edge indices (scipy's EDT computes it the same way)."""
    return np.sqrt((ys - iy[ys, xs].astype(np.int64)) ** 2 + (xs - ix[ys, xs].astype(np.int64)) ** 2).astype(np.float64)


CONTOUR_FOOT = 1    # splat footprint of the rendered robot for contour matching (1 = 3x3: widens the silhouette ~1 px)
CONTOUR_AGREE = 0.0  # > 0: keep a contour pixel only if mask and render cover a window around it alike (|share difference|
                     # < this): drops robot parts the mask misses (other arm, cut gripper) and extra mask (held objects)


def contour_pairs(G, cam, frames, tau, device, per_frame=400, agree=None, foot=None):
    """3-D point behind each outer-contour pixel of the projected robot, paired with the nearest mask edge (<= tau px)."""
    arm = torch.tensor([s != "B" for s in G.side] + [False], device=device); sc = cam.W / 640; k3 = np.ones((3, 3), np.uint8); kc = np.ones((5, 5), np.uint8)
    border = np.zeros((cam.H, cam.W), bool); b = max(2, round(4 * sc)); border[:b] = border[-b:] = True; border[:, :b] = border[:, -b:] = True
    X, U, D = [], [], []
    for Ms, iy, ix, dist, near_obj, *mk in frames:
        Wp = G.world(Ms) if Ms.ndim == 3 else Ms; _, lab, pt = mesh.splat(Wp, G.gid, cam, foot=CONTOUR_FOOT if foot is None else foot, dev=device); r = (arm[lab.clamp(min=0)] & (lab >= 0)).cpu().numpy(); pt = pt.cpu().numpy()
        rf = cv2.morphologyEx(r.astype(np.uint8), cv2.MORPH_CLOSE, kc)                          # splat holes are not contours
        n, cc, st, _ = cv2.connectedComponentsWithStats(1 - rf); rf = (rf > 0) | np.isin(cc, [k for k in range(1, n) if st[k, 4] < 400 * sc * sc])
        ys, xs = np.nonzero(rf & ~(cv2.erode(rf.astype(np.uint8), k3) > 0) & ~border & ~near_obj & (pt >= 0))
        ag = CONTOUR_AGREE if agree is None else agree
        if ag and mk:                       # window ~ the current gate (tau), at least 9 px at 640 width
            w = 2 * max(round(4 * sc), round(tau / 2)) + 1
            fm = cv2.blur(mk[0].astype(np.float32), (w, w)); fr = cv2.blur(rf.astype(np.float32), (w, w))
            ok = np.abs(fm[ys, xs] - fr[ys, xs]) < ag; ys, xs = ys[ok], xs[ok]
        d = edge_distance(iy, ix, ys, xs) if dist is None else dist[ys, xs]; D.append(np.minimum(d, 40 * sc)); ok = d <= tau; ys, xs = ys[ok], xs[ok]
        if len(ys) > per_frame:
            s_ = np.linspace(0, len(ys) - 1, per_frame).astype(int); ys, xs = ys[s_], xs[s_]
        X.append(Wp[torch.tensor(pt[ys, xs], device=device)].cpu().numpy()); U.append(np.c_[ix[ys, xs], iy[ys, xs]])
    return np.concatenate(X).astype(np.float64), np.concatenate(U).astype(np.float64), float(np.concatenate(D).mean()) if D else np.inf


def _pnp_focal(X, U, cam, tau):
    """pose + one focal length (fx = fy, principal point fixed) by robust least squares (R16: refine without trusted intrinsics)."""
    from scipy.optimize import least_squares
    rv, _ = cv2.Rodrigues(cam.R.T); tv = (-cam.R.T @ cam.t); K = cam.K

    def res(x):
        Rc, _ = cv2.Rodrigues(x[:3]); c = X @ Rc.T + x[3:6]; f = K[0, 0] * np.exp(x[6])
        return np.c_[f * c[:, 0] / c[:, 2] + K[0, 2] - U[:, 0], f * c[:, 1] / c[:, 2] + K[1, 2] - U[:, 1]].ravel()
    x = least_squares(res, np.r_[rv.ravel(), tv, 0.0], loss="huber", f_scale=max(1.0, tau / 3), x_scale=np.r_[[0.01] * 3, [0.01] * 3, 0.01]).x
    Rc, _ = cv2.Rodrigues(x[:3]); cam.R = Rc.T; cam.t = -Rc.T @ x[3:6]; s = np.exp(x[6]); cam.K = K.copy(); cam.K[0, 0] *= s; cam.K[1, 1] *= s


def sdf_refine(G, cam, frames, device, agree=0.3, tau=4.0, iters=4, half=4, fit_focal=False):
    """fine stage after contour_icp: the rendered robot's contour points (agreement-filtered, see CONTOUR_AGREE) should lie on
    the mask boundary up to one global edge offset delta (masks run ~0.7-1 px inside the true silhouette: 2026-12-03, both
    robots); minimise the sub-pixel signed distance (bilinear in the mask's signed distance field) over pose + delta.
    Frames need the arm mask (6th item, contour_frames). Returns (camera, delta px).
    fit_focal (R53a): one more unknown, the log focal scale (fx = fy, principal point fixed)."""
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares
    cam = cam.copy(); sc = cam.W / 640; yy, xx = np.indices((cam.H, cam.W))
    SD = np.stack([np.where(f[5], -edge_distance(f[1], f[2], yy, xx) - 0.5, edge_distance(f[1], f[2], yy, xx) - 0.5) for f in frames]).astype(np.float32)
    x = np.zeros(8 if fit_focal else 7)                     # rotation vector (camera frame), translation (world), delta[, log focal]
    R0, t0, K0 = cam.R.copy(), cam.t.copy(), cam.K.copy()

    def at(z):
        c = cam.copy(); c.R = R0 @ pin.exp3(z[:3]); c.t = t0 + z[3:6]
        if len(z) > 7:
            c.K = K0.copy(); c.K[0, 0] *= np.exp(z[7]); c.K[1, 1] *= np.exp(z[7])
        return c
    for it in range(iters):
        X, F = [], []
        for k, f in enumerate(frames):
            Xk, _ = _agreed_contour(G, at(x), f, device, agree, sc, half=half); X.append(Xk); F.append(np.full(len(Xk), k))
        X, F = np.concatenate(X), np.concatenate(F)
        if len(X) < 50:
            break

        def res(z):
            u, _ = at(z).project(X); return map_coordinates(SD, [F, u[:, 1], u[:, 0]], order=1, mode="nearest") - z[6]
        ok = np.abs(res(x)) < tau
        X, F = X[ok], F[ok]
        x = least_squares(res, x, loss="huber", f_scale=1.0, x_scale=np.r_[[1e-3] * 6, [0.1], [1e-3] * (len(x) - 7)]).x
    return at(x), float(x[6])


def agreement_rate(G, cam, frames, device, agree=0.3, n=60):
    """share of the rendered robot's contour pixels whose neighbourhood the mask covers alike (|share difference| < agree):
    high at the right camera, low when the camera (or the masks) are wrong -> confidence of a calibration."""
    sc = cam.W / 640; k = frames[::max(1, len(frames) // n)]
    a = sum(len(_agreed_contour(G, cam, f, device, agree, sc, per_frame=10 ** 9)[1][0]) for f in k)
    b = sum(len(_agreed_contour(G, cam, f, device, 0.0, sc, per_frame=10 ** 9)[1][0]) for f in k)
    return a / max(b, 1)


def _agreed_contour(G, cam, f, device, agree, sc, per_frame=400, half=4):
    """3-D points behind the outer contour pixels of the rendered robot (foot 0) that pass the mask agreement test."""
    Ms, iy, ix, _, near_obj, m = f
    arm = torch.tensor([s != "B" for s in G.side] + [False], device=device); k3 = np.ones((3, 3), np.uint8); kc = np.ones((5, 5), np.uint8)
    Wp = G.world(Ms) if Ms.ndim == 3 else Ms; _, lab, pt = mesh.splat(Wp, G.gid, cam, foot=0, dev=device)
    r = (arm[lab.clamp(min=0)] & (lab >= 0)).cpu().numpy(); pt = pt.cpu().numpy()
    rf = cv2.morphologyEx(r.astype(np.uint8), cv2.MORPH_CLOSE, kc); n, cc, st, _ = cv2.connectedComponentsWithStats(1 - rf)
    rf = (rf > 0) | np.isin(cc, [k for k in range(1, n) if st[k, 4] < 400 * sc * sc]); b = max(2, round(4 * sc))
    e = rf & ~(cv2.erode(rf.astype(np.uint8), k3) > 0) & ~near_obj & (pt >= 0); e[:b] = e[-b:] = False; e[:, :b] = e[:, -b:] = False
    ys, xs = np.nonzero(e)
    if agree:
        w = 2 * max(round(half * sc), 2) + 1; fm = cv2.blur(m.astype(np.float32), (w, w)); fr = cv2.blur(rf.astype(np.float32), (w, w))   # half: px at 640 width
        ok = np.abs(fm[ys, xs] - fr[ys, xs]) < agree; ys, xs = ys[ok], xs[ok]
    if len(ys) > per_frame:
        s_ = np.linspace(0, len(ys) - 1, per_frame).astype(int); ys, xs = ys[s_], xs[s_]
    return Wp[torch.tensor(pt[ys, xs], device=device)].cpu().numpy().astype(np.float64), (ys, xs)


def contour_icp(G, cam, frames, device, log=print, fit_focal=False, foot=None):
    """camera pose by contour ICP: pair, solve PnP (LM from the current pose, intrinsics fixed, or + focal), shrink tau 40 -> 3 px."""
    cam = cam.copy(); sc = cam.W / 640
    for tau in (40, 30, 20, 15, 10, 7, 5, 3):
        for _ in range(3):
            X, U, _ = contour_pairs(G, cam, frames, tau * sc, device, foot=foot)
            if len(X) < 50:
                return cam
            if fit_focal:
                _pnp_focal(X, U, cam, tau * sc); continue
            rv, _ = cv2.Rodrigues(cam.R.T); tv = (-cam.R.T @ cam.t).reshape(3, 1)
            _, rv, tv = cv2.solvePnP(X, U, cam.K, None, rv.copy(), tv.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            Rc, _ = cv2.Rodrigues(rv); cam.R = Rc.T; cam.t = (-Rc.T @ tv).ravel()
    return cam


_ROBOTS = {}   # per worker process: robot models by config (speed: a pooled worker loads each robot once, ~10 s)


def _gpu_init(gpu):
    """pool initializer: pin this worker to one GPU before CUDA starts (persistent per-GPU pools in rig_calib)."""
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def _recon_job(args, frames=False, slow=None):
    """worker (spawned): reconstruct one episode into `cache_dir` with the given camera params7 (speed: parallel refine).
    frames=True also returns the lag and the contour frames (URDF points as CPU arrays), so the parent needs no reload."""
    import os
    cfgp, work, cache_dir, e, gpu, p7, rc = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from .context import Context
    from .recon import Recon
    import yaml
    rk = json.dumps(yaml.safe_load(Path(cfgp).read_text())["robot"], sort_keys=True) + str(Path(cfgp).parent)
    ctx = Context(cfgp, work, robot=_ROBOTS.get(rk)); _ROBOTS.setdefault(rk, ctx.robot); ctx.cache_dir = Path(cache_dir); ctx.cache_dir.mkdir(exist_ok=True)
    ctx.calib = {**(ctx.calib or {}), "params7": p7, "adopted": True}; ctx.cam = ctx.cam0.perturbed(p7)
    ctx.cfg.setdefault("reconstruction", {}).update(rc)
    t0 = time.time(); rec = Recon(ctx, e, "cuda:0")
    if not frames:
        return e, time.time() - t0
    fr = contour_frames(rec, slow=slow)
    return e, time.time() - t0, float(rec.lag), fr


def _frames_job(args):
    *job, slow = args
    return _recon_job(job, frames=True, slow=slow)


def refine(ctx, device="cuda:0", log=print):
    """R06 (`sfagen calibrate CONFIG --refine`, after `calibrate`): rounds of [reconstruct `refine_episodes` (a count of the first
    source episodes, or a list of ids) with the current camera -> contour ICP on the even ones]; adopted if the mean contour distance on the odd
    (held-out) ones drops. Needs the R06 mask flags. Clears cache/ and candidates/ (they depend on the camera)."""
    if ctx.cfg.get('calibration', {}).get('fit_joint_offsets'):
        from . import joint_calibration
        return joint_calibration.run(ctx, device, log)
    import pinocchio as pin, shutil
    from .recon import Recon
    cs = ctx.cfg.get("calibration", {}); n = cs.get("refine_episodes", 4); eps = list(n) if isinstance(n, (list, tuple)) else ctx.episodes()[:n]; fit_e, val_e = eps[0::2], eps[1::2] or eps[0::2]
    keep = ctx.cache_dir; hist = []; t0 = time.time(); G = None
    # R16 intrinsics: "keep" (old: focal from `calibrate`, never refined), "trusted" (config/factory focal; refine the pose
    # only), "fit" (refine pose + focal). Image-only fits trade focal for distance (R13/R15: move_can_pot focal -11 %).
    intr = cs.get("intrinsics", "keep"); assert intr in ("keep", "trusted", "fit"), intr
    if intr == "trusted" and ctx.calib and ctx.calib["params7"][6] != 0:
        p0 = np.array(ctx.calib["params7"], float); p0[6] = 0.0
        ctx.calib = {**ctx.calib, "params7": p0.tolist(), "adopted": True}; ctx.cam = ctx.cam0.perturbed(p0)
    save = lambda: (ctx.work / "calibration.json").write_text(json.dumps({**(ctx.calib or {}), "refine": {  # noqa: E731
        "method": "contour ICP on arm masks (R06)", "episodes_fit": fit_e, "episodes_heldout": val_e, "rounds": hist, "runtime_s": time.time() - t0}}, indent=1))
    rc = ({"masks_only": True, "masks_only_lag": cs.get("masks_only_lag", "scan"), "lag_pairs": cs.get("lag_pairs", 16)} if cs.get("masks_only") else {})   # speed: calibration needs the arm masks only
    if rc:
        ctx.cfg.setdefault("reconstruction", {}).update(rc)
    workers = int(cs.get("parallel_workers", 0)); gpus = cs.get("gpus", [0]); lag_e = {}   # lag_e: per-episode lag found in round 0
    workers = min(workers, 3 * len(gpus)) if workers else 0                                    # SAM2 peaks ~6-7 GB: at most 3 per 24 GB GPU
    for rnd in range(cs.get("refine_rounds", 2)):
        ctx.cache_dir = ctx.work / f"cache_refine{rnd}"; ctx.cache_dir.mkdir(exist_ok=True); fr = {}
        if workers > 1:   # reconstruct the episodes in parallel worker processes, then load the caches here
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            p7 = list(ctx.calib["params7"]) if ctx.calib else [0.0] * 7
            with ProcessPoolExecutor(min(workers, len(eps)), mp_context=mp.get_context("spawn")) as ex:
                jobs = [(str(ctx.config_path), str(ctx.work), str(ctx.cache_dir), e, gpus[i % len(gpus)], p7,
                         {**rc, "lag_fixed": lag_e[e]} if (e in lag_e and cs.get("reuse_lag", True)) else rc) for i, e in enumerate(eps)]
                for e, dt in ex.map(_recon_job, jobs):
                    log(f"refine round {rnd}: reconstructed ep{e} in {dt:.0f} s")
        for e in eps:
            rec = Recon(ctx, e, device); G = rec.G; fr[e] = contour_frames(rec); lag_e.setdefault(e, float(rec.lag)); del rec
        f_fit = [x for e in fit_e for x in fr[e]]; f_val = [x for e in val_e for x in fr[e]]
        before = (contour_pairs(G, ctx.cam, f_fit, 0, device)[2], contour_pairs(G, ctx.cam, f_val, 0, device)[2])
        cam = contour_icp(G, ctx.cam, f_fit, device, log, fit_focal=intr == "fit")
        after = (contour_pairs(G, cam, f_fit, 0, device)[2], contour_pairs(G, cam, f_val, 0, device)[2])
        p = np.array(ctx.calib["params7"] if ctx.calib else np.zeros(7), float); p[:3] = pin.log3(ctx.cam0.R.T @ cam.R); p[3:6] = cam.t - ctx.cam0.t
        p[6] = float(np.log(cam.K[0, 0] / ctx.cam0.K[0, 0]))
        h = {"round": rnd, "contour_px_fit": [before[0], after[0]], "contour_px_heldout": [before[1], after[1]], "adopted": bool(after[1] < before[1]),
             "params7": p.tolist(), "frames_fit": len(f_fit), "frames_heldout": len(f_val)}
        hist.append(h); log(json.dumps(h))
        shutil.rmtree(ctx.cache_dir, ignore_errors=True)
        if not h["adopted"]:
            break
        ctx.calib = {**(ctx.calib or {"adopted": True}), "params7": p.tolist(), "adopted": True}; ctx.cam = ctx.cam0.perturbed(p)
        save()                                           # after every adopted round: a stopped run keeps its progress
    ctx.cache_dir = keep; save()
    for d in ("cache", "candidates"):
        shutil.rmtree(ctx.work / d, ignore_errors=True)
    ctx.cache_dir.mkdir(exist_ok=True)
    return json.loads((ctx.work / "calibration.json").read_text())
