"""R54: wrist-camera focal (+ mount correction) from the demos only: URDF + joint states + wrist RGB, no camera input.
The wrist camera's motion is known from FK: C(t) = FK_parent(q(t)) . X . exp(delta). On frames before the arm's first gripper
close (static scene) KLT tracks are followed; tracks that stay put in the image while the camera moves (own gripper /
fingers) are dropped. Unknowns: log focal (fx = fy, principal point at the centre), mount correction delta (6), 3-D points;
robust bundle adjustment (Huber), log-focal starts on a grid over [0.5 W, 2 W] and three camera-link axis conventions;
the lowest held-out reprojection error wins (fit on even demos, evaluate on odd: there the points are re-triangulated
with the camera fixed). Truth (--truth-fx) is read only to report. calibgen_focal/PROTOCOL.md R54.
Usage: python -m sfagen.wrist_calib OUT.json CFG [CFG ...] [--demos 6] [--truth-fx 717.284]"""
from __future__ import annotations
import json, sys, time
import numpy as np, cv2, pinocchio as pin
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

CONVENTIONS = {"ros": None, "identity": np.eye(3), "flip_x": np.diag([1.0, -1.0, -1.0])}   # None = the model's own R


def tracks(frames, min_len=8, max_pts=300):
    """KLT tracks: list of (frame indices, uv (n, 2)). Re-detects every 10 frames in empty areas."""
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]; live, done = [], []
    for t in range(len(g)):
        if t > 0 and live:
            p0 = np.float32([tr[1][-1] for tr in live]).reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g[t - 1], g[t], p0, None, winSize=(21, 21), maxLevel=3)
            pb, sb, _ = cv2.calcOpticalFlowPyrLK(g[t], g[t - 1], p1, None, winSize=(21, 21), maxLevel=3)
            ok = (st[:, 0] == 1) & (sb[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 1.0)
            keep = []
            for tr, o, p in zip(live, ok, p1[:, 0]):
                if o:
                    tr[0].append(t); tr[1].append(p); keep.append(tr)
                else:
                    done.append(tr)
            live = keep
        if t % 10 == 0 and len(live) < max_pts:
            mask = np.full(g[t].shape, 255, np.uint8)
            for tr in live:
                cv2.circle(mask, tuple(int(v) for v in tr[1][-1]), 10, 0, -1)
            new = cv2.goodFeaturesToTrack(g[t], max_pts - len(live), 0.01, 10, mask=mask)
            live += [([t], [p]) for p in (new[:, 0] if new is not None else [])]
    return [(np.array(a), np.array(b, float)) for a, b in done + live if len(a) >= min_len]


def demo_data(ctx, spec_name, e, step=2, max_frames=120):
    """(parent poses (T, 4, 4), tracks) of one demo before its arm's first gripper close."""
    from .wrist import WristCam, load_spec
    r = ctx.robot; wc = WristCam(spec_name, load_spec(ctx)[spec_name], r); S, A = ctx.src.arrays(e)
    ev = r.gripper_events(A).get(wc.arm, {"closes": []}); tc = min(ev["closes"] + [len(S)]); idx = np.arange(0, max(tc - 2, 2), step)[:max_frames]
    F = ctx.src.decode(spec_name, e)[idx]; sp = r.split(S); M = []
    for t in idx:
        r.fk({a: sp[a][t] for a in r.arms}, {a: sp["g" + a][t] for a in r.arms if "g" + a in sp}); M.append(r.frame(wc.fid))
    M = np.array(M); trs = []
    for fi, uv in tracks(F):
        moved = np.linalg.norm(M[fi[-1], :3, 3] - M[fi[0], :3, 3]) > 0.03 or np.degrees(np.linalg.norm(pin.log3(M[fi[0], :3, :3].T @ M[fi[-1], :3, :3]))) > 5
        if moved and np.linalg.norm(uv[-1] - uv[0]) < 3.0:   # fixed in the image while the camera moved: own gripper
            continue
        if np.linalg.norm(M[fi[-1], :3, 3] - M[fi[0], :3, 3]) < 0.02:   # amendment 2: parallax (camera baseline >= 2 cm)
            continue
        trs.append((fi, uv))
    return M, trs, wc


def _cams(M, X, d):
    Xd = X.copy(); Xd[:3, :3] = X[:3, :3] @ pin.exp3(d[:3]); Xd[:3, 3] = X[:3, 3] + X[:3, :3] @ d[3:6]
    return M @ Xd


def _project(C, P, f, cx, cy):
    c = np.einsum("nij,nj->ni", np.transpose(C[:, :3, :3], (0, 2, 1)), P - C[:, :3, 3])
    return np.stack([f * c[:, 0] / c[:, 2] + cx, f * c[:, 1] / c[:, 2] + cy], 1), c[:, 2]


def _triangulate(C, uv, f, cx, cy):
    """least-squares point closest to all rays (midpoint method)."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for Ck, u in zip(C, uv):
        r = Ck[:3, :3] @ np.array([(u[0] - cx) / f, (u[1] - cy) / f, 1.0]); r /= np.linalg.norm(r); Pp = np.eye(3) - np.outer(r, r)
        A += Pp; b += Pp @ Ck[:3, 3]
    return np.linalg.lstsq(A, b, rcond=None)[0]


def bundle(data, X, lf0, W, H, fix_cam=None, nfev=1000):
    """data: [(M, tracks)]. Returns (log focal, delta, median px, residual px). fix_cam=(lf, d) solves points only."""
    cx, cy = W / 2, H / 2; obs = []
    for M, trs in data:
        for fi, uv in trs:
            obs.append((M[fi], uv))
    if len(obs) < 20:
        return None
    lf, d = (lf0, np.zeros(6)) if fix_cam is None else fix_cam
    P0 = np.array([_triangulate(_cams(Mk, X, d), uv, np.exp(lf), cx, cy) for Mk, uv in obs])
    ncam = 0 if fix_cam is not None else 7; n = len(obs); rows = sum(2 * len(uv) for _, uv in obs)
    Mall = np.concatenate([Mk for Mk, _ in obs]); U = np.concatenate([uv for _, uv in obs]); pid = np.concatenate([np.full(len(uv), i) for i, (_, uv) in enumerate(obs)])

    def res(x):
        lf_, d_ = (x[0], x[1:7]) if ncam else (lf, d); P = x[ncam:].reshape(n, 3)
        u, z = _project(_cams(Mall, X, d_), P[pid], np.exp(lf_), cx, cy)
        return np.where(z[:, None] > 0.02, u - U, 50.0).ravel()
    J = lil_matrix((rows, ncam + 3 * n), dtype=int)
    r_ = np.arange(len(pid))
    for k in range(3):
        J[2 * r_, ncam + 3 * pid + k] = 1; J[2 * r_ + 1, ncam + 3 * pid + k] = 1
    if ncam:
        J[:, :ncam] = 1
    x0 = np.r_[[lf, *d] if ncam else [], P0.ravel()]
    sol = least_squares(res, x0, jac_sparsity=J, loss="huber", f_scale=2.0, max_nfev=nfev, x_scale="jac")
    e = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    lf_, d_ = (sol.x[0], sol.x[1:7]) if ncam else (lf, d)
    return float(lf_), d_, float(np.median(e)), e


def per_track(data, X, lf, d, W, H):
    f = float(np.exp(lf)); e = []
    for M, trs in data:
        for fi, uv in trs:
            C = _cams(M[fi], X, d); P = _triangulate(C, uv, f, W / 2, H / 2); u, z = _project(C, np.repeat(P[None], len(fi), 0), f, W / 2, H / 2)
            e.append(np.median(np.linalg.norm(u - uv, axis=1)) if (z > 0.02).all() else 100.0)
    return np.array(e)


def kept_median(e, rounds=3):
    """iterative rejection (keep <= max(3 px, 3 x median)): (median of the kept tracks, kept share)."""
    k = np.asarray(e, float)
    for _ in range(rounds):
        k = k[k <= max(3.0, 3 * np.median(k))] if len(k) else k
    return (float(np.median(k)) if len(k) else np.inf), (len(k) / max(len(e), 1))


def vp_cost_trunc(data, X, lf, d, W, H, cap=10.0):
    e = per_track(data, X, lf, d, W, H); return float(np.minimum(e, cap).mean()) if len(e) else np.inf


def vp_cost(data, X, lf, d, W, H, trim=0.2):
    """variable projection: every track re-triangulated in closed form at (focal, mount); trimmed mean (drop the worst
    `trim` share: moving content) of the per-track median reprojection error (px)."""
    f = float(np.exp(lf)); e = []
    for M, trs in data:
        for fi, uv in trs:
            C = _cams(M[fi], X, d); P = _triangulate(C, uv, f, W / 2, H / 2); u, z = _project(C, np.repeat(P[None], len(fi), 0), f, W / 2, H / 2)
            e.append(np.median(np.linalg.norm(u - uv, axis=1)) if (z > 0.02).all() else 100.0)
    e = np.sort(e)
    return float(e[: max(1, int(round(len(e) * (1 - trim))))].mean()) if len(e) else np.inf


def vp_fit(data, X, lf0, W, H):
    """Powell over (log focal, mount correction 6) minimising vp_cost."""
    from scipy.optimize import minimize
    sc = np.r_[0.05, [np.radians(2)] * 3, [0.01] * 3]
    r = minimize(lambda z: vp_cost_trunc(data, X, lf0 + z[0] * sc[0], z[1:] * sc[1:], W, H), np.zeros(7), method="Powell", options={"maxfev": 1500, "xtol": 1e-3, "ftol": 1e-4})
    z = r.x * sc; return float(lf0 + z[0]), z[1:], float(r.fun)


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv); opt = lambda k, v: a[a.index(k) + 1] if k in a else v  # noqa: E731
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    out, cfgs = pos[0], pos[1:]; nd = int(opt("--demos", 6)); tfx = float(opt("--truth-fx", 0)) or None
    from .context import Context
    from .wrist import load_spec
    t0 = time.time(); ctxs = [Context(cf) for cf in cfgs]; spec = load_spec(ctxs[0]); rep = {}
    for name in spec:
        demos, D = [], []                                      # amendment 2: demos where this wrist camera moves
        for c, e in [(c, e) for i in range(max(len(c.episodes()) for c in ctxs)) for c in ctxs for e in c.episodes()[i:i + 1]]:
            if len(demos) >= nd:
                break
            M_, t_, _ = demo_data(c, name, e)
            if len(M_) > 1 and np.sum(np.linalg.norm(np.diff(M_[:, :3, 3], axis=0), axis=1)) >= 0.05 and np.degrees(np.linalg.norm(pin.log3(M_[0, :3, :3].T @ M_[-1, :3, :3]))) >= 10:
                demos.append((c, e)); D.append((M_, t_))
        from .wrist import WristCam
        wc = WristCam(name, spec[name], ctxs[0].robot); W, H = wc.W, wc.H; fit, held = D[0::2], D[1::2]; best = None; trials = []
        for cn, Rc in CONVENTIONS.items():
            X = wc.X.copy()
            if Rc is not None:
                X[:3, :3] = Rc
            for f0 in np.geomspace(0.5 * W, 2 * W, 7):
                lf, d, med = vp_fit(fit, X, float(np.log(f0)), W, H); hm, share = kept_median(per_track(held, X, lf, d, W, H))
                trials.append({"convention": cn, "f0": float(f0), "fx": float(np.exp(lf)), "fit_px": med, "heldout_px": hm, "heldout_kept_share": share,
                               "mount_cm": float(100 * np.linalg.norm(d[3:])), "mount_deg": float(np.degrees(np.linalg.norm(d[:3])))})
                print(name, json.dumps(trials[-1]), flush=True)
                if best is None or hm < best["heldout_px"]:
                    best = trials[-1]
        best = dict(best); best["fx_ratio_truth"] = best["fx"] / tfx if tfx else None
        best["ok"] = bool(best["heldout_px"] <= 1.5 and best["mount_cm"] <= 2 and best["mount_deg"] <= 3 and (tfx is None or abs(best["fx_ratio_truth"] - 1) <= 0.03))
        rep[name] = {"best": best, "trials": trials, "demos": [[str(c.config_path), int(e)] for c, e in demos],
                     "tracks": [len(t) for _, t in D]}
        print(name, "BEST", json.dumps(best), flush=True)
    rep["seconds"] = time.time() - t0; open(out, "w").write(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
