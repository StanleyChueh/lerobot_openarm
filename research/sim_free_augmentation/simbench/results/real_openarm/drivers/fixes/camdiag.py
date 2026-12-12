"""P0-2 camera diagnosis (PROTOCOL 20:19, CAMDIAG). Analysis only: rebuilds arm masks exactly as rig_calib does and measures
where the fitted rig camera's robot contour misses the real arm-mask edge. Tests lens (L), timing (T), robot model (M).
Usage: camdiag.py OUT_DIR   (GPU: SAM2 masks; run as a capped systemd unit)"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2, torch, pinocchio as pin
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/sfagen")
from sfagen import calibrate, mesh
from sfagen.context import Context
from sfagen.recon import Recon, interp_rows

RIG = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/real_openarm/rig")
P7 = json.load(open(RIG / "calibration.json"))["params7"]
B, PR, PRL = "setup_insertbattery_v03_cfg_LRR", "setup_pringles_v01_cfg_R", "setup_pringles_v01_cfg_RL"
FIT = [(B, 0), (B, 1), (B, 2), (PRL, 0), (PRL, 8), (PR, 1)]          # the 6 rig_calib demos
HELD = [(B, 4), (B, 6), (PR, 3), (PR, 5)]
DELTAS = [-2, -1, -0.5, 0, 0.5, 1, 2]
RC = {"masks_only": True, "masks_only_lag": "photometric", "lag_pairs": 4, "plate_frames": 150}
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); dev = "cuda:0"


def contour(G, cam, Ms, m, near_obj, sc, agree=0.3, half=8):
    """calibrate._agreed_contour with the geometry id of every contour pixel (foot 0, agreement filter as rig_calib)."""
    arm = torch.tensor([s != "B" for s in G.side] + [False], device=dev); k3 = np.ones((3, 3), np.uint8); kc = np.ones((5, 5), np.uint8)
    Wp = G.world(Ms); _, lab, pt = mesh.splat(Wp, G.gid, cam, foot=0, dev=dev)
    r = (arm[lab.clamp(min=0)] & (lab >= 0)).cpu().numpy(); pt = pt.cpu().numpy(); lab = lab.cpu().numpy()
    rf = cv2.morphologyEx(r.astype(np.uint8), cv2.MORPH_CLOSE, kc); n, cc, st, _ = cv2.connectedComponentsWithStats(1 - rf)
    rf = (rf > 0) | np.isin(cc, [k for k in range(1, n) if st[k, 4] < 400 * sc * sc]); b = max(2, round(4 * sc))
    e = rf & ~(cv2.erode(rf.astype(np.uint8), k3) > 0) & ~near_obj & (pt >= 0); e[:b] = e[-b:] = False; e[:, :b] = e[:, -b:] = False
    ys, xs = np.nonzero(e)
    w = 2 * max(round(half * sc), 2) + 1; fm = cv2.blur(m.astype(np.float32), (w, w)); fr = cv2.blur(rf.astype(np.float32), (w, w))
    ok = np.abs(fm[ys, xs] - fr[ys, xs]) < agree; ys, xs = ys[ok], xs[ok]
    X = Wp[torch.tensor(pt[ys, xs], device=dev)].cpu().numpy().astype(np.float64)
    return X, ys, xs, lab[ys, xs]


def demo(g, e):
    cfg = RIG / g / "cfg.yaml"; ctx = Context(str(cfg), str(RIG / g)); cd = OUT / f"cache_{g}_{e}"; cd.mkdir(exist_ok=True); ctx.cache_dir = cd
    ctx.calib = {**(ctx.calib or {}), "params7": P7, "adopted": True}; ctx.cam = ctx.cam0.perturbed(P7)
    ctx.cfg.setdefault("reconstruction", {}).update(RC)
    t0 = time.time(); rec = Recon(ctx, e, dev); G = mesh.Geometry(ctx.robot, device=dev, spacing=0.0015)
    cam = ctx.cam; sc = cam.W / 640; tau = 10 * sc
    fr = calibrate.contour_frames(rec)                         # same frames as the fit (every 4th, objects excluded)
    js = [j for j in range(3, rec.T - 3, 4) if np.any([rec.masks[s][j] > 0 for s in rec.arms], 0).sum() >= 400 * sc * sc]
    assert len(js) == len(fr), (len(js), len(fr))
    v = np.max([np.abs(rec.gv[s][1:] - rec.gv[s][:-1]).max(1) for s in rec.arms], 0); v = np.r_[v, v[-1]]
    out = {"g": g, "e": e, "lag": float(rec.lag), "T": rec.T, "W": cam.W, "H": cam.H, "frames": [], "dist": {d: [] for d in DELTAS}}
    for j, (Ms0, iy, ix, _, near_obj, m) in zip(js, fr):
        rowd = {}
        for d in DELTAS:
            if d == 0:
                Ms = Ms0
            else:
                ts = np.array([j + rec.lag + d]); q = {s: interp_rows(rec.sp[s], ts)[0] for s in rec.arms}
                gq = {s: float(interp_rows(rec.sp["g" + s][:, None], ts)[0, 0]) for s in rec.arms if "g" + s in rec.sp}
                Ms = G.placements(q, gq)
            X, ys, xs, lab = contour(G, cam, Ms, m, near_obj, sc)
            dd = calibrate.edge_distance(iy, ix, ys, xs); out["dist"][d].append(dd.astype(np.float32))
            if d == 0:
                rowd = {"j": j, "speed": float(max(v[j - 1], v[j])), "X": X.astype(np.float32), "xs": xs.astype(np.int16), "ys": ys.astype(np.int16),
                        "lab": lab.astype(np.int32), "d": dd.astype(np.float32), "iy": iy, "ix": ix}
        out["frames"].append(rowd)
    out["sec"] = time.time() - t0; out["tau"] = tau
    out["names"] = [g_.name for g_ in ctx.robot.vis.geometryObjects]
    out["cam"] = {"R": cam.R, "t": cam.t, "K": cam.K}
    del rec; torch.cuda.empty_cache()
    print(json.dumps({"demo": [g, e], "frames": len(js), "lag": out["lag"], "mean_d0_within_tau": float(np.mean(np.concatenate(out["dist"][0])[np.concatenate(out["dist"][0]) <= tau])), "sec": round(out["sec"], 1)}), flush=True)
    return out


def project(params, X, R0, t0, K0, model):
    w, dt, s = params[:3], params[3:6], params[6]
    R = R0 @ pin.exp3(w); c = (X - (t0 + dt)) @ R; xn = c[:, :2] / c[:, 2:3]
    if model in ("b", "c"):
        r2 = (xn ** 2).sum(1, keepdims=True); xn = xn * (1 + params[7] * r2 + params[8] * r2 ** 2)
    cx, cy = (K0[0, 2] + params[9], K0[1, 2] + params[10]) if model == "c" else (K0[0, 2], K0[1, 2])
    f = K0[0, 0] * np.exp(s)
    return np.c_[f * xn[:, 0] + cx, f * xn[:, 1] + cy]


def lookup(frames, P, W, H):
    """nearest real arm-mask edge for each projected point (per frame EDT indices) -> target pixel and distance."""
    U = np.full_like(P, np.nan); D = np.full(len(P), np.inf)
    for (a, b, f) in frames:
        u = np.round(P[a:b]).astype(int); ok = (u[:, 0] >= 0) & (u[:, 0] < W) & (u[:, 1] >= 0) & (u[:, 1] < H)
        uu = u[ok]; ty = f["iy"][uu[:, 1], uu[:, 0]].astype(float); tx = f["ix"][uu[:, 1], uu[:, 0]].astype(float)
        idx = np.nonzero(ok)[0] + a; U[idx] = np.c_[tx, ty]; D[idx] = np.hypot(P[idx, 0] - tx, P[idx, 1] - ty)
    return U, D


def stack(demos):
    X, frames, a = [], [], 0
    for o in demos:
        for f in o["frames"]:
            n = len(f["X"]); X.append(f["X"].astype(np.float64)); frames.append((a, a + n, f)); a += n
    return np.concatenate(X), frames


def refit(model, Xf, ff, Xh, fh, R0, t0, K0, W, H, tau):
    from scipy.optimize import least_squares
    npar = {"a": 7, "b": 9, "c": 11}[model]; p = np.zeros(npar)
    for _ in range(3):
        U, D = lookup(ff, project(p, Xf, R0, t0, K0, model), W, H); ok = D <= tau
        Xk, Uk = Xf[ok], U[ok]
        if len(Xk) > 80000:                                   # speed: a fixed random subset per iteration
            k_ = np.random.default_rng(0).choice(len(Xk), 80000, replace=False); Xk, Uk = Xk[k_], Uk[k_]
        res = lambda q: (project(q, Xk, R0, t0, K0, model) - Uk).ravel()   # noqa: E731
        p = least_squares(res, p, loss="huber", f_scale=1.0, x_scale=np.r_[[1e-3] * 6, [1e-3], [1e-2] * (npar - 7)]).x
    ev = {}
    for name, X, fr in (("fit", Xf, ff), ("held", Xh, fh)):
        _, D = lookup(fr, project(p, X, R0, t0, K0, model), W, H)
        ev[name] = {"mean_within_tau": float(D[D <= tau].mean()), "share_within_tau": float((D <= tau).mean()), "mean_clipped": float(np.minimum(D, tau).mean())}
    return p, ev


def main():
    res = {"fit": [demo(*d) for d in FIT], "held": [demo(*d) for d in HELD]}
    tau = res["fit"][0]["tau"]; W, H = res["fit"][0]["W"], res["fit"][0]["H"]; names = res["fit"][0]["names"]
    C = res["fit"][0]["cam"]; R0, t0, K0 = C["R"], C["t"], C["K"]
    rep = {"tau_px": tau, "W": W, "H": H, "demos": {k: [[o["g"], o["e"], o["lag"], len(o["frames"]), round(o["sec"], 1)] for o in v] for k, v in res.items()}}
    # T: offsets and speed quartiles
    rep["T"] = {}
    for k, v in res.items():
        rep["T"][k] = {str(d): float(np.mean([x for o in v for a in o["dist"][d] for x in a[a <= tau]])) for d in DELTAS}
        sp = np.array([f["speed"] for o in v for f in o["frames"]]); mf = np.array([np.mean(f["d"][f["d"] <= tau]) if (f["d"] <= tau).any() else np.nan for o in v for f in o["frames"]])
        q1, q3 = np.nanquantile(sp, [0.25, 0.75]); rep["T"][k]["slow_q_mean"] = float(np.nanmean(mf[sp <= q1])); rep["T"][k]["fast_q_mean"] = float(np.nanmean(mf[sp >= q3]))
    # M: per geometry
    rep["M"] = {}
    for k, v in res.items():
        lab = np.concatenate([f["lab"] for o in v for f in o["frames"]]); d = np.concatenate([f["d"] for o in v for f in o["frames"]]); ok = d <= tau
        per = {names[g]: [float(d[ok & (lab == g)].mean()), int((ok & (lab == g)).sum())] for g in np.unique(lab) if (ok & (lab == g)).sum() >= 500}
        rep["M"][k] = per
    # image map of the error (8 x 6 cells), fit + held-out pooled
    xs = np.concatenate([f["xs"] for v in res.values() for o in v for f in o["frames"]]); ys = np.concatenate([f["ys"] for v in res.values() for o in v for f in o["frames"]])
    d = np.concatenate([f["d"] for v in res.values() for o in v for f in o["frames"]]); ok = d <= tau
    cell = np.full((6, 8), np.nan); cnt = np.zeros((6, 8), int)
    for i in range(6):
        for jx in range(8):
            s = ok & (ys * 6 // H == i) & (xs * 8 // W == jx); cnt[i, jx] = s.sum()
            if s.sum() >= 200:
                cell[i, jx] = d[s].mean()
    rep["image_map"] = {"mean": cell.tolist(), "count": cnt.tolist()}
    rad = np.hypot(xs - K0[0, 2], ys - K0[1, 2]) / np.hypot(W / 2, H / 2); rb = np.linspace(0, 1, 6)
    rep["radial"] = [[float(rb[i]), float(rb[i + 1]), float(d[ok & (rad >= rb[i]) & (rad < rb[i + 1])].mean()) if (ok & (rad >= rb[i]) & (rad < rb[i + 1])).sum() >= 200 else None, int((ok & (rad >= rb[i]) & (rad < rb[i + 1])).sum())] for i in range(5)]
    # L: refits
    Xf, ff = stack(res["fit"]); Xh, fh = stack(res["held"]); rep["L"] = {}
    _, D = lookup(fh, project(np.zeros(7), Xh, R0, t0, K0, "a"), W, H); rep["L"]["fitted_camera_held"] = float(D[D <= tau].mean())
    for mdl in ("a", "b", "c"):
        p, ev = refit(mdl, Xf, ff, Xh, fh, R0, t0, K0, W, H, tau); rep["L"][mdl] = {"params": p.tolist(), **ev}; print(json.dumps({mdl: ev}), flush=True)
    # registered decisions
    a_, b_ = rep["L"]["a"]["held"]["mean_within_tau"], rep["L"]["b"]["held"]["mean_within_tau"]
    th = rep["T"]["held"]; best = min(DELTAS, key=lambda x: th[str(x)])
    med = {k: np.median([x[0] for x in rep["M"][k].values()]) for k in rep["M"]}
    flag = sorted(n for n in rep["M"]["fit"] if n in rep["M"]["held"] and rep["M"]["fit"][n][0] >= 2 * med["fit"] and rep["M"]["held"][n][0] >= 2 * med["held"])
    rep["decision"] = {"L_lens": bool(a_ - b_ >= 0.3 and (a_ - b_) / a_ >= 0.10), "L_gain_px": a_ - b_,
                       "T_timing": bool(th["0"] - th[str(best)] >= 0.3 or rep["T"]["held"]["fast_q_mean"] >= 1.5 * rep["T"]["held"]["slow_q_mean"]),
                       "T_best_offset_frames": best, "T_gain_px": th["0"] - th[str(best)], "T_fast_over_slow": rep["T"]["held"]["fast_q_mean"] / rep["T"]["held"]["slow_q_mean"],
                       "M_flagged_parts": flag}
    json.dump(rep, open(OUT / "results.json", "w"), indent=1); print(json.dumps(rep["decision"]), flush=True)


if __name__ == "__main__":
    main()
