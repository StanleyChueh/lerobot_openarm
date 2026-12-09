"""Camera self-calibration for any fixed camera (head, front, side), from the demos only: no board, no simulator.
One camera for everything recorded with it: pass every config that shares it (all arm groups of a dataset, and other
tasks recorded on the same rig); their demos are pooled.
  1. coarse  point tracks + joint trajectory (track_calib.run; CPU processes, one per config) run WHILE the GPU scores
             motion silhouettes (sil_calib) on random cameras around the guess; Nelder-Mead from the best samples and
             from every track camera; the camera with the highest silhouette IoU wins (each signal alone failed on some
             tasks: tracks on move_can_pot, silhouettes on Franka; contour refine captures starts up to ~35-40 px).
  2. refine  rounds of [reconstruct `refine_demos` demos taken round-robin over the configs (arm/object masks only,
             parallel GPU workers) -> contour ICP on the even ones -> adopted if the mean contour distance on the odd
             (held-out) ones drops]; the per-demo lag of round 0 is reused afterwards; stop at the first rejected round.
Image-only: the truth camera (--truth JSON) is read only to report errors afterwards.
Usage: python -m sfagen.rig_calib OUT_DIR CFG [CFG ...] [--workers 6] [--gpus 0,1] [--truth CAMERA_TRUTH.json] [--no-tracks]
  each CFG's work dir becomes OUT_DIR/<cfg name>; table_height.json / lowest_arm.json are copied from its own work dir.
Writes OUT_DIR/calibration.json (params7 relative to the shared guess) and OUT_DIR/rig_calib.json (timing, rounds)."""
from __future__ import annotations
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np, yaml

FAST = {"intrinsics": "trusted", "track_max": 600, "track_samples": 100, "track_starts": 2, "track_nfev": 50,
        "sil_samples": 200, "sil_starts": 3, "sil_nfev": 150, "sil_episodes": 8, "sil_frames_per_episode": 6,
        "masks_only": True, "masks_only_lag": "photometric", "lag_pairs": 4, "reuse_lag": True, "refine_frames": 400, "refine_demos_max": 6, "refine_rounds": 1, "refine_rounds_max": 4, "workers_per_gpu": 2, "screen_max": 6, "fallback_starts": 2, "plate_frames": 150, "refine_window": "auto", "lag_round0": "scan", "slow_frames": None, "stop_px": 0.5, "track_workers": 3, "contour_foot": 0, "contour_spacing": 0.0015, "agree": 0.3, "agree_half": 8, "icp_frames": 120, "icp_skip_px": 5.0}


def _tracks(args):
    cfg, work = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from .context import Context
    from . import track_calib
    t0 = time.time(); rep = track_calib.run(Context(cfg, work), log=lambda *a: None); return np.array(rep["params7"], float), time.time() - t0


def fit_starts(GG, cam, fit, icp_too):
    """start 0: the current camera; start 1 (icp_too): after a coarse contour ICP. Each start: sub-pixel SDF fit + edge
    offset, scored on the agreed contour; the lower score wins (first on a tie). Without `agree`: the last start, no SDF.
    With 2 GPUs the two starts run side by side, one per GPU (same kernels: bit-identical to running them in turn)."""
    from concurrent.futures import ThreadPoolExecutor
    from . import calibrate
    def one(k):
        G_, Gc_, dev = GG[k % len(GG)]
        ff = FAST["intrinsics"] == "fit"                                       # R53a: pooled focal
        c = cam if k == 0 else calibrate.contour_icp(Gc_, cam, fit[::max(1, len(fit) // FAST["icp_frames"])], dev, lambda *a: None, fit_focal=ff, foot=1)
        if not FAST["agree"]:
            return c, None, 0.0
        sol, d = calibrate.sdf_refine(G_, c, fit, dev, agree=FAST["agree"], half=FAST["agree_half"], fit_focal=ff)
        return sol, d, calibrate.contour_pairs(G_, sol, fit, 0, dev, agree=FAST["agree"])[2]
    ks = [0, 1] if icp_too else [0]
    with ThreadPoolExecutor(len(ks)) as ex:
        out = list(ex.map(one, ks))
    if not FAST["agree"]:
        return out[-1][0], None
    k = int(np.argmin([o[2] for o in out])); return out[k][0], out[k][1]


def image_move(ca, cb, X):
    """median image displacement (px) of robot points X between cameras ca and cb, over the points either camera sees
    (masks and SAM2 prompts depend only on those; v9d 12-04: off-image arm parts swung 131 px on move_can_pot while the
    visible gripper moved ~4 px, forcing extra rounds and lag searches). All points if fewer than 50 are visible."""
    ua, za = ca.project(X); ub, zb = cb.project(X)
    vis = lambda u, z: (z > 0) & (u[:, 0] >= 0) & (u[:, 0] < ca.W) & (u[:, 1] >= 0) & (u[:, 1] < ca.H)   # noqa: E731
    k = vis(ua, za) | vis(ub, zb); k = k if k.sum() >= 50 else np.ones(len(X), bool)
    return float(np.median(np.linalg.norm(ua - ub, axis=1)[k]))


def truth_error(cam, truth):
    from .camera import Camera
    T = Camera({"intrinsics": truth["intrinsics"], "extrinsics": truth})
    g = np.stack(np.meshgrid(np.linspace(.45, .95, 11), np.linspace(-.35, .35, 15), np.linspace(.74, .90, 3)), -1).reshape(-1, 3)
    ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H); u, _ = cam.project(g)
    return float(np.median(np.linalg.norm(u - ut, axis=1)[vis]))


def truth_error_mm(cam, truth):
    """metric error (mm): the table grid seen by the true camera, back-projected through `cam` onto each point's own
    table-height plane; median distance. Resolution-free, comparable to the mm figures of hand-eye papers."""
    from .camera import Camera
    T = Camera({"intrinsics": truth["intrinsics"], "extrinsics": truth})
    g = np.stack(np.meshgrid(np.linspace(.45, .95, 11), np.linspace(-.35, .35, 15), np.linspace(.74, .90, 3)), -1).reshape(-1, 3)
    ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H)
    d = [np.linalg.norm(cam.backproject_plane(ut[i:i + 1], g[i, 2])[0] - g[i]) for i in np.flatnonzero(vis)]
    return 1000 * float(np.median(d))


def main():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    import pinocchio as pin, torch
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d  # noqa: E731
    workers, gpus = int(opt("--workers", 6)), [int(g) for g in opt("--gpus", "0").split(",")]
    for kv in opt("--set", "").split(","):                              # experiments: --set key=value,key=value
        if kv:
            k, v = kv.split("="); FAST[k] = yaml.safe_load(v)
    from . import calibrate as _c; _c.CONTOUR_FOOT = int(FAST["contour_foot"])
    truth = json.loads(Path(opt("--truth", "")).read_text()) if "--truth" in a else None
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    out = Path(pos[0]).resolve(); out.mkdir(parents=True, exist_ok=True); cfgs = {}
    for cf in pos[1:]:
        c = yaml.safe_load(Path(cf).read_text()); t = f"{Path(cf).parent.name}_{Path(cf).stem}"; w = out / t; w.mkdir(exist_ok=True)
        for f in ("table_height.json", "lowest_arm.json"):
            if c.get("work_dir") and (Path(c["work_dir"]) / f).exists():
                shutil.copy2(Path(c["work_dir"]) / f, w / f)
        (w / "calibration.json").unlink(missing_ok=True)
        c["calibration"] = {**c.get("calibration", {}), **FAST}; c["work_dir"] = str(w)
        if "--focal-scale" in a:                                             # experiments (R53a): start from a wrong focal
            for k_ in ("fx", "fy"):
                c["camera"]["intrinsics"][k_] = float(c["camera"]["intrinsics"][k_]) * float(opt("--focal-scale", 1))
        (w / "cfg.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        cfgs[t] = (str(w / "cfg.yaml"), str(w))
    from .context import Context
    from .recon import Recon
    from . import calibrate, sil_calib
    ctxs, robots = {}, {}                                                    # one Robot per distinct robot config (RAM)
    for t, (cf, w) in cfgs.items():
        rc_ = yaml.safe_load(Path(cf).read_text())["robot"]; key = json.dumps(rc_, sort_keys=True) + str(Path(cf).parent if not Path(rc_["urdf"]).is_absolute() else "")
        ctxs[t] = Context(cf, w, robot=robots.get(key)); robots.setdefault(key, ctxs[t].robot)
    cam0 = next(iter(ctxs.values())).cam0
    assert all(np.allclose(x.cam0.R, cam0.R) and np.allclose(x.cam0.t, cam0.t) for x in ctxs.values()), "configs must share the camera guess"
    ds = {}                                                                  # dataset root -> its configs (arm groups)
    for t, x in ctxs.items():
        ds.setdefault(str(x.src.root), []).append(t)
    T0 = time.time(); rep = {"configs": list(cfgs), "seconds": {}, "flags": dict(FAST)}; spawn = mp.get_context("spawn")
    err = (lambda p: truth_error(cam0.perturbed(p), truth)) if truth else (lambda p: None)
    err_mm = (lambda p: truth_error_mm(cam0.perturbed(p), truth)) if truth else (lambda p: None)
    if "--start" in a:                                                         # experiments: refine from a given camera
        p = np.array(json.loads(Path(opt("--start", "")).read_text())["params7"], float); p[6] = 0.0; cands = [p]; rep["coarse"] = {"start_file": opt("--start", ""), "px": err(p)}
    else:
        # 1. coarse: tracks on CPU in the background, silhouettes on the GPU now
        tp = None if "--no-tracks" in a else ProcessPoolExecutor(min(len(cfgs) if len(cfgs) <= 6 else len(ds), max(1, os.cpu_count() // 4), FAST["track_workers"]), mp_context=spawn)   # ~6 GB RAM each
        big = list(cfgs) if len(cfgs) <= 6 else [max(v, key=lambda t: len(ctxs[t].episodes())) for v in ds.values()]   # many configs: largest group per dataset
        tf = [tp.submit(_tracks, cfgs[t]) for t in big] if tp else []
        S = None
        for root in dict.fromkeys(str(x.src.root) for x in ctxs.values()):     # every dataset once, all its demos
            x = next(x for x in ctxs.values() if str(x.src.root) == root)
            s = sil_calib.SilScore(x, x.src.episode_ids[:max(1, FAST["sil_episodes"] // len(ds))], FAST["sil_frames_per_episode"], "cuda:0")
            S = s if S is None else (S.data.extend(s.data) or S)
        track_p = [f.result()[0] for f in tf]
        if tp:
            tp.shutdown()
        rep["seconds"]["tracks_and_silhouette_data"] = time.time() - T0
        nf_ = int(FAST.get("focal_grid") or 0)                            # R53b: no trusted focal -> search a log-focal grid
        lfs = [float(np.log(f / cam0.K[0, 0])) for f in np.geomspace(0.5 * cam0.W, 2 * cam0.W, nf_)] if nf_ else [0.0]
        nw = max(1, int(FAST.get("grid_workers", 1)))                     # S5b: grid searches side by side (identical results)
        SS = [S] + ([S.to(f"cuda:{g}") for g in gpus[1:]] if nw > 1 and len(lfs) > 1 else [])

        def one_lf(k):
            lf = lfs[k]; Sk = SS[k % len(SS)]
            p6, iou = sil_calib.search(lambda p, lf=lf: Sk(cam0.perturbed(np.r_[p, lf])), FAST, track_p, print)
            opt = iou.pop("optima"); print(json.dumps({"focal_grid_fx": float(cam0.K[0, 0] * np.exp(lf)), "iou": iou["fitted"]}), flush=True)
            return (iou, np.r_[p6, lf], [np.r_[q[:6], lf] for q in opt])
        if nw > 1 and len(lfs) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(nw) as ex:
                runs = list(ex.map(one_lf, range(len(lfs))))
        else:
            runs = [one_lf(k) for k in range(len(lfs))]
        del SS
        kb = int(np.argmax([r_[0]["fitted"] for r_ in runs])); iou, p = runs[kb][0], runs[kb][1]; rep["seconds"]["coarse"] = time.time() - T0
        if nf_:
            rep["focal_grid"] = [{"fx": float(cam0.K[0, 0] * np.exp(lf)), "iou": r_[0]["fitted"]} for lf, r_ in zip(lfs, runs)]
        cands = [p] + [np.r_[q[:6], p[6]] for q in track_p] + ([np.asarray(q[:7], float) for q in track_p] if FAST["intrinsics"] == "fit" else []) + [q for r_ in runs for q in r_[2]]   # all coarse optima: the
        # silhouette score can prefer a wrong camera whose arm covers a carried object or shadow (move_can_pot); own SAM2 masks decide
        cands = [q for i, q in enumerate(cands) if all(np.linalg.norm(q[:3] - r[:3]) > np.radians(0.5) or np.linalg.norm(q[3:6] - r[3:6]) > 0.01 for r in cands[:i])]
        cands = [cands[0]] + sorted(cands[1:], key=lambda q: -S(cam0.perturbed(q)))
        Xs = torch.cat([W[::50] for W, _ in S.data[:10]]).cpu().numpy().astype(np.float64); keep = []   # v9d: a candidate within
        for q in cands:                                    # icp_skip_px (robot image move) of a better-ranked one is the same start
            if all(image_move(cam0.perturbed(q), cam0.perturbed(r), Xs) > FAST["icp_skip_px"] for r in keep):
                keep.append(q)
        cands = keep[:FAST["screen_max"]]
        del S; torch.cuda.empty_cache()                                          # GPU room for the refine workers
        rep["coarse"] = {"silhouette_iou": iou, "px": err(p), "params7": p.tolist(), "tracks_px": [err(np.r_[q[:6], 0.0]) for q in track_p],
                         "screened": len(cands), "optima_px": [err(q) for r_ in runs for q in r_[2]]}
        print(json.dumps({"coarse": rep["coarse"], "seconds": rep["seconds"]}), flush=True)
    # 2. refine: demos round-robin over the configs, even = fit, odd = held out. Every camera is judged on masks built WITH it
    # (judging a new camera on the old camera's masks favours the old one: it rejected 24.6 -> 1.27 px on place_empty_cup).
    from . import mesh
    G = mesh.Geometry(next(iter(ctxs.values())).robot, device="cuda:0", spacing=FAST["contour_spacing"])   # frames carry link poses: any spacing
    Gc = mesh.Geometry(next(iter(ctxs.values())).robot, device="cuda:0", spacing=0.003)          # coarse ICP (speed: 79 -> 10 s/round)
    GG = [(G, Gc, "cuda:0")]                     # speed: the fit's second start runs on the second GPU (identical result there)
    if len(gpus) > 1:
        rob = next(iter(ctxs.values())).robot; d1 = f"cuda:{gpus[1]}"
        GG.append((mesh.Geometry(rob, device=d1, spacing=FAST["contour_spacing"]), mesh.Geometry(rob, device=d1, spacing=0.003), d1))
    per = {}                                                                 # per dataset: its demos, arm groups interleaved
    for root, ts in ds.items():
        n = max(len(ctxs[t].episodes()) for t in ts); per[root] = [(t, ctxs[t].episodes()[i]) for i in range(n) for t in ts if i < len(ctxs[t].episodes())]
    demos = []
    for i in range(max(len(v) for v in per.values())):                       # round-robin over datasets
        demos += [v[i] for v in per.values() if i < len(v)]
    L = lambda d: int(ctxs[d[0]].src.eps.set_index("episode_index").loc[d[1], "length"])   # noqa: E731
    Wv = FAST["refine_window"] if FAST["refine_window"] != "auto" else 4 * FAST["refine_frames"] // FAST["refine_demos_max"] + 6   # D (12-04): video
    pos = {d: i for i, d in enumerate(demos)}           # frames per demo, so long demos fill the budget with more, shorter jobs (wall ~ total SAM2 frames)

    def win(d):
        """staggered window of a long demo: start / middle / end in turn over the demos, so every phase of the task is covered."""
        T = L(d)
        if not Wv or T <= Wv:
            return None
        s = (T - Wv) * (pos[d] % 3) // 2; return [s, s + Wv]
    n_fr = lambda d: (min(L(d), Wv or L(d)) - 6) // 4   # contour frames of a demo (every 4th)  # noqa: E731
    k, tot = 0, 0
    while k < min(len(demos), FAST["refine_demos_max"]) and (tot < FAST["refine_frames"] or k < 2 or k % 2):   # frame budget, even = fit/held-out pairs
        tot += n_fr(demos[k]); k += 1
    demos = demos[:k]; lag, hist = {}, []; t2 = time.time(); rnd_dir = [0]
    rc = {"masks_only": True, "masks_only_lag": FAST["masks_only_lag"], "lag_pairs": FAST["lag_pairs"], "sam2_model": FAST.get("sam2_model"), "plate_frames": FAST["plate_frames"]}
    if FAST.get("lag_fixed") is not None:                                    # experiments: one known lag for every demo
        rc["lag_fixed"] = float(FAST["lag_fixed"])

    pools, per_gpu = {}, [max(1, min(workers // len(gpus), FAST["workers_per_gpu"]))]   # 2/GPU (12-04): a long-demo job peaks at 5.7 GB RAM; 6 OOM-killed in 40 GB   # speed (12-04): workers live for the whole refine,

    def pool(g):                                       # one pool per GPU (a worker keeps its robot and SAM2 model)
        if g not in pools:
            pools[g] = ProcessPoolExecutor(per_gpu[0], mp_context=spawn, initializer=calibrate._gpu_init, initargs=(g,))
        return pools[g]

    job_s = []

    def reconstruct(pairs):
        """pairs: [(demo, params7, rc)] -> per pair (lag, contour frames on GPU); parallel workers, at most 3 per GPU."""
        rnd_dir[0] += 1; jobs = []
        for i, ((t, e), q, r) in enumerate(pairs):
            cd = Path(cfgs[t][1]) / f"cache_rig{rnd_dir[0]}_{i}"
            w_ = win((t, e)); r = {**r, "frame_window": w_} if w_ else r
            jobs.append((cfgs[t][0], cfgs[t][1], str(cd), e, gpus[i % len(gpus)], list(map(float, q)), r, FAST["slow_frames"]))
        res = [None] * len(jobs)
        while any(r is None for r in res):   # out of GPU/host memory (a worker raised or was OOM-killed): rerun those jobs with half the
            todo = [i for i, r in enumerate(res) if r is None]   # workers; same jobs, same results (12-04: 4 of 50 tasks crashed)
            fs = {i: pool(jobs[i][4]).submit(calibrate._frames_job, jobs[i]) for i in todo}
            failed = False
            for i, f in fs.items():
                try:
                    res[i] = f.result()
                except Exception as ex_:  # noqa: BLE001
                    if per_gpu[0] == 1 or not (isinstance(ex_, BrokenProcessPool) or "out of memory" in str(ex_).lower()):
                        raise
                    failed = True; print(json.dumps({"retry": type(ex_).__name__, "workers_per_gpu": per_gpu[0], "job": i}), flush=True)
            if failed:
                for ex in pools.values():
                    ex.shutdown(wait=True, cancel_futures=True)
                pools.clear(); torch.cuda.empty_cache(); per_gpu[0] = max(1, per_gpu[0] // 2)
        for j in jobs:
            shutil.rmtree(j[2], ignore_errors=True)
        job_s[:] = [round(float(r[1]), 1) for r in res]
        return [(lg, fr) for _, _, lg, fr in res]

    def moved(pa, pb, frames):
        """median image displacement (px) of the robot points between two cameras: an image-only size of a camera update."""
        X = np.concatenate([G.world(fr[0])[::50].cpu().numpy() for fr in frames[:10]])   # fr[0]: link placements
        return image_move(cam0.perturbed(pa), cam0.perturbed(pb), X)

    rco = {"masks_only": True, "masks_only_lag": "scan", "sam2_model": FAST.get("sam2_model"), "plate_frames": FAST["plate_frames"]}
    if len(cands) > 1:   # screen the coarse candidates on one demo each (cheap lag): lowest own-mask contour distance wins
        out_s = reconstruct([(demos[0], q, rco) for q in cands])
        sc = [calibrate.contour_pairs(G, cam0.perturbed(q), fr, 0, "cuda:0")[2] for q, (_, fr) in zip(cands, out_s)]
        k = int(np.argmin(sc)); p = cands[k].copy(); del out_s; torch.cuda.empty_cache()
        order = [cands[i].copy() for i in np.argsort(sc)]   # v9h: fallback starts, in screen order
        rep["screen"] = {"contour_px": sc, "px": [err(q) for q in cands], "picked": k, "cands": [q.tolist() for q in cands], "seconds": time.time() - t2}
        print(json.dumps({"screen": rep["screen"]}), flush=True)
    # v9h (12-04): a refinement that ends flagged (held-out > 2 px, agreement < 0.25 or not converged) is retried from the next
    # screened start, up to fallback_starts times; first unflagged attempt wins, else the lowest held-out one (still flagged).
    # turn_switch: every start scored 14-18 px on the screen; refinement from one start stuck at 37 px, from others reached 0.66 px.
    attempts = []
    starts = (order if len(cands) > 1 else [p])[:1 + FAST["fallback_starts"]]
    for p in starts:
        lag, hist = {}, []
        prev = None; lag_photo = FAST["lag_round0"] == FAST["masks_only_lag"]
        for rnd in range(max(FAST["refine_rounds"], FAST["refine_rounds_max"])):
            # lag (12-04): round 0 takes the cheap scan lag (its camera may be tens of px off: a photometric lag found there and reused
            # stalled turn_switch at 5 px); the photometric lag is found in round 1, and again after any coarse update (> icp_skip_px)
            new_lag = rnd == 0 or not lag_photo or hist[-1].get("update_px", 0.0) > FAST["icp_skip_px"]
            r0 = {**rc, "masks_only_lag": FAST["lag_round0"]} if rnd == 0 else rc
            tr = time.time(); res = reconstruct([(d, p, r0 if new_lag else {**rc, "lag_fixed": lag[d]}) for d in demos]); tr = time.time() - tr
            lag_photo = lag_photo or (rnd > 0 and new_lag)
            fit = [x for _, fr in res for x in fr]          # all demos: the split-half test showed noise, not overfit (2026-12-03)
            assert all(np.isfinite(x[0]).all() for x in fit), "non-finite link placements (check the robot config, e.g. gripper range)"   # NaN links drop out of the render silently
            for d, (lg, _) in zip(demos, res):
                lag[d] = lg if new_lag else lag[d]
            cam = cam0.perturbed(p); own = calibrate.contour_pairs(G, cam, fit, 0, "cuda:0", agree=FAST["agree"])[2]   # own masks, agreed contour
            agr = calibrate.agreement_rate(G, cam, fit, "cuda:0", FAST["agree"] or 0.3)          # confidence (step 2 gate)
            if prev is not None and own >= prev[1]:          # the last update is worse on its own masks: keep the previous camera
                hist.append({"round": rnd, "heldout_own_px": own, "agreement": agr, "rejected_previous_update": True, "seconds": time.time() - t2, "px": err(p)})
                print(json.dumps(hist[-1]), flush=True); p = prev[0]; break
            icp_too = rnd == 0 or not FAST["agree"] or hist[-1]["update_px"] > FAST["icp_skip_px"]   # wide capture (coarse geometry)
            tf = time.time(); new, delta = fit_starts(GG, cam, fit, icp_too); tf = time.time() - tf
            q = p.copy(); q[:3] = pin.log3(cam0.R.T @ new.R); q[3:6] = new.t - cam0.t; q[6] = float(np.log(new.K[0, 0] / cam0.K[0, 0])); mv = moved(p, q, fit)
            hist.append({"round": rnd, "heldout_own_px": own, "agreement": agr, "update_px": mv, "new_lag": new_lag, "lags": [lag[d] for d in demos], "t_recon": tr, "job_s": list(job_s), "t_fit": tf, "frames_fit": len(fit), "edge_offset_px": delta,
                         "seconds": time.time() - t2, "px_before": err(p), "px": err(q)})
            print(json.dumps(hist[-1]), flush=True); del res, fit, new; torch.cuda.empty_cache()
            prev = (p, own); p = q
            if mv < FAST["stop_px"]:                          # converged: a sub-pixel update is taken without another round
                break
            good = own <= 2.0 and agr >= 0.25                 # v9f: the report's flag gates, at this round's camera; a small update from
            spare = len(attempts) + 1 < len(starts)      # v9i: with a fallback start left, a stuck flagged round goes to it at once
            if rnd + 1 >= FAST["refine_rounds"] and mv <= FAST["icp_skip_px"] and (good or spare or rnd + 1 >= 2):   # a flagged camera = stuck,
                break                                         # one more round with fresh masks (turn_switch v9e: 2.6 px update at 6.2 px own)
                                                              # F (12-04): past the base rounds, only a coarse update earns another round
        last = hist[-1]; converged = bool(last.get("rejected_previous_update") or last["update_px"] <= FAST["icp_skip_px"])   # else flag
        ho = min(h["heldout_own_px"] for h in hist); ok = ho <= 2.0 and last["agreement"] >= 0.25 and converged   # the report's flag gates
        attempts.append({"p": p.copy(), "hist": hist, "converged": converged, "held_out": ho, "ok": ok})
        print(json.dumps({"attempt": len(attempts) - 1, "ok": ok, "held_out_px": ho, "agreement": last["agreement"], "converged": converged, "px": err(p)}), flush=True)
        if ok:
            break
    best = next((a_ for a_ in attempts if a_["ok"]), min(attempts, key=lambda a_: a_["held_out"]))
    p, hist, converged = best["p"], best["hist"], best["converged"]
    rep["attempts"] = [{k: v for k, v in a_.items() if k != "p"} | {"px": err(a_["p"])} for a_ in attempts]
    for ex in pools.values():
        ex.shutdown(wait=True)
    rep["seconds"]["refine"] = time.time() - t2; rep["seconds"]["total"] = time.time() - T0
    import hashlib
    rep["code"] = {m: hashlib.sha256((Path(__file__).parent / f"{m}.py").read_bytes()).hexdigest()[:12] for m in ("rig_calib", "recon", "calibrate", "segment", "sil_calib", "robot", "mesh")}
    rep["fast"] = {k: v for k, v in FAST.items() if isinstance(v, (int, float, str, bool, type(None)))}
    rep.update(rounds=hist, demos=[list(d) for d in demos], windows=[win(tuple(d)) for d in demos], params7=p.tolist(), final_px=err(p), final_mm=err_mm(p), focal_ratio_truth=(float(np.exp(p[6]) * cam0.K[0, 0] / truth["intrinsics"]["fx"]) if truth else None), converged=converged, held_out_contour_px=min(h["heldout_own_px"] for h in hist))
    (out / "rig_calib.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "calibration.json").write_text(json.dumps({"params7": p.tolist(), "adopted": True, "method": "rig_calib (silhouette + tracks -> contour ICP -> agreed-contour SDF fit)",
                                                       "held_out_contour_px": rep["held_out_contour_px"], "converged": converged}, indent=1))
    print(json.dumps({"final_px": rep["final_px"], "final_mm": rep["final_mm"], "held_out_contour_px": rep["held_out_contour_px"], "seconds": rep["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
