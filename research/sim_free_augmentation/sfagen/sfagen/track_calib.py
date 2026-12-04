"""R16 body-camera calibration from point tracks + the joint trajectory (cf. Kalib, arXiv 2408.10562: track a point on the
robot, take its 3-D position from forward kinematics, solve PnP). Here no reference point is chosen and no learned tracker
is needed: KLT tracks (OpenCV) on everything that moves; for a camera hypothesis, every track is triangulated in the frame of
every moving robot part (its pose per frame is exact from FK of the recorded joints), and the track's cost is the best
part's reprojection error. Wrong cameras cannot explain the tracked image motion with any rigid point on any part, so the
total robust cost is lowest at the right camera. Works when only part of the arm is ever visible and when the arm has no
contrast against the table (no silhouettes are used). `sfagen calibrate CONFIG --tracks` (writes calibration.json)."""
from __future__ import annotations
import json, time
import cv2, numpy as np
from scipy.optimize import least_squares


def tracks(F, step=8, horizon=24, max_pts=300, min_len=8, min_move=4.0):
    """KLT tracks: (frames idx (L,), pixels (L, 2)) lists; forward-backward checked, only tracks that move."""
    G = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in F]; out = []; sc = F.shape[2] / 640
    lk = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for t0 in range(0, len(G) - min_len, step):
        mov = cv2.dilate((cv2.absdiff(G[t0], G[min(t0 + 6, len(G) - 1)]) > 6).astype(np.uint8), np.ones((15, 15), np.uint8))
        p = cv2.goodFeaturesToTrack(G[t0], max_pts, 0.01, max(3, 5 * sc), mask=mov)
        if p is None:
            continue
        P = [p.reshape(-1, 2)]; alive = np.ones(len(P[0]), bool)
        for t in range(t0 + 1, min(t0 + horizon, len(G))):
            a = P[-1].astype(np.float32).reshape(-1, 1, 2)
            b, s1, _ = cv2.calcOpticalFlowPyrLK(G[t - 1], G[t], a, None, **lk)
            c, s2, _ = cv2.calcOpticalFlowPyrLK(G[t], G[t - 1], b, None, **lk)
            alive &= (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((c - a).reshape(-1, 2), axis=1) < 0.7)
            P.append(b.reshape(-1, 2)); alive &= (P[-1][:, 0] > 2) & (P[-1][:, 1] > 2) & (P[-1][:, 0] < F.shape[2] - 3) & (P[-1][:, 1] < F.shape[1] - 3)
            if not alive.any():
                break
        P = np.stack(P, 1)                                                     # (n, L, 2); a track ends where it first dies
        for i in np.flatnonzero(alive):
            if np.linalg.norm(P[i] - P[i, :1], axis=1).max() >= min_move * sc:
                out.append((np.arange(t0, t0 + P.shape[1]), P[i]))
    return out


class TrackCost:
    """per-track best-part cost for a camera (R, t, K): reprojection RMS of the triangulated point + its distance to the part's
    URDF surface (surface_px_per_m px per metre); parts = moving robot geometries (FK per frame)."""

    def __init__(self, ctx, eps, frames=None, max_tracks=1500, reach=0.30, surface_px_per_m=200.0, log=print):
        rob = ctx.robot; self.reach = reach; per_ep = []; rng = np.random.default_rng(0)
        for e in eps:
            S, _ = ctx.src.arrays(e); F = ctx.src.decode(ctx.src.body, e) if frames is None else frames[e]; sp = rob.split(S)
            Ms = []
            for j in range(len(S)):                                            # placements of every geometry, per frame
                rob.fk({s: sp[s][j] for s in rob.arms}, {s: float(sp["g" + s][j]) for s in rob.arms if "g" + s in sp})
                Ms.append(np.stack([M.homogeneous for M in rob.vd.oMg]))
            Ms = np.stack(Ms)                                                  # (T, nG, 4, 4)
            tr = tracks(F); log(f"tracks ep{e}: {len(tr)}"); per_ep.append((Ms, tr))
        # parts that move (> 2 cm) in any episode; one fixed part set so every track sees the same candidates
        mv = np.flatnonzero(np.any([np.linalg.norm(Ms[:, :, :3, 3] - Ms[:1, :, :3, 3], axis=2).max(0) > 0.02 for Ms, _ in per_ep], 0))
        self.parts = mv; ref = [(k, i) for k, (_, tr) in enumerate(per_ep) for i in range(len(tr))]
        if len(ref) > max_tracks:                                              # subsample before copying part poses (memory)
            ref = [ref[i] for i in np.sort(rng.choice(len(ref), max_tracks, replace=False))]
        rows = [(per_ep[k][0][per_ep[k][1][i][0]][:, mv], per_ep[k][1][i][1]) for k, i in ref]
        L = max(len(uv) for _, uv in rows); nP = rows[0][0].shape[1]; N = len(rows)
        self.M = np.zeros((N, L, nP, 4, 4)); self.U = np.zeros((N, L, 2)); self.w = np.zeros((N, L))
        for i, (M, uv) in enumerate(rows):
            self.M[i, :len(uv)] = M; self.U[i, :len(uv)] = uv; self.w[i, :len(uv)] = 1
        self.M[self.w == 0] = np.eye(4)
        self.n = N
        # a tracked point must lie on the robot surface: per moving part, a KD-tree of its URDF mesh points (part frame)
        from scipy.spatial import cKDTree
        from .mesh import read_mesh, sample_mesh
        gs = rob.vis.geometryObjects; rng = np.random.default_rng(0)
        self.trees = [cKDTree(sample_mesh(read_mesh(gs[i].meshPath) * gs[i].meshScale, 0.004, rng)) for i in map(int, self.parts)]
        self.px_per_m = surface_px_per_m * ctx.cam0.W / 640

    def residuals(self, R, t, K):
        """(N,) RMS px of each track under its best part; a part is admissible only if the point lies within `reach` m."""
        E = np.r_[np.c_[R.T, -R.T @ t], [[0, 0, 0, 1]]]                       # world -> camera
        Pm = np.swapaxes(K @ E[:3] @ self.M, 1, 2)                              # (N, nP, L, 3, 4) projection per frame (speed: BLAS matmul)
        u = (self.U[:, None, :, 0] - K[0, 2]) / K[0, 0]; v = (self.U[:, None, :, 1] - K[1, 2]) / K[1, 1]
        Kn = np.diag([1 / K[0, 0], 1 / K[1, 1], 1.0]); Kn[0, 2] = -K[0, 2] / K[0, 0]; Kn[1, 2] = -K[1, 2] / K[1, 1]
        Pn = Kn @ Pm; w = self.w[:, None, :, None]
        A = np.concatenate([(u[..., None] * Pn[..., 2, :] - Pn[..., 0, :]) * w, (v[..., None] * Pn[..., 2, :] - Pn[..., 1, :]) * w], 2)
        X = np.linalg.eigh(np.swapaxes(A, -1, -2) @ A)[1][..., :, 0]   # null vector of A = smallest eigenvector of A^T A (speed; was SVD)
        X = X / np.where(np.abs(X[..., 3:]) < 1e-9, 1e-9, X[..., 3:])          # (N, nP, 4) point in part frame
        pr = np.einsum("nplim,npm->npli", Pm, X); z = pr[..., 2]
        uv = pr[..., :2] / np.where(np.abs(z) < 1e-6, 1e-6, z)[..., None]
        e = np.linalg.norm(uv - self.U[:, None], axis=-1); ok = ((z > 0.05) | (self.w[:, None] == 0)).all(2)
        rms = np.sqrt((e ** 2 * self.w[:, None]).sum(2) / self.w.sum(1)[:, None])
        d = np.stack([self.trees[k].query(X[:, k, :3], distance_upper_bound=self.reach)[0] for k in range(len(self.trees))], 1)
        rms = np.where(ok & np.isfinite(d), rms + self.px_per_m * np.where(np.isfinite(d), d, 0), 1e3)   # + off-surface distance
        return rms.min(1)


def _cam(cam0, p):
    c = cam0.perturbed(p); return c.R, c.t, c.K


def run(ctx, device=None, log=print):
    cs = ctx.cfg.get("calibration", {}); t0 = time.time(); fit_f = cs.get("intrinsics", "keep") == "fit"
    eps = ctx.episodes()[:cs.get("track_episodes", 6)]
    C = TrackCost(ctx, eps, max_tracks=cs.get("track_max", 1500), log=log); sc = ctx.cam0.W / 640; cap = 20 * sc
    cost = lambda p: float(np.minimum(C.residuals(*_cam(ctx.cam0, p)), cap).mean())  # noqa: E731
    deg, m = cs.get("search_deg", 15), cs.get("search_m", 0.15); rng = np.random.default_rng(0)
    cand = [np.zeros(7)] + [np.r_[rng.uniform(-1, 1, 3) * np.radians(deg), rng.uniform(-1, 1, 3) * m, rng.uniform(-0.1, 0.1) * fit_f]
                            for _ in range(cs.get("track_samples", 300))]
    scored = sorted((cost(p), i) for i, p in enumerate(cand)); log(f"track search: guess {cost(cand[0]):.2f} px, best {scored[0][0]:.2f} px")
    best = None
    for _, i in scored[:cs.get("track_starts", 5)]:                            # local robust fit from the best starts
        n = 7 if fit_f else 6
        r = least_squares(lambda x: np.minimum(C.residuals(*_cam(ctx.cam0, np.r_[x, np.zeros(7 - n)])), cap), cand[i][:n],
                          loss="soft_l1", f_scale=2 * sc, x_scale=np.r_[[0.01] * 6, 0.01][:n], max_nfev=cs.get("track_nfev", 200))
        p = np.r_[r.x, np.zeros(7 - n)]; c = cost(p); log(f"  start {i}: {c:.2f} px")
        if best is None or c < best[0]:
            best = (c, p)
    res = C.residuals(*_cam(ctx.cam0, best[1]))
    rep = {"params7": best[1].tolist(), "adopted": True, "method": "point tracks + joint trajectory (R16)",
           "track_cost_px": {"initial": cost(np.zeros(7)), "fitted": best[0]}, "tracks": C.n, "tracks_under_2px": float((res < 2 * sc).mean()),
           "episodes": eps, "runtime_s": time.time() - t0}
    (ctx.work / "calibration.json").write_text(json.dumps(rep, indent=1)); log(json.dumps({k: rep[k] for k in ("track_cost_px", "tracks", "tracks_under_2px")}))
    return rep
