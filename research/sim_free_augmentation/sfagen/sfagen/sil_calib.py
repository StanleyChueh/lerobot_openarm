"""Camera from motion silhouettes (`sfagen calibrate CONFIG --silhouette`): coarse camera for any fixed camera (front, side,
head), no board, no point tracks. Score of a camera = mean IoU, over sampled frames of the dataset's demos, between the
robot arm rendered at the recorded joints and the pixels that differ from the demo's temporal median (what moves).
Camera-independent target, so it can be searched globally: random samples within +-search_deg / +-search_m of the guess
(plus the current calibration.json, e.g. from --tracks), then Nelder-Mead from the best distinct starts. Pose only
(intrinsics trusted). Followed by `--refine` (contour ICP) for the last pixels.
Why (2026-12-03): the point-track cost preferred a camera 77 px off over the true one on move_can_pot (8.06 vs 11.0 px);
this score ranks the true camera first on handover, move_can_pot and place_empty_cup."""
from __future__ import annotations
import json, time
import cv2, numpy as np, torch
from scipy.optimize import minimize
from . import mesh
from .recon import interp_rows


class SilScore:
    def __init__(self, ctx, eps, per_ep=8, device="cuda:0", thr=30):
        rob = ctx.robot; self.G = G = mesh.Geometry(rob, device=device, spacing=0.003); self.dev = device
        lag = ctx.cfg.get("reconstruction", {}).get("lag_default", 0.0); self.data = []
        for e in eps:
            ep = ctx.src.load(e, cams=[ctx.src.body]); F = ep.frames[ctx.src.body]; sp = rob.split(ep.state); n = len(F)
            med = np.median(F[::3], 0).astype(np.int16)
            for j in np.linspace(5, n - 6, per_ep).astype(int):
                fg = cv2.morphologyEx((np.abs(F[j].astype(np.int16) - med).max(2) > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
                ts = np.array([j + lag])
                q = {s: interp_rows(sp[s], ts)[0] for s in rob.arms}; g = {s: float(interp_rows(sp["g" + s][:, None], ts)[0, 0]) for s in rob.arms if "g" + s in sp}
                self.data.append((G.world(G.placements(q, g)), torch.tensor(fg, device=device)))
        self.arm = torch.tensor([s != "B" for s in G.side] + [False], device=device)

    def to(self, device):
        """the same data on another GPU (S5b: focal-grid searches side by side)."""
        c = SilScore.__new__(SilScore); c.dev = device; c.G = mesh.Geometry(self.G.robot, device=device, spacing=0.003)
        c.data = [(W.to(device), fg.to(device)) for W, fg in self.data]; c.arm = self.arm.to(device); return c

    def __call__(self, cam):
        iou = []
        for W, fg in self.data:
            _, lab, _ = mesh.splat(W, self.G.gid, cam, foot=1, dev=self.dev); r = self.arm[lab.clamp(min=0)] & (lab >= 0)
            iou.append(float((r & fg).sum()) / max(1, int((r | fg).sum())))
        return float(np.mean(iou))


def search(score, cs, extra=(), log=print):
    """maximise score(p6) (p6 = rotation vector + translation of the camera guess): random samples within +-search_deg /
    +-search_m, then Nelder-Mead from the best distinct samples and from every `extra` start (e.g. point-track cameras)."""
    t0 = time.time(); deg, m = cs.get("search_deg", 15), cs.get("search_m", 0.15); rng = np.random.default_rng(0)
    cand = [np.zeros(6)] + [np.r_[rng.uniform(-1, 1, 3) * np.radians(deg), rng.uniform(-1, 1, 3) * m] for _ in range(cs.get("sil_samples", 300))]
    sc = np.array([score(p) for p in cand]); order = np.argsort(-sc); starts = []
    for i in order:                                              # best distinct starts (>= 2 deg or 2 cm apart)
        if all(np.linalg.norm(cand[i][:3] - cand[k][:3]) > np.radians(2) or np.linalg.norm(cand[i][3:] - cand[k][3:]) > 0.02 for k in starts):
            starts.append(i)
        if len(starts) == cs.get("sil_starts", 4):
            break
    log(f"silhouette search: guess IoU {sc[0]:.4f}, best sample {sc[order[0]]:.4f} ({len(cand)} cameras, {time.time() - t0:.0f} s)")
    best = None; step = np.r_[[np.radians(1.0)] * 3, [0.01] * 3]; optima = []
    for name, x0 in [(f"sample {i}", cand[i]) for i in starts] + [(f"extra {k}", np.asarray(x, float)[:6]) for k, x in enumerate(extra)]:
        simplex = np.vstack([x0] + [x0 + np.eye(6)[k] * step[k] for k in range(6)])
        r = minimize(lambda x: -score(x), x0, method="Nelder-Mead", options={"initial_simplex": simplex, "maxfev": cs.get("sil_nfev", 200), "xatol": 1e-4, "fatol": 1e-5})
        log(f"  start {name}: IoU {-r.fun:.4f}"); optima.append(r.x)
        if best is None or -r.fun > best[0]:
            best = (-r.fun, r.x, name)
    search.optima = optima   # every local optimum, for callers that re-rank them with a better score (rig_calib screen)
    return best[1], {"guess": float(sc[0]), "fitted": best[0], "start": best[2], "optima": optima}   # optima also here: thread-safe


def run(ctx, device="cuda:0", log=print):
    cs = ctx.cfg.get("calibration", {}); t0 = time.time()
    eps = ctx.src.episode_ids[:cs.get("sil_episodes", 8)]          # every demo of the dataset shares the camera
    S = SilScore(ctx, eps, cs.get("sil_frames_per_episode", 8), device)
    cal = ctx.work / "calibration.json"; extra = [json.loads(cal.read_text())["params7"]] if cal.exists() else []   # e.g. the --tracks result
    p6, iou = search(lambda p: S(ctx.cam0.perturbed(np.r_[p, 0.0])), cs, extra, log); iou.pop("optima")
    rep = {"params7": np.r_[p6, 0.0].tolist(), "adopted": True, "method": "motion silhouette search",
           "silhouette_iou": iou, "episodes": list(map(int, eps)), "frames": len(S.data), "runtime_s": time.time() - t0}
    cal.write_text(json.dumps(rep, indent=1)); log(json.dumps({k: rep[k] for k in ("silhouette_iou", "frames", "runtime_s")}))
    return rep
