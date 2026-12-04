"""Media for 'how the camera is found' (current_pipeline.html#camera). RoboTwin Franka place_empty_cup, episode 2; the
recorded simulator camera (results/r13/franka_camera_truth.json) is used ONLY to score, never to fit. Reconstruction and
SAM2 masks come from the R16 tracks run's cache, copied into WORK (no run directory is written). Outputs camera/*.
  cams.png        four candidate cameras: their robot outline vs the recorded camera's outline, with error in px
  track_paths.png three real point tracks: observed path vs the best rigid robot point re-projected by a wrong / the found camera
  track_cdf.png   per-track error for every candidate camera (all tracks of the episode)
  sweep.png       move the true camera back while zooming in: silhouette IoU barely changes, track cost rises
  icp.gif/.mp4    contour ICP from the tracks camera: outline pixels paired with mask edges, tau 40 -> 3 px
  camera.json     every number on the page
usage: WORK=<dir with cfg.yaml> python -I camera_explainer.py"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent; OUT = H / "camera"; OUT.mkdir(exist_ok=True); WT = H.parents[4]
sys.path.insert(0, str(H.parents[2] / "sfagen"))
from sfagen.context import Context                     # noqa: E402
from sfagen.camera import Camera                       # noqa: E402
from sfagen.recon import Recon                         # noqa: E402
from sfagen import calibrate, track_calib, mesh        # noqa: E402
from scipy.spatial.transform import Rotation as Rot    # noqa: E402

BLUE, ORANGE, GRAY, INK, MUTED, GREEN, RED = "#2f5ea8", "#c0631a", "#9aa3b2", "#1d2433", "#5b6475", "#2f9e44", "#d33333"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e8ec",
                     "axes.axisbelow": True, "lines.linewidth": 2})
ctx = Context(Path(os.environ["WORK"]) / "cfg.yaml"); E = 2; dev = "cuda:0"
tj = json.loads((H.parent / "r13/franka_camera_truth.json").read_text())
TRUTH = Camera({"intrinsics": tj["intrinsics"], "extrinsics": tj})
p7 = lambda f: json.loads((WT / f).read_text())["params7"]  # noqa: E731
CAMS = {"guess (config, 8 cm / 8° off)": ctx.cam0,
        "old: silhouette search": ctx.cam0.perturbed(p7("artifacts/simbench_runs/r15_refine/franka_place_empty_cup/calibration_search.json")),
        "new step 1: point tracks": ctx.cam0.perturbed(p7("artifacts/simbench_runs/r16_tracks/franka_place_empty_cup/calibration_tracks.json")),
        "new step 2: + contour ICP": ctx.cam}
COL = dict(zip(CAMS, [GRAY, RED, ORANGE, BLUE]))
grid = np.stack(np.meshgrid(np.linspace(0.45, 0.95, 11), np.linspace(-0.35, 0.35, 15), np.linspace(0.74, 0.90, 3)), -1).reshape(-1, 3)
ut, _ = TRUTH.project(grid); vis = (ut[:, 0] >= 0) & (ut[:, 0] < TRUTH.W) & (ut[:, 1] >= 0) & (ut[:, 1] < TRUTH.H)


def err(c):     # same metric as R16: median reprojection difference over table-height points visible in the true camera
    u, _ = c.project(grid)
    return {"px": float(np.median(np.linalg.norm(u - ut, axis=1)[vis])), "cm": float(100 * np.linalg.norm(c.t - TRUTH.t)),
            "deg": float(np.degrees(Rot.from_matrix(c.R.T @ TRUTH.R).magnitude())), "zoom": float(c.K[0, 0] / TRUTH.K[0, 0])}


R = {"cameras": {k: err(c) for k, c in CAMS.items()}}; print(json.dumps(R, indent=1))
rec = Recon(ctx, E, dev); F = rec.F; S = 3                                         # upscale for display


def outline(img, cam, j, color, th=2):
    keep = rec.cam; rec.cam = cam; sil = rec.robot_sil(j).astype(np.uint8); rec.cam = keep
    sil = cv2.resize(sil, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, color, th)
    return img


hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))  # noqa: E731
J = 89
fig, axs = plt.subplots(1, 4, figsize=(11, 2.4), gridspec_kw={"wspace": 0.03})
for ax, (k, c) in zip(axs, CAMS.items()):
    im = cv2.resize(F[J], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    outline(im, TRUTH, J, hexrgb(GREEN), 3); outline(im, c, J, hexrgb(COL[k]), 3)
    ax.imshow(im); ax.set_axis_off(); e = R["cameras"][k]
    ax.set_title(f"{k}\n{e['px']:.1f} px off · {e['cm']:.1f} cm · {e['deg']:.1f}°", fontsize=8, color=INK)
fig.savefig(OUT / "cams.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---- point tracks: observed vs the best rigid robot point, re-projected by a camera ----------------------------------------
C = track_calib.TrackCost(ctx, [E], max_tracks=1500, log=lambda *a: None)
trs = track_calib.tracks(F); T0 = np.array([tr[0][0] for tr in trs]) if len(trs) == C.n else None   # same order when not subsampled


def predict(cam):
    """TrackCost.residuals, but also returning the best part's predicted pixel path (same math)."""
    Rm, t, K = cam.R, cam.t, cam.K
    Ex = np.r_[np.c_[Rm.T, -Rm.T @ t], [[0, 0, 0, 1]]]
    Pm = np.einsum("ij,jk,nlpkm->nplim", K, Ex[:3], C.M)
    u = (C.U[:, None, :, 0] - K[0, 2]) / K[0, 0]; v = (C.U[:, None, :, 1] - K[1, 2]) / K[1, 1]
    Kn = np.diag([1 / K[0, 0], 1 / K[1, 1], 1.0]); Kn[0, 2] = -K[0, 2] / K[0, 0]; Kn[1, 2] = -K[1, 2] / K[1, 1]
    Pn = np.einsum("ij,npljm->nplim", Kn, Pm); w = C.w[:, None, :, None]
    A = np.concatenate([(u[..., None] * Pn[..., 2, :] - Pn[..., 0, :]) * w, (v[..., None] * Pn[..., 2, :] - Pn[..., 1, :]) * w], 2)
    X = np.linalg.svd(A)[2][..., -1, :]; X = X / np.where(np.abs(X[..., 3:]) < 1e-9, 1e-9, X[..., 3:])
    pr = np.einsum("nplim,npm->npli", Pm, X); z = pr[..., 2]; uv = pr[..., :2] / np.where(np.abs(z) < 1e-6, 1e-6, z)[..., None]
    rms = C.residuals(Rm, t, K); e = np.linalg.norm(uv - C.U[:, None], axis=-1)
    best = np.argmin(np.sqrt((e ** 2 * C.w[:, None]).sum(2) / C.w.sum(1)[:, None]), 1)       # display: best-reprojecting part
    return rms, uv[np.arange(len(uv)), best]


pred = {k: predict(c) for k, c in list(CAMS.items()) + [("recorded camera (truth)", TRUTH)]}
R["tracks"] = {"n": int(C.n), "cost_px": {k: float(np.minimum(r, 20).mean()) for k, (r, _) in pred.items()},
               "under_2px": {k: float((r < 2).mean()) for k, (r, _) in pred.items()}}
WRONG = "guess (config, 8 cm / 8° off)"; lens = C.w.sum(1); span = np.array([np.ptp(C.U[i, :int(lens[i])], 0).max() for i in range(C.n)])
good = np.flatnonzero((pred["new step 2: + contour ICP"][0] < 2.0) & (pred[WRONG][0] > 4) & (lens >= 10) & (span > 12))
pick = []
for i in good[np.argsort(-span[good])]:                                  # three tracks from different moments of the episode
    if T0 is None or all(abs(int(T0[i]) - int(T0[j])) >= 12 for j in pick):
        pick.append(int(i))
    if len(pick) == 3:
        break
fig, axs = plt.subplots(1, len(pick), figsize=(3.7 * len(pick), 3.4), gridspec_kw={"wspace": 0.05}, squeeze=False); axs = axs[0]
for ax, i in zip(axs, pick):
    L = int(lens[i]); f0 = int(T0[i]) if T0 is not None else len(F) // 2
    pts = np.vstack([C.U[i, :L], pred[WRONG][1][i, :L], pred["new step 2: + contour ICP"][1][i, :L]])
    x0, y0 = np.maximum(pts.min(0) - 25, 0); x1, y1 = np.minimum(pts.max(0) + 25, [F.shape[2] - 1, F.shape[1] - 1])
    ax.imshow(F[f0 + L // 2])
    for k, col, lab in ((WRONG, RED, "wrong camera"), ("new step 2: + contour ICP", BLUE, "found camera")):
        p = pred[k][1][i, :L]; ax.plot(p[:, 0], p[:, 1], color=col, lw=2.2, marker="o", ms=2.5, label=f"{lab}: best rigid point, {pred[k][0][i]:.1f} px off")
    ax.plot(C.U[i, :L, 0], C.U[i, :L, 1], color="white", lw=4); ax.plot(C.U[i, :L, 0], C.U[i, :L, 1], color=INK, lw=1.6, ls="--", label="tracked in the video")
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_axis_off(); ax.legend(fontsize=6.6, loc="lower left", framealpha=0.9)
    ax.set_title(f"track {i}: {L} frames from t = {f0}", fontsize=8, color=INK)
fig.savefig(OUT / "track_paths.png", dpi=160, bbox_inches="tight"); plt.close(fig)
R["track_examples"] = [int(i) for i in pick]

fig, ax = plt.subplots(figsize=(5.2, 2.6))
for k, (r, _) in pred.items():
    x = np.sort(np.minimum(r, 20)); ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=COL.get(k, GREEN), lw=1.8 if k in COL else 2.6,
                                            ls="-" if k in COL else ":", label=f"{k}: {R['tracks']['cost_px'][k]:.2f} px")
ax.set_xlabel("track error (px, capped at 20)"); ax.set_ylabel("fraction of tracks"); ax.legend(fontsize=6.5, frameon=False, loc="lower right")
fig.savefig(OUT / "track_cdf.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---- the zoom / distance trap: move the true camera back along its axis and zoom in so the table looks the same ----------
G = mesh.Geometry(ctx.robot, device=dev, spacing=0.003)
ctx.cfg.setdefault("calibration", {})["frame_select"] = "visible"; fr = calibrate.load_frames(ctx, max_eps=1, per_ep=14, device=dev)
ax_ = TRUTH.R[:, 2]; Z0 = (0.75 - TRUTH.t[2]) / ax_[2]
ds = np.linspace(-0.30, 0.30, 13); sw = {"d_m": ds.tolist(), "iou": [], "track_px": [], "err_px": []}
for d in ds:
    c = TRUTH.copy(); c.t = TRUTH.t - d * ax_; s = (Z0 + d) / Z0; c.K[0, 0] *= s; c.K[1, 1] *= s
    sw["iou"].append(float(calibrate.ious(ctx, G, c, fr, dev).mean())); sw["track_px"].append(float(np.minimum(C.residuals(c.R, c.t, c.K), 20).mean()))
    sw["err_px"].append(err(c)["px"])
R["sweep"] = sw
fig, axs = plt.subplots(1, 2, figsize=(9, 2.5), gridspec_kw={"wspace": 0.3})
x = 100 * ds
axs[0].plot(x, sw["iou"], color=RED, marker="o", ms=3); axs[0].set_ylabel("silhouette IoU (higher = better)")
axs[0].set_title("Old score: outline overlap", loc="left", fontsize=8.5)
axs[1].plot(x, sw["track_px"], color=BLUE, marker="o", ms=3); axs[1].set_ylabel("track error (px, lower = better)")
axs[1].set_title("New score: point tracks", loc="left", fontsize=8.5)
for a in axs:
    a.axvline(0, color=GREEN, lw=1, ls=":"); a.set_xlabel("camera moved back (cm), zoom adjusted to match")
axs[0].text(0.5, 0.04, "true camera at 0", transform=axs[0].get_xaxis_transform(), color=INK, fontsize=7)
fig.savefig(OUT / "sweep.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# ---- contour ICP, animated (same loop as calibrate.contour_icp, plus snapshots) -------------------------------------------
frames = calibrate.contour_frames(rec); js = [j for j in range(3, rec.T - 3, 4) if np.any([rec.masks[s][j] > 0 for s in rec.arms], 0).sum() >= 400 * (rec.W / 640) ** 2]
assert len(js) == len(frames); k_show = int(np.argmin(np.abs(np.array(js) - J))); jd = js[k_show]
cam = CAMS["new step 1: point tracks"].copy(); snaps = []; tmp = Path(tempfile.mkdtemp()); n = 0
edge = rec.masks["L"][jd] > 0; edge = edge & ~(cv2.erode(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
for tau in (40, 30, 20, 15, 10, 7, 5, 3):
    for it in range(3):
        X, U, _ = calibrate.contour_pairs(G, cam, [frames[k_show]], tau, dev); Pp, _ = cam.project(X)
        mean_all = calibrate.contour_pairs(G, cam, frames, 0, dev)[2]; e = err(cam)
        im = cv2.resize(F[jd], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC); im[cv2.resize(edge.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0] = (255, 215, 0)
        for a, b in zip(Pp[::3], U[::3]):
            cv2.line(im, tuple(int(v) for v in a * S), tuple(int(v) for v in b * S), (211, 51, 51), 1, cv2.LINE_AA)
        outline(im, cam, jd, hexrgb(BLUE), 2)
        bar = np.full((70, im.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"search radius tau = {tau} px   step {it + 1}/3", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (29, 36, 51), 2, cv2.LINE_AA)
        cv2.putText(bar, f"outline-to-edge distance {mean_all:.2f} px   true error {e['px']:.2f} px", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (47, 94, 168), 2, cv2.LINE_AA)
        fr_img = np.vstack([bar, im]); cv2.imwrite(str(tmp / f"f{n:03d}.png"), cv2.cvtColor(fr_img, cv2.COLOR_RGB2BGR)); n += 1
        snaps.append({"tau": tau, "iter": it, "pairs_shown_frame": int(len(X)), "contour_px_all": float(mean_all), "true_err_px": e["px"]})
        Xa, Ua, _ = calibrate.contour_pairs(G, cam, frames, tau, dev)
        if len(Xa) < 50:
            break
        rv, _ = cv2.Rodrigues(cam.R.T); tv = (-cam.R.T @ cam.t).reshape(3, 1)
        _, rv, tv = cv2.solvePnP(Xa, Ua, cam.K, None, rv.copy(), tv.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        Rc, _ = cv2.Rodrigues(rv); cam.R = Rc.T; cam.t = (-Rc.T @ tv).ravel()
R["icp"] = {"display_frame": int(jd), "start": "point-tracks camera", "steps": snaps, "end": err(cam)}
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "2", "-i", str(tmp / "f%03d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(OUT / "icp.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "2", "-i", str(tmp / "f%03d.png"), "-vf", "scale=600:-1:flags=lanczos", str(OUT / "icp.gif")], check=True)
shutil.copy(tmp / "f000.png", OUT / "icp_first.png"); shutil.copy(tmp / f"f{n - 1:03d}.png", OUT / "icp_last.png"); shutil.rmtree(tmp)
(OUT / "camera.json").write_text(json.dumps(R, indent=1)); print(json.dumps({k: R[k] for k in ("tracks", "icp")}, indent=1)[:3000])

# ---- ICP steps chart (one episode, no held-out stop) -----------------------------------------------------------------------
st = R["icp"]["steps"]; x = np.arange(len(st))
fig, axs = plt.subplots(1, 2, figsize=(9, 2.4), gridspec_kw={"wspace": 0.3})
axs[0].plot(x, [s["contour_px_all"] for s in st], color=BLUE, marker="o", ms=3); axs[0].set_ylabel("outline-to-mask-edge (px)")
axs[0].set_title("What ICP minimises (this episode)", loc="left", fontsize=8.5)
axs[1].plot(x, [s["true_err_px"] for s in st], color=ORANGE, marker="o", ms=3); axs[1].set_ylabel("error vs recorded camera (px)")
axs[1].set_title("True camera error (scoring only)", loc="left", fontsize=8.5)
best = int(np.argmin([s["true_err_px"] for s in st])); axs[1].annotate(f"{st[best]['true_err_px']:.2f} px", (best, st[best]["true_err_px"]), (best + 2, st[best]["true_err_px"] + 1.2), fontsize=7, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
for a in axs:
    a.set_xticks(x[::3], [f"τ={s['tau']}" for s in st][::3], fontsize=7); a.set_xlabel("ICP step (3 per search radius τ)")
fig.savefig(OUT / "icp_steps.png", dpi=160, bbox_inches="tight"); plt.close(fig)
