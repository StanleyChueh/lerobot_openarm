"""Images for 'when the arm is not in the camera view' (method.html). One episode, no generation:
RoboTwin Franka place_empty_cup ep2, camera = R16 tracks+refine (0.95 px), reconstruction and SAM2 masks loaded from the
R16 tracks run's cache (copied into WORK, so no existing run directory is written). Outputs method/vis_*.{png,pdf}, vis.json.
  vis_strip     4 frames: URDF projection (green outline), SAM2 arm mask (blue), object mask (orange); off-image gripper arrow
  vis_counts    per frame: arm pixels predicted by the URDF vs pixels in the SAM2 arm mask
  vis_render    pose transfer exactly as `sfagen bench`: real frame t re-rendered from real frame j where the arm is OUT of view
                (never borrowing within t +- 5), with the provenance of every pixel
usage: WORK=<dir with cfg.yaml> python -I method_visibility.py"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent; OUT = H / "method"; sys.path.insert(0, str(H.parents[2] / "sfagen"))
from sfagen.context import Context      # noqa: E402
from sfagen.recon import Recon          # noqa: E402
from sfagen.render import Renderer      # noqa: E402

BLUE, ORANGE, GRAY, INK, MUTED = "#2f5ea8", "#c0631a", "#9aa3b2", "#1d2433", "#5b6475"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e8ec",
                     "axes.axisbelow": True, "lines.linewidth": 2, "pdf.fonttype": 42})
ctx = Context(Path(os.environ["WORK"]) / "cfg.yaml"); E = 2
rec = Recon(ctx, E, "cuda:0"); T, W, Hh = rec.T, rec.W, rec.H; side = "L"
model = np.array([int((rec.robot_sil(j, sides=True) == side).sum()) for j in range(T)])
mask = rec.masks[side].reshape(T, -1).sum(1).astype(int); other = rec.masks["R"].reshape(T, -1).sum(1).astype(int)
uv_tcp = np.array([rec.cam.project(rec.tcp(side, j + rec.lag)[:3, 3][None])[0][0] for j in range(T)])
inside = (uv_tcp[:, 0] >= 0) & (uv_tcp[:, 0] < W) & (uv_tcp[:, 1] >= 0) & (uv_tcp[:, 1] < Hh)
out_frames = np.flatnonzero((model < 50) & (np.arange(T) > 2)); j_out = int(out_frames[len(out_frames) // 2])
vis_frames = np.flatnonzero(model > 0.5 * model.max()); j_vis = int(vis_frames[len(vis_frames) // 3])
j_enter = int(np.flatnonzero((model > 300) & (np.arange(T) > j_out))[0]); tg = int(rec.ev[side]["closes"][0])
frames = sorted({0, j_out, j_enter, j_vis})
print("frames", frames, "grasp", tg, "out-of-view frames", out_frames.min(), out_frames.max())


def overlay(j):
    img = rec.F[j].copy().astype(np.float32); m = rec.masks[side][j] > 0; o = rec.masks["obj0"][j] > 0
    img[m] = 0.55 * img[m] + 0.45 * np.array([47, 94, 168]); img[o] = 0.55 * img[o] + 0.45 * np.array([192, 99, 26])
    img = img.astype(np.uint8); sil = (rec.robot_sil(j, sides=True) == side).astype(np.uint8)
    cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, (40, 170, 60), 1)
    return img


fig, axs = plt.subplots(1, len(frames), figsize=(7.0, 1.55), gridspec_kw={"wspace": 0.04})
for ax, j in zip(axs, frames):
    ax.imshow(overlay(j)); ax.set_axis_off()
    tag = "arm out of view" if j == j_out else ("arm enters" if j == j_enter else ("arm in view" if j == j_vis else "frame 0"))
    ax.set_title(f"t = {j}: {tag}", fontsize=7, color=INK)
    if not inside[j]:                                   # gripper projects outside the image: arrow from the border toward it
        u, v = uv_tcp[j]; cu, cv_ = np.clip(u, 8, W - 9), np.clip(v, 8, Hh - 9); d = np.array([u - cu, v - cv_]); d = d / (np.linalg.norm(d) + 1e-9)
        ax.annotate("", xy=(cu + 6 * d[0], cv_ + 6 * d[1]), xytext=(cu - 40 * d[0], cv_ - 40 * d[1]), arrowprops=dict(arrowstyle="-|>", color="#d33", lw=1.5))
        ax.text(cu - 40 * d[0] + 4, cv_ - 40 * d[1] - 26, f"gripper {np.linalg.norm([u - cu, v - cv_]):.0f} px\noutside image", color="#d33", fontsize=6, ha="left")
fig.savefig(OUT / "vis_strip.pdf", bbox_inches="tight"); fig.savefig(OUT / "vis_strip.png", dpi=300, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 1.6))
ax.plot(np.arange(T), model, color=BLUE, label="arm pixels from URDF + joints")
ax.plot(np.arange(T), mask, color=ORANGE, lw=1.5, label="SAM2 arm mask pixels")
ax.axvspan(out_frames.min(), out_frames.max(), color=GRAY, alpha=0.18, lw=0); ax.text((out_frames.min() + out_frames.max()) / 2, model.max() * 0.85, "out of\nview", ha="center", fontsize=6.5, color=INK)
ax.axvline(tg, color=MUTED, lw=0.8, ls=":"); ax.text(tg + 1, model.max() * 0.05, "grasp", fontsize=6.5, color=INK)
ax.set_xlabel("frame $t$ (Franka place_empty_cup, ep 2)"); ax.set_ylabel("left-arm pixels"); ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
fig.savefig(OUT / "vis_counts.pdf", bbox_inches="tight"); fig.savefig(OUT / "vis_counts.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# pose transfer from the out-of-view frame (same call as sfagen bench)
rend = Renderer(rec, "cuda:0", {**ctx.cfg.get("render", {}), "robot_texture": True}); t = j_vis
q = {s: rec.gv[s][t] for s in rec.arms}; g = {s: float(rec.grip_v[s][t]) for s in rec.grip_v}
img, info = rend.render(j_out, q, g, [rec.obj_pose(k, t + rec.lag) for k in range(len(rec.objects))], exclude=(t - 5, t + 5))
prov = rend.last_prov; tm = (rec.robot_sil(t, sides=True) == side)
med = np.median(rec.F[::3], 0); fg = lambda j: (np.abs(rec.F[j].astype(np.int16) - med.astype(np.int16)).max(2) > 30)  # noqa: E731
m = cv2.dilate((fg(j_out) | fg(t)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
psnr = lambda a: float(10 * np.log10(255 ** 2 / max(((a.astype(float) - rec.F[t]) ** 2)[m].mean(), 1e-6)))  # noqa: E731
NAMES = {2: "warped", 3: "borrowed (other frames)", 6: "arm colour bank", 4: "part fill", 5: "inpainted", 1: "background plate"}
COLS = {2: (47, 94, 168), 3: (42, 157, 143), 6: (192, 99, 26), 4: (130, 90, 170), 5: (211, 51, 51), 1: (154, 163, 178)}
pv = img.copy().astype(np.float32)
for k, c in COLS.items():
    pv[prov == k] = 0.35 * pv[prov == k] + 0.65 * np.array(c)
share = {NAMES[k]: float(((prov == k) & tm).sum() / max(tm.sum(), 1)) for k in NAMES}
share["unfilled / not arm"] = 1 - sum(share.values())
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.7), gridspec_kw={"wspace": 0.04})
for ax, im, ti in zip(axs, [rec.F[j_out], img, rec.F[t], pv.astype(np.uint8)],
                      [f"source t={j_out} (arm out of view)", f"rendered to t={t} pose", f"real t={t} (truth)", "pixel source"]):
    ax.imshow(im); ax.set_axis_off(); ax.set_title(ti, fontsize=6.8, color=INK)
hs = [plt.Rectangle((0, 0), 1, 1, color=np.array(COLS[k]) / 255) for k in (2, 3, 6, 5, 1)]
fig.legend(hs, [NAMES[k] for k in (2, 3, 6, 5, 1)], loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.08))
fig.savefig(OUT / "vis_render.pdf", bbox_inches="tight"); fig.savefig(OUT / "vis_render.png", dpi=300, bbox_inches="tight"); plt.close(fig)
res = {"episode": E, "frames": frames, "out_of_view_frames": [int(out_frames.min()), int(out_frames.max())], "grasp_frame": tg,
       "right_arm_mask_px_max": int(other.max()), "frame0_mask_px": int(mask[0]), "frame0_model_px": int(model[0]), "transfer": {"source": j_out, "target": t, "exclude": [t - 5, t + 5], "psnr_db": psnr(img),
       "copy_psnr_db": psnr(rec.F[j_out]), "target_arm_px": int(tm.sum()), "arm_pixel_source_share": share, "render_info": {k: v for k, v in info.items() if isinstance(v, (int, float))}},
       "camera": "R16 tracks + contour refine (calibration.json of artifacts/simbench_runs/r16_tracks/franka_place_empty_cup)",
       "cache": "recon_ep2.npz + sam2_none_obj_select_armselect_ep2.npz copied from r16_tracks/franka_place_empty_cup/cache_table"}
(OUT / "vis.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res["transfer"], indent=1))
