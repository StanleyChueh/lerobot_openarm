"""One image per step of stage (b) scene reconstruction, RoboTwin Aloha handover_block source demo 3. Loads the cached
reconstruction + SAM2 masks made with the current mask settings (R14 pilot, recorded camera) from WORK/new (scratch copy);
nothing is segmented or generated. Outputs stage_b/*.png and stage_b/steps.json.
usage: WORK=<scratch dir with new/cfg.yaml> python -I stage_b_steps.py"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent; OUT = H / "stage_b"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(H.parents[2] / "sfagen"))
from sfagen.context import Context      # noqa: E402
from sfagen.recon import Recon          # noqa: E402

ctx = Context(Path(os.environ["WORK"]) / "new/cfg.yaml"); E = 3; dev = "cuda:0"
rec = Recon(ctx, E, dev); F = rec.F; T = rec.T; o = rec.objects[0]; arm = o["arm"]; tg = int(o["grasp_frame"])
BLUE, ORANGE, YELLOW, RED, GREEN = (47, 94, 168), (192, 99, 26), (240, 200, 0), (211, 51, 51), (47, 158, 68)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e8ec"})
R = {"episode": E, "frames": int(T), "grasp_frame": tg, "grasping_arm": arm}


def tag(img, s, y=24):
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 4, cv2.LINE_AA); cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (29, 36, 51), 1, cv2.LINE_AA); return img


def row(ims, name):
    cv2.imwrite(str(OUT / name), cv2.cvtColor(np.hstack([np.pad(i, ((0, 0), (0, 6), (0, 0)), constant_values=255) for i in ims])[:, :-6], cv2.COLOR_RGB2BGR))


def contour(img, m, col, th=2):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, col, th, cv2.LINE_AA)


arm_mask = lambda j: np.any([rec.masks[s][j] > 0 for s in rec.arms], 0)  # noqa: E731

# ---- step 2: video / joint time offset ------------------------------------------------------------------------------------
lag0 = rec.lag; q = np.concatenate([rec.sp[s] for s in rec.arms], 1); speed = np.abs(np.diff(q, axis=0)).max(1)
fast = np.argsort(-speed[5:T - 6])[:16] + 5; lags = np.arange(-4.0, 2.01, 0.25); score = []
for L in lags:
    rec.lag = float(L); rec._video_states()
    score.append(float(np.mean([(rec.robot_sil(j) & arm_mask(j)).sum() / max((rec.robot_sil(j) | arm_mask(j)).sum(), 1) for j in fast])))
jf = int(fast[0]); ims = []
for L, col, lab in ((lag0 - 3, RED, f"offset {lag0 - 3:+.2f} frames (3 frames wrong)"), (lag0, BLUE, f"offset {lag0:+.2f} frames (pipeline)")):
    rec.lag = L; rec._video_states(); im = F[jf].copy(); im[arm_mask(jf)] = (0.6 * im[arm_mask(jf)] + 0.4 * np.array((200, 200, 200))).astype(np.uint8)
    contour(im, rec.robot_sil(jf), col); ims.append(tag(im, lab))
rec.lag = lag0; rec._video_states(); row(ims, "s2_offset_frames.png")
fig, ax = plt.subplots(figsize=(5.2, 2.3)); ax.plot(lags, score, color="#2f5ea8", marker="o", ms=3)
ax.axvline(lag0, color="#c0631a", ls="--", lw=1.2); ax.text(lag0 + 0.1, min(score), f"pipeline: {lag0:+.2f}", color="#c0631a", fontsize=8)
ax.set_xlabel("time offset between video and joints (frames)"); ax.set_ylabel("drawn arm vs arm mask (IoU)"); ax.set_title(f"{len(fast)} fastest-moving frames", loc="left", fontsize=9)
fig.savefig(OUT / "s2_offset_curve.png", dpi=150, bbox_inches="tight"); plt.close(fig)
R["step2"] = {"pipeline_lag": float(lag0), "best_lag_by_mask_iou": float(lags[int(np.argmax(score))]), "iou_at_pipeline": float(np.interp(lag0, lags, score)), "iou_at_0": float(np.interp(0, lags, score)), "frame_shown": jf}

# ---- step 3: robot silhouette with part labels -----------------------------------------------------------------------------
j3 = tg + 30; lab = rec.scene_labels(j3); ng = rec.G.ng; rng = np.random.default_rng(3); pal = rng.integers(40, 230, (ng, 3))
im = F[j3].copy().astype(np.float32); m = (lab >= 0) & (lab < ng); im[m] = 0.35 * im[m] + 0.65 * pal[lab[m]]
im2 = F[j3].copy(); contour(im2, rec.robot_sil(j3), GREEN)
row([tag(F[j3].copy(), f"video frame {j3}"), tag(im.astype(np.uint8), "URDF drawn in: one colour per part"), tag(im2, "outline of the drawn robot")], "s3_silhouette.png")
R["step3"] = {"frame": j3, "parts_visible": int(len(np.unique(lab[m])))}

# ---- steps 4 / 8: clean background ---------------------------------------------------------------------------------------
j4 = tg + 60; row([tag(F[j4].copy(), f"video frame {j4}"), tag(rec.plate.copy(), "clean background (robot + object removed)")], "s4_plate.png")

# ---- step 5: table height --------------------------------------------------------------------------------------------------
im = F[0].copy(); z = float(rec.z_table); cam = rec.cam
for x in np.arange(0.45, 0.96, 0.05):
    P = np.stack([np.full(30, x), np.linspace(-0.35, 0.35, 30), np.full(30, z)], 1); uv, _ = cam.project(P); cv2.polylines(im, [uv.astype(np.int32)], False, (47, 158, 68), 1, cv2.LINE_AA)
for y in np.arange(-0.35, 0.36, 0.05):
    P = np.stack([np.linspace(0.45, 0.95, 30), np.full(30, y), np.full(30, z)], 1); uv, _ = cam.project(P); cv2.polylines(im, [uv.astype(np.int32)], False, (47, 158, 68), 1, cv2.LINE_AA)
row([tag(im, f"table plane at z = {z:.3f} m (5 cm grid)"), tag(F[0].copy(), "video frame 0")], "s5_table.png")
R["step5"] = {"table_z_m": z, "rule": rec.info.get("table", {}).get("rule", "?"), "lowest_arm_z_m": float(ctx.lowest_arm_z)}

# ---- step 6: object = what disappears -> proxy box --------------------------------------------------------------------------
ref, valid = rec._after_ref(tg + 20); r0 = cv2.dilate(rec.robot_sil(0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
fg = ((np.abs(F[0].astype(np.int16) - ref.astype(np.int16)).max(2) > rec.fg_thr) & valid & ~r0)
TG = rec.tcp(arm, tg); uv, _ = cam.project(TG[:3, 3][None]); u0, v0 = uv[0].astype(int)
d = F[0].copy(); d[~fg] = (0.35 * d[~fg] + 0.65 * 255).astype(np.uint8); cv2.circle(d, (u0, v0), 45, RED, 2, cv2.LINE_AA); cv2.drawMarker(d, (u0, v0), RED, cv2.MARKER_CROSS, 14, 2)
bx = F[0].copy(); contour(bx, rec.obj_sil(0, o["table"]), YELLOW, 2)
row([tag(F[0].copy(), "frame 0 (before pickup)"), tag(ref.copy(), "background after pickup"), tag(d, "what disappeared + grasp point"), tag(bx, f"3D box: {' x '.join(f'{100 * v:.0f}' for v in o['dims'])} cm")], "s6_object.png")
R["step6"] = {"box_dims_cm": [round(100 * float(v), 1) for v in o["dims"]], "proxy": o["proxy"], "true_block_cm": "6 x 6 x 20 (RoboTwin handover block, from R12/R17 notes)"}

# ---- step 7: holder timeline -------------------------------------------------------------------------------------------------
seg = o["holder"]; cols = {"table": "#9aa3b2", "L": "#2f5ea8", "R": "#c0631a", "placed": "#2f9e44"}
fig, axs = plt.subplots(2, 1, figsize=(9, 2.6), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.15})
for s, c in (("L", "#2f5ea8"), ("R", "#c0631a")):
    axs[0].plot(np.arange(T), rec.grip_v[s], color=c, lw=1.6, label=f"gripper {s} (1 = open)")
axs[0].legend(frameon=False, fontsize=8, loc="center right"); axs[0].set_ylabel("gripper")
for h, a, b in seg:
    axs[1].barh(0, b - a, left=a, color=cols.get(h, "#999"), height=0.8); axs[1].text((a + b) / 2, 0, {"table": "on table", "placed": "placed"}.get(h, f"in hand {h}"), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
axs[1].set_yticks([]); axs[1].set_xlabel("frame"); axs[1].grid(False)
fig.savefig(OUT / "s7_timeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)
ims = []
for h, a, b in seg:
    j = int(min((a + b) // 2, T - 1)); im = F[j].copy(); contour(im, rec.obj_sil(0, rec.obj_pose(0, j + rec.lag)), YELLOW); ims.append(tag(im, f"frame {j}: " + {"table": "on table", "placed": "placed"}.get(h, f"in hand {h}")))
row(ims, "s7_frames.png"); R["step7"] = {"segments": [[h, int(a), int(b)] for h, a, b in seg]}

# ---- steps 9 / 10: arm and object masks -----------------------------------------------------------------------------------
ims = []
for j in (10, tg, tg + 60, min(T - 20, tg + 140)):
    im = F[j].astype(np.float32); a = arm_mask(j); ob = rec.masks["obj0"][j] > 0
    im[a] = 0.5 * im[a] + 0.5 * np.array(BLUE); im[ob] = 0.4 * im[ob] + 0.6 * np.array(ORANGE); ims.append(tag(im.astype(np.uint8), f"frame {j}"))
row(ims[:2], "s9_masks_a.png"); row(ims[2:], "s9_masks_b.png")
(OUT / "steps.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
