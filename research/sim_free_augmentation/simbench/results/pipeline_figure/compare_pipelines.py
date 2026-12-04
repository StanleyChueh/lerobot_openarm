"""Side-by-side: previous pipeline (R12, what the v01 figure describes) vs current pipeline, same demo
(RoboTwin Aloha handover_block, source episode 3). Loads caches only (no SAM2, no generation), from scratch copies:
  WORK/old  = R12 config + R12 camera (outline-overlap search) + R12 masks (SAM2 outline prompts, object = changed pixels in box)
  WORK/new  = current mask settings (SAM2 prompts checked per link, object = own SAM2 track), cached by the R14 pilot with the
              simulator's recorded camera
  WORK/rig  = the R16 shared Aloha camera (one per rig), used to draw the current outline
The recorded camera is drawn only as a thin green reference. Outputs compare/*.mp4, *.png, compare.json."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent; OUT = H / "compare"; OUT.mkdir(exist_ok=True); W0 = Path(os.environ["WORK"])
sys.path.insert(0, str(H.parents[2] / "sfagen"))
from sfagen.context import Context      # noqa: E402
from sfagen.recon import Recon          # noqa: E402

E = 3; dev = "cuda:0"
co, cn, cr = Context(W0 / "old/cfg.yaml"), Context(W0 / "new/cfg.yaml"), Context(W0 / "rig/cfg.yaml")
ro, rn = Recon(co, E, dev), Recon(cn, E, dev)
CAM_OLD, CAM_NEW, TRUTH = co.cam, cr.cam, cn.cam0                   # new config has no calibration file -> recorded camera
grid = np.stack(np.meshgrid(np.linspace(0.45, 0.95, 11), np.linspace(-0.35, 0.35, 15), np.linspace(0.74, 0.90, 3)), -1).reshape(-1, 3)
ut, _ = TRUTH.project(grid); vis = (ut[:, 0] >= 0) & (ut[:, 0] < TRUTH.W) & (ut[:, 1] >= 0) & (ut[:, 1] < TRUTH.H)
px = lambda c: float(np.median(np.linalg.norm(c.project(grid)[0] - ut, axis=1)[vis]))  # noqa: E731
R = {"episode": E, "camera_error_px": {"previous": px(CAM_OLD), "current": px(CAM_NEW)}}
T = min(ro.T, rn.T); F = rn.F; tg = int(rn.ev["L"]["closes"][0])
BLUE, ORANGE, RED, GREEN, YELLOW = (47, 94, 168), (192, 99, 26), (211, 51, 51), (47, 158, 68), (240, 200, 0)


def sil(cam, j):
    keep = rn.cam; rn.cam = cam; s = rn.robot_sil(j).astype(np.uint8); rn.cam = keep; return s


def contour(img, m, col, th):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, col, th, cv2.LINE_AA)


def header(img, title, sub, col):
    bar = np.full((62, img.shape[1], 3), 255, np.uint8); cv2.rectangle(bar, (0, 0), (img.shape[1], 5), col, -1)
    cv2.putText(bar, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (29, 36, 51), 2, cv2.LINE_AA)
    cv2.putText(bar, sub, (10, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (91, 100, 117), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def cam_panel(j, cam, col, title, sub):
    im = F[j].copy(); contour(im, sil(TRUTH, j), GREEN, 1); contour(im, sil(cam, j), col, 2)
    return header(im, title, sub, col)


def seg_panel(rec, j, title, sub, col):
    im = rec.F[j].astype(np.float32)
    arm = np.any([rec.masks[s][j] > 0 for s in rec.arms], 0); ob = rec.masks["obj0"][j] > 0
    im[arm] = 0.5 * im[arm] + 0.5 * np.array(BLUE); im[ob] = 0.4 * im[ob] + 0.6 * np.array(ORANGE); im = im.astype(np.uint8)
    contour(im, rec.obj_sil(0, rec.obj_pose(0, j + rec.lag)), YELLOW, 2)
    cv2.putText(im, f"object pixels: {int(ob.sum()):,}", (10, im.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(im, f"object pixels: {int(ob.sum()):,}", (10, im.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (29, 36, 51), 1, cv2.LINE_AA)
    return header(im, title, sub, col)


def label(img, j):
    cv2.putText(img, f"frame {j}", (img.shape[1] - 120, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (29, 36, 51), 1, cv2.LINE_AA); return img


PREV_C = ("PREVIOUS (R12): camera by outline overlap", f"red = robot drawn with it ({R['camera_error_px']['previous']:.1f} px off); green = true position")
CURR_C = ("CURRENT (R16): tracks + contour ICP, one per rig", f"blue = robot drawn with it ({R['camera_error_px']['current']:.1f} px off); green = true position")
PREV_S = ("PREVIOUS (R12): object = changed pixels in box", "blue = arm mask (SAM2)  orange = object mask  yellow = object box")
CURR_S = ("CURRENT: object = its own SAM2 track", "blue = arm mask (SAM2)  orange = object mask  yellow = object box")
tmp = Path(tempfile.mkdtemp()); rows = []
for j in range(T):
    a = np.hstack([cam_panel(j, CAM_OLD, RED, *PREV_C), np.full((542, 8, 3), 255, np.uint8), cam_panel(j, CAM_NEW, BLUE, *CURR_C)])
    b = np.hstack([seg_panel(ro, j, *PREV_S, RED), np.full((542, 8, 3), 255, np.uint8), seg_panel(rn, j, *CURR_S, BLUE)])
    cv2.imwrite(str(tmp / f"a{j:04d}.png"), cv2.cvtColor(label(a, j), cv2.COLOR_RGB2BGR)); cv2.imwrite(str(tmp / f"b{j:04d}.png"), cv2.cvtColor(label(b, j), cv2.COLOR_RGB2BGR))
    tr = sil(TRUTH, j) > 0
    iou = lambda m: float((m & tr).sum() / max((m | tr).sum(), 1))  # noqa: E731
    rows.append({"j": j, "obj_px_prev": int((ro.masks["obj0"][j] > 0).sum()), "obj_px_curr": int((rn.masks["obj0"][j] > 0).sum()),
                 "arm_iou_prev": iou(np.any([ro.masks[s][j] > 0 for s in ro.arms], 0)), "arm_iou_curr": iou(np.any([rn.masks[s][j] > 0 for s in rn.arms], 0)),
                 "outline_iou_prev": iou(sil(CAM_OLD, j) > 0), "outline_iou_curr": iou(sil(CAM_NEW, j) > 0)})
for k, name in (("a", "camera"), ("b", "segmentation")):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", str(tmp / f"{k}%04d.png"), "-vf", "scale=1288:-2",
                    "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", str(OUT / f"{name}_side_by_side.mp4")], check=True)
KEY = [10, tg, tg + 60, min(T - 20, tg + 140)]
for k, name in (("a", "camera"), ("b", "segmentation")):
    ims = [cv2.imread(str(tmp / f"{k}{j:04d}.png")) for j in KEY]; cv2.imwrite(str(OUT / f"{name}_keyframes.jpg"), np.vstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 85])
shutil.rmtree(tmp)

# chart: what each side labels as object, and how well the drawn robot lines up, over the episode
j = np.array([r["j"] for r in rows]); g = lambda k: np.array([r[k] for r in rows])  # noqa: E731
fig, axs = plt.subplots(1, 2, figsize=(10, 2.7), gridspec_kw={"wspace": 0.28})
for a in axs:
    a.spines[["top", "right"]].set_visible(False); a.grid(color="#e6e8ec"); a.axvline(tg, color="#5b6475", lw=0.8, ls=":")
axs[0].plot(j, g("outline_iou_prev"), color="#d33333", lw=1.8, label="previous camera"); axs[0].plot(j, g("outline_iou_curr"), color="#2f5ea8", lw=1.8, label="current camera")
axs[0].set_ylim(0, 1.02); axs[0].set_ylabel("overlap with true robot outline"); axs[0].set_xlabel("frame"); axs[0].legend(frameon=False, fontsize=8, loc="lower left")
axs[0].set_title("Is the robot drawn in the right place?", loc="left", fontsize=9)
axs[1].plot(j, g("obj_px_prev"), color="#d33333", lw=1.8, label="previous: changed pixels in box"); axs[1].plot(j, g("obj_px_curr"), color="#2f5ea8", lw=1.8, label="current: SAM2 object track")
axs[1].set_ylabel("pixels labelled 'object'"); axs[1].set_xlabel("frame"); axs[1].legend(frameon=False, fontsize=8, loc="upper right")
axs[1].set_title("How much is labelled 'object'?", loc="left", fontsize=9); axs[1].text(tg + 2, axs[1].get_ylim()[1] * 0.9, "grasp", fontsize=7.5)
fig.savefig(OUT / "compare_chart.png", dpi=160, bbox_inches="tight"); plt.close(fig)
pre = j < tg
R.update({"grasp_frame": tg, "keyframes": KEY, "frames": int(T),
          "before_grasp_median_object_px": {"previous": float(np.median(g("obj_px_prev")[pre])), "current": float(np.median(g("obj_px_curr")[pre]))},
          "median_outline_overlap": {"previous": float(np.median(g("outline_iou_prev"))), "current": float(np.median(g("outline_iou_curr")))},
          "median_arm_mask_overlap_with_true_outline": {"previous": float(np.median(g("arm_iou_prev"))), "current": float(np.median(g("arm_iou_curr")))}})
(OUT / "compare.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
