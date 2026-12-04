"""Phase-1 check (read-only): which source pixels the renderer moves together with the object before the hand takes it.
The renderer (render.py robust_masks) labels pixels per source frame; every pixel labelled as the object is moved with
the object's rigid shift. Pixels that are really robot (gripper/arm) or shadow then appear next to the moved object
("gripper near the object before the robot moves") and change frame by frame as the source gripper approaches.

Per source episode of each group, frames before the moved object's first holder change:
  obj_px          pixels labelled as the object
  on_robot        of those, inside the robot (projected URDF silhouette or the arm segmentation masks)
  outside_proxy   of those, more than 9 px outside the object's own projected proxy (halo / shadow / fragments)
Every synthetic episode inherits its source episode's labels, so the numbers apply to rejected and accepted alike.
Usage: r12_object_mask_check.py RUN_DIR OUT_DIR TASK [TASK ...]"""
import gc, json, os, shutil, sys, tempfile
from pathlib import Path

import cv2, numpy as np, yaml

HERE = Path(__file__).resolve().parent; SF = HERE.parents[1] / "sfagen"; CFG = Path(os.environ.get("MASKCHECK_CFG", HERE.parent / "configs/robotwin/r12"))  # MASKCHECK_CFG: other runs' r12 configs
sys.path.insert(0, str(SF)); sys.path.insert(0, str(HERE))
import r11_arena as A  # noqa: E402
RUN, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)


def overlay(img, cat, nar, k, proxy):
    im = img.copy(); o = cat == nar + k; rb = (cat >= 0) & (cat < nar)
    im[rb] = (0.55 * im[rb] + 0.45 * np.array([40, 90, 255])).astype(np.uint8)
    im[o] = (0.45 * im[o] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
    cs, _ = cv2.findContours(proxy.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (255, 230, 0), 1)
    return im


def main():
    from sfagen.context import Context
    from sfagen.recon import Recon
    from sfagen.render import Renderer
    res = {}
    for T in sys.argv[3:]:
        res[T] = {}
        for g in A.groups(T):
            cfg = yaml.safe_load((CFG / f"{T}_{g}.yaml").read_text()); obj = cfg["variations"]["object_targets"]["object"]
            tmp = Path(tempfile.mkdtemp(prefix="r12om_")); w = tmp / "w"; w.mkdir(); shutil.copytree(RUN / T / g / "cache", w / "cache")
            for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
                if (RUN / T / g / f).exists():  # no calibration.json = config camera used as is
                    shutil.copy2(RUN / T / g / f, w / f)
            ctx = Context(str(CFG / f"{T}_{g}.yaml"), str(w))
            for e in ctx.episodes():
                rec = Recon(ctx, e, "cuda:0"); R = Renderer(rec, "cuda:0", ctx.cfg.get("render", {})); nar = len(rec.arms)
                k = [o["name"] for o in rec.objects].index(obj)
                t_take = int(min((a for h, a, b in rec.objects[k]["holder"] if h != "table"), default=rec.T))
                rows = []; shots = []
                for j in range(0, max(t_take - 1, 1)):
                    S = R.source_state(j); cat = S["cat"].cpu().numpy(); lab = S["lab"].cpu().numpy()
                    o = cat == nar + k; n = int(o.sum())
                    robot_mesh = (lab >= 0) & (lab < R.OBJ0) & np.isin(R.cat_of[np.clip(lab, 0, None)], range(nar))
                    robot = robot_mesh | np.any([rec.masks[a][j] > 0 for a in rec.arms], axis=0)
                    proxy = rec.obj_sil(k, rec.obj_pose(k, j + rec.lag)); near = cv2.dilate(proxy.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
                    rows.append((j, n, int((o & robot).sum()), int((o & ~near).sum()), int(proxy.sum())))
                    if j in (0, max(t_take - 20, 0), max(t_take - 6, 0)):
                        shots.append(overlay(rec.F[j], cat, nar, k, proxy))
                a = np.array(rows, float); fr = lambda c: float(np.median(a[:, c] / np.maximum(a[:, 1], 1)))  # noqa: E731
                res[T][f"{g}/{e}"] = dict(frames=len(rows), take_frame=t_take, obj_px_median=float(np.median(a[:, 1])), proxy_px_median=float(np.median(a[:, 4])),
                                         on_robot_frac_median=round(fr(2), 3), outside_proxy_frac_median=round(fr(3), 3),
                                         on_robot_frac_last10=round(float(np.median(a[-10:, 2] / np.maximum(a[-10:, 1], 1))), 3),
                                         outside_proxy_frac_last10=round(float(np.median(a[-10:, 3] / np.maximum(a[-10:, 1], 1))), 3),
                                         obj_px_growth_last10=round(float(np.median(a[-10:, 1]) / max(np.median(a[:10, 1]), 1)), 2))
                cv2.imwrite(str(OUT / f"{T}_{g}_{e}.jpg"), cv2.cvtColor(np.concatenate([cv2.resize(s, (s.shape[1] // 2, s.shape[0] // 2)) for s in shots], 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                np.save(OUT / f"{T}_{g}_{e}.npy", a)
                print(T, g, e, json.dumps(res[T][f"{g}/{e}"]), flush=True)
                del R, rec; gc.collect(); __import__("torch").cuda.empty_cache()
            shutil.rmtree(tmp)
        (OUT / "summary.json").write_text(json.dumps(res, indent=1))


main()
