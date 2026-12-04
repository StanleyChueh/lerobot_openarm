"""Track the moved object in the rendered videos (image centroid by colour) and line it up with joint acceleration."""
import json, sys, shutil, tempfile
from pathlib import Path
import cv2, numpy as np
SB = Path.home() / "Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/simbench"; SF = SB.parents[0] / "sfagen"; sys.path.insert(0, str(SF))
RUN = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/r12_robotwin_same_speed"; CFG = SB / "configs/robotwin/r12"
M = SB / "results/r12/speed_rejections/media"; summ = json.loads((SB / "results/r12/speed_rejections/summary.json").read_text())
from sfagen.context import Context; from sfagen.checks import Checker
COL = {"handover_block": [((0, 120, 80), (8, 255, 255)), ((172, 120, 80), (180, 255, 255))], "move_can_pot": [((0, 120, 60), (22, 255, 255)), ((170, 120, 60), (180, 255, 255))],
       "place_empty_cup": [((95, 60, 60), (125, 255, 255))], "stack_blocks_three": [((0, 120, 80), (8, 255, 255)), ((172, 120, 80), (180, 255, 255))]}
diag = json.loads((Path(sys.argv[1]) / "diag.json").read_text()); out = {}
for T, d in summ.items():
    for n, x in enumerate(d["examples"]):
        cap = cv2.VideoCapture(str(M / f"{T}_{n}.mp4")); C = {"src": [], "syn": []}
        while True:
            ok, f = cap.read()
            if not ok: break
            h, w = f.shape[:2]
            for side, im in (("src", f[30:h, :w // 2]), ("syn", f[30:h - 50, w // 2:])):
                hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); m = sum(cv2.inRange(hsv, lo, hi) for lo, hi in COL[T]) > 0
                n_lab, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8))
                C[side].append(cen[1 + np.argmax(st[1:, 4])] if n_lab > 1 and st[1:, 4].max() > 80 else [np.nan, np.nan])
        tmp = Path(tempfile.mkdtemp()); wk = tmp / "w"; wk.mkdir(); shutil.copytree(RUN / T / x["group"] / "cache", wk / "cache")
        ctx = Context(str(CFG / f"{T}_{x['group']}.yaml"), str(wk)); env = Checker(ctx).envelope(ctx.episodes()); r = None
        z = np.load(RUN / T / x["group"] / f"candidates/ep{x['source']}/{x['key']}.npz"); fps = ctx.src.fps
        from sfagen.robot import Robot
        A = z["action"]; arms = ctx.cfg["robot"]["arms"]; idx = [i for s in arms for i in arms[s]["state_indices"]]
        acc = (np.abs(np.diff(A[:, idx], 2, axis=0)) * fps ** 2 / np.maximum(env["accel"], 1e-9)).max(1); shutil.rmtree(tmp)
        syn = np.array(C["syn"], float); p0 = syn[:5][~np.isnan(syn[:5, 0])].mean(0) if (~np.isnan(syn[:5, 0])).any() else syn[0]
        disp = np.linalg.norm(syn - p0, axis=1); mk = diag[f"{T}_{n}"]["marks"]
        g = mk["t_grasp_out"]; first = int(np.argmax(np.nan_to_num(disp) > 4)) if (np.nan_to_num(disp) > 4).any() else None
        out[f"{T}_{n}"] = dict(tag=f"{T[:3].upper()}-{n + 1}", grasp_out=g, approach_out=mk["t_approach_out"], first_move_px4=first,
                               accel_peak=int(acc.argmax()), accel_peak_ratio=round(float(acc.max()), 1),
                               disp_px_at=[(t, None if np.isnan(disp[t]) else round(float(disp[t]), 1)) for t in sorted({0, 30, 60, mk["t_approach_out"] - 10, int(acc.argmax()), g - 10, g - 3, g, g + 3, g + 10}) if t < len(disp)])
        np.savez(Path(sys.argv[1]) / f"track_{T}_{n}.npz", syn=syn, src=np.array(C["src"], float), acc=acc)
        print(json.dumps(out[f"{T}_{n}"]), flush=True)
