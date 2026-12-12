"""T10 diagnostic figure: robot-model points projected with the fitted camera (green) and the 10-deg-up camera (magenta) on real demo-8 frames."""
import json, sys, numpy as np, cv2
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/sfagen")
from sfagen.context import Context
from sfagen.camera import Camera
F = "/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/real_openarm/"
ctx = Context(F + "run_f1/setup_pringles_v01/cfg_R.yaml"); r = ctx.robot; prior = Camera(ctx.cfg["camera"])
cams = {"fitted (looks down 65 deg)": (prior.perturbed(json.load(open(F + "run_f1/setup_pringles_v01/R/calibration.json"))["params7"]), (60, 220, 60)),
        "tilted 10 deg up (55 deg)": (prior.perturbed(json.load(open(F + "run_t10/setup_pringles_v01/R/calibration.json"))["params7"]), (230, 60, 230))}
S, _ = ctx.src.arrays(8); V = ctx.src.decode(ctx.src.body, 8); sp = r.split(S); tiles = []
for t in (0, len(S) // 4, len(S) // 2, 3 * len(S) // 4):
    r.fk({s: sp[s][t] for s in r.arms}); P = np.concatenate([h for _, _, h in r.link_points()])
    rows = []
    for name, (c, col) in cams.items():
        im = cv2.cvtColor(V[t], cv2.COLOR_RGB2BGR).copy(); uv, z = c.project(P)
        for u, v in uv[z > 0].astype(int):
            if 0 <= u < im.shape[1] and 0 <= v < im.shape[0]: cv2.circle(im, (u, v), 1, col, -1)
        cv2.putText(im, f"{name}  t={t / ctx.src.fps:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA); rows.append(im)
    tiles.append(np.hstack(rows))
cv2.imwrite(F + "tilt/overlay.jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85]); print("ok")
