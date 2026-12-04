"""R16 benchmark stills: real frame t | re-rendered from frame j with R12 camera | refined camera | refined + texture bank
(same protocol as sfagen bench: borrowing never within +-5 of t). Usage: r16_bench_frames.py OUT_JPG EPISODE J K"""
import sys
from pathlib import Path
import cv2, numpy as np
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen.render import Renderer  # noqa: E402
B = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/r16_bench"
out, e, j, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); t = j + k; tiles = []
for cam, tex in (("searchcam", False), ("refinedcam", False), ("refinedcam", True)):
    ctx = Context(str(B / f"handover_{cam}/cfg.yaml")); rec = Recon(ctx, e, "cuda:0")
    R = Renderer(rec, "cuda:0", {**ctx.cfg.get("render", {}), "robot_texture": tex})
    q = {s: rec.gv[s][t] for s in rec.arms}; g = {s: float(rec.grip_v[s][t]) for s in rec.grip_v}
    img, _ = R.render(j, q, g, [rec.obj_pose(kk, t + rec.lag) for kk in range(len(rec.objects))], exclude=(t - 5, t + 5))
    if not tiles:
        tiles.append(rec.F[t])
    tiles.append(img)
labs = ["real frame (target)", "R12 camera", "refined camera", "refined + texture bank"]
for im, lab in zip(tiles, labs):
    for c, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(im, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, th, cv2.LINE_AA)
cv2.imwrite(out, cv2.cvtColor(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(out)
