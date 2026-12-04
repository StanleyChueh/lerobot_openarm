"""R16 frame-0 check (read-only): handover source demo 9 frame 0 vs synthetic frame 0 rendered with the R12 camera and the refined camera (texture off/on). Usage: r16_frame0_check.py OUT_JPG (run from simbench/)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path.cwd().parent / "sfagen"))
from sfagen.context import Context
R = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/r16_texture"
ctx = Context(str(R / "handover_ep9/cfg_tex0.yaml")); F = ctx.src.decode(ctx.src.body, 9)
runs = {"old cam 35px, no tex": R / "handover_ep9/work_tex0/body/9_block_target_099", "old cam + tex": R / "handover_ep9/work_tex1/body/9_block_target_099",
        "refined 1px, no tex": R / "handover_ep9_refcam/check/work_tex0/body/9_block_target_029", "refined + tex": R / "handover_ep9_refcam/check/work_tex1/body/9_block_target_029"}
row = [F[0]]; out = {}
for n, b in runs.items():
    V = np.load(f"{b}.npy", mmap_mode="r"); info = json.loads(Path(f"{b}.json").read_text())
    for k in (0, 10):
        d = np.abs(np.asarray(V[k]).astype(int) - F[info[k]["source_frame"]].astype(int)).max(-1) > 30
        out[f"{n} f{k}"] = int(d.sum())
    im = np.array(V[0]); cv2.putText(im, n, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2); row.append(im)
print(json.dumps(out, indent=0)); print("src f0 frame", F.shape)
cv2.imwrite(sys.argv[1], cv2.cvtColor(np.hstack(row), cv2.COLOR_RGB2BGR))
