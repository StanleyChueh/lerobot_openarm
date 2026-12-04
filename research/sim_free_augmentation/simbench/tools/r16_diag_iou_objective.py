import json, sys; from pathlib import Path
import numpy as np
SB=Path.home()/"Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/simbench"; sys.path.insert(0,str(SB.parent/"sfagen"))
from sfagen.context import Context; from sfagen.camera import Camera; from sfagen import calibrate, mesh
name, truth = sys.argv[1], sys.argv[2]
ctx=Context(str(SB/f"configs/r15/{name}.yaml")); tj=json.loads(Path(truth).read_text()); T=Camera({"intrinsics":tj["intrinsics"],"extrinsics":tj})
s=json.loads((ctx.work/"calibration_search.json").read_text()); S=ctx.cam0.perturbed(s["params7"])
G=mesh.Geometry(ctx.robot, device="cuda:0", spacing=0.003)
for sel in ("still","visible"):
    ctx.cfg.setdefault("calibration",{})["frame_select"]=sel; fr=calibrate.load_frames(ctx)
    vis=[len(f) for f in [fr]]
    print(sel, len(fr), {k: round(float(calibrate.ious(ctx,G,c,fr,"cuda:0").mean()),4) for k,c in (("guess",ctx.cam0),("search",S),("refined",ctx.cam),("truth",T))}, flush=True)
