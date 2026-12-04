import json, sys; from pathlib import Path
import numpy as np
SB=Path.home()/"Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/simbench"; sys.path.insert(0,str(SB.parent/"sfagen"))
from sfagen.context import Context; from sfagen.camera import Camera; from sfagen.track_calib import TrackCost
name, truth, wrong = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
ctx=Context(str(SB/f"configs/r15/{name}.yaml")); tj=json.loads(Path(truth).read_text()); T=Camera({"intrinsics":tj["intrinsics"],"extrinsics":tj})
s=json.loads((ctx.work/"calibration_search.json").read_text()); S=ctx.cam0.perturbed(s["params7"]); Wc=ctx.cam0.perturbed(wrong)
C=TrackCost(ctx, ctx.episodes()[:6], log=lambda *a: None); cap=20*ctx.cam0.W/640
for k,c in (("guess",ctx.cam0),("search",S),("old-optimum",Wc),("truth",T)):
    r=C.residuals(c.R,c.t,c.K); print(k, "mean capped", round(float(np.minimum(r,cap).mean()),2), "median", round(float(np.median(r)),2), flush=True)
