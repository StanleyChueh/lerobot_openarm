# Dev probe: G3 finger gap measured against the box at its TRACKED pose at the grasp frame (vs the frame-0 table pose used by setup_score).
import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "tools")
from sfagen.context import Context; from sfagen.recon import Recon
from setup_score import finger_vertices, GROW
S = "/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/rep1019/setup"
def gap(fv, T, d):
    b = (np.linalg.inv(T) @ np.c_[fv, np.ones(len(fv))].T).T[:, :3]
    g = np.maximum(np.c_[np.abs(b[:, 0]) - d[0] / 2, np.abs(b[:, 1]) - d[1] / 2, np.maximum(-b[:, 2], b[:, 2] - d[2])], 0)
    return float(np.linalg.norm(g, axis=1).min())
print("GROW", GROW)
for t, cf, e in [("place_can_basket", "cfg_LR", 9), ("place_object_basket", "cfg_LR", 7), ("place_can_basket", "cfg_LR", 3), ("place_object_basket", "cfg_LR", 5), ("place_can_basket", "cfg_LR", 7)]:
    rec = Recon(Context(f"{S}/setup_{t}/{cf}.yaml"), e, "cuda:0"); k = 1; o = rec.objects[k]; d = o["dims"]; g = o["grasp_frame"]
    fv = finger_vertices(rec, o["arm"], g)
    print(t, e, "gap@frame0 %.2f cm" % (100 * gap(fv, np.asarray(o["table"]), d)), " ".join("gap@track(g%+d) %.2f" % (dg, 100 * gap(fv, rec.obj_pose(k, g + dg), d)) for dg in (0, 3)), flush=True)
    del rec
