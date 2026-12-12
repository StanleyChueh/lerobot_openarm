"""Insertion geometry check (diagnostic): for each delivered episode, the right-TCP position in the LEFT-TCP frame (battery relative to
the charger hand) at the end of the episode and over the last 25 % vs the source demo. A correct insertion keeps this relative pose.
Usage: insertion_check.py RUN_TASK_DIR"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/sfagen")
from sfagen.context import Context  # noqa: E402

D = Path(sys.argv[1]); sel = json.loads((D / "lazy_selection.json").read_text())["selection"]; out = []
for cf in sorted(D.glob("cfg_*.yaml")):
    ctx = Context(str(cf)); g = cf.stem[4:]
    for r in [r for r in sel if r["group"] == g]:
        z = np.load(ctx.work / f"candidates/ep{r['source']}/{r['key']}.npz")   # ref_state = source demo on the generated clock
        def rel(states):
            L = ctx.robot.tcp_from_state(states, "L"); R = ctx.robot.tcp_from_state(states, "R")
            return np.einsum("nji,nj->ni", L[:, :3, :3], R[:, :3, 3] - L[:, :3, 3])   # R TCP in the L TCP frame
        gs, ss = rel(z["state"]), rel(z["ref_state"])
        k = ks = max(1, len(gs) // 4)
        d = 100 * np.linalg.norm(gs - ss, axis=1)
        out.append({"ep": f"{g} src{r['source']} {r['key']}", "shift_cm": round(r["shift_cm"], 1),
                    "end_diff_cm": round(100 * float(np.linalg.norm(gs[-1] - ss[-1])), 2),
                    "last25_median_diff_cm": round(100 * float(np.linalg.norm(np.median(gs[-k:], 0) - np.median(ss[-ks:], 0))), 2),
                    "max_diff_cm": round(float(d.max()), 2), "frac_frames_over_1cm": round(float((d > 1).mean()), 3),
                    "LR_dist_end_cm": [round(100 * float(np.linalg.norm(gs[-1])), 1), round(100 * float(np.linalg.norm(ss[-1])), 1)]})
        print(json.dumps(out[-1]), flush=True)
(D / "insertion_check.json").write_text(json.dumps(out, indent=1))
