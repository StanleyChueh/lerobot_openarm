"""R16 rig selection: the camera belongs to the rig. Every candidate camera produced for any task of the rig (R15/R15b, R16
trusted/fit, R16c, tracks) is scored by the surface-constrained track cost on EVERY task of the rig; the rig camera is the
candidate with the lowest mean cost. Image-only (truth read only to report the error of each candidate afterwards).
Motivation (post hoc, stated as such): on move_can_pot two refined cameras (7.4 px and 2.75 px) tie on both image scores
within the task; tasks that show more of the arm should break the tie.
Usage: r16_rig_select.py OUT_JSON TRUTH_JSON CANDIDATE_GLOB... (calibration.json files; task configs from configs/r15)"""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402
from sfagen.track_calib import TrackCost  # noqa: E402

out, tj = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()); T = Camera({"intrinsics": tj["intrinsics"], "extrinsics": tj})
cands = sorted({f for g in sys.argv[3:] for f in glob.glob(g)})
TASKS = ["handover_block", "move_can_pot", "pick_dual_bottles", "place_container_plate", "place_empty_cup", "stack_blocks_three", "stack_blocks_two"]
CFG = {t: SB / f"configs/r15/aloha_{t}.yaml" for t in TASKS}
import os  # noqa: E402
if os.environ.get("RIG_TASKS"):   # other rig: "name=config.yaml;name=config.yaml"
    CFG = {kv.split("=")[0]: Path(kv.split("=")[1]) for kv in os.environ["RIG_TASKS"].split(";")}; TASKS = list(CFG)
costs = {}; cam0 = None
for t in TASKS:                                                    # one task in memory at a time
    ctx = Context(str(CFG[t])); cam0 = cam0 or ctx.cam0
    assert np.allclose(ctx.cam0.R, cam0.R) and np.allclose(ctx.cam0.t, cam0.t), "tasks must share the camera guess"
    C = TrackCost(ctx, ctx.episodes()[:6], max_tracks=600, log=lambda *a: None); print("tracks", t, C.n, flush=True); del ctx
    for f in cands:
        c = cam0.perturbed(json.loads(Path(f).read_text())["params7"]); costs.setdefault(f, {})[t] = float(np.minimum(C.residuals(c.R, c.t, c.K), 20.0).mean())
    costs.setdefault("TRUTH", {})[t] = float(np.minimum(C.residuals(T.R, T.t, T.K), 20.0).mean()); del C
g = np.stack(np.meshgrid(np.linspace(0.45, 0.95, 11), np.linspace(-0.35, 0.35, 15), np.linspace(0.74, 0.90, 3)), -1).reshape(-1, 3)
ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H)
rows = []
for f, cs in costs.items():
    c = T if f == "TRUTH" else cam0.perturbed(json.loads(Path(f).read_text())["params7"]); u, _ = c.project(g); e = np.linalg.norm(u - ut, axis=1)[vis]
    rows.append({"candidate": f, "mean_cost": float(np.mean(list(cs.values()))), "per_task_cost": cs, "reproj_px_median": float(np.median(e)),
                 "centre_err_cm": float(100 * np.linalg.norm(c.t - T.t)), "rot_err_deg": float(np.degrees(Rot.from_matrix(c.R.T @ T.R).magnitude()))})
rows.sort(key=lambda r: r["mean_cost"]); pick = next(r for r in rows if r["candidate"] != "TRUTH")
out.write_text(json.dumps({"picked": pick, "ranking": rows}, indent=1))
for r in rows:
    print(f'{r["mean_cost"]:.3f}  {r["reproj_px_median"]:6.2f} px  {r["candidate"].replace(str(Path.home()), "~")}')
print("PICKED", pick["candidate"], round(pick["reproj_px_median"], 2), "px")
