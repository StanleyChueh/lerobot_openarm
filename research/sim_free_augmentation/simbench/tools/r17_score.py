"""R17 scorer (read-only on recon caches): each reconstructed object -> the truth block nearest the gripper TCP at that
object's grasp (kinematics only; blocks are >= 10 cm apart), then centre / footprint / height / yaw errors and the
pre-registered gate (centre <= 1.5 cm, each sorted footprint extent and the height within +-1.5 cm).
Usage: r17_score.py RUN_DIR TRUTH_JSON OUT_JSON CONFIG_NAME TASK [TASK ...]   (R17_ROBOT=aloha|franka)"""
import json, os, sys
from pathlib import Path
import numpy as np
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402

run, truth, out, cname, tasks = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]), sys.argv[4], sys.argv[5:]
res = {}
for task in tasks:
    ctx = Context(str(run / task / f"{cname}.yaml")); res[task] = {}
    for e in ctx.src.episode_ids:
        if not (ctx.cache_dir / f"recon_ep{e}.npz").exists():
            res[task][str(e)] = {"missing": "no reconstruction"}; continue
        rec = Recon(ctx, e, "cuda:0"); tb = [t for t in truth[task][str(e)] if "xy" in t]; rows = []
        for o in sorted(rec.objects, key=lambda o: o["grasp_frame"]):
            g = rec.tcp(o["arm"], o["grasp_frame"])[:2, 3]; t = min(tb, key=lambda t: np.linalg.norm(np.array(t["xy"]) - g))
            T = o["table"]; d = o["dims"]; a, b = sorted(d[:2]), sorted(t["dims"][:2])
            yaw = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])) % 90); fi = rec.info.get("object_fit", {}).get(o["name"], {})
            r = {"name": o["name"], "colour": t["colour"], "tcp_to_truth_cm": float(100 * np.linalg.norm(np.array(t["xy"]) - g)),
                 "centre_err_cm": float(100 * np.linalg.norm(T[:2, 3] - np.array(t["xy"]))), "dims_cm": [100 * x for x in d],
                 "footprint_err_cm": [100 * (a[0] - b[0]), 100 * (a[1] - b[1])], "height_err_cm": float(100 * (d[2] - t["dims"][2])),
                 "yaw_err_deg": abs((yaw - t["yaw_deg"] + 45) % 90 - 45), "fit": {k: fi.get(k) for k in ("status", "views", "frame0_mask", "height_observed", "grasp_settle", "loss")}}
            r["pass"] = r["centre_err_cm"] <= 1.5 and max(map(abs, r["footprint_err_cm"])) <= 1.5 and abs(r["height_err_cm"]) <= 1.5
            r["pass_without_height"] = r["centre_err_cm"] <= 1.5 and max(map(abs, r["footprint_err_cm"])) <= 1.5
            rows.append(r)
        res[task][str(e)] = rows; del rec
        print(task, e, [(r["colour"][0], round(r["centre_err_cm"], 1), [round(x, 1) for x in r["footprint_err_cm"]], round(r["height_err_cm"], 1), r["pass"]) for r in rows], flush=True)
allr = [r for t in tasks for rows in res[t].values() if isinstance(rows, list) for r in rows]
res["summary"] = {"objects": len(allr), "pass": sum(r["pass"] for r in allr), "pass_without_height": sum(r["pass_without_height"] for r in allr),
                  "missing_demos": sum(1 for t in tasks for v in res[t].values() if isinstance(v, dict))}
out.write_text(json.dumps(res, indent=1)); print("SUMMARY", res["summary"])
