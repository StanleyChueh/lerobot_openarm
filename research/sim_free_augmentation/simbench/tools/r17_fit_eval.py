"""R17 box-fit evaluation on cached Recons (r17_object_eval.py baseline work dirs): refit each object with sfagen.object_fit
and compare with the truth. Height is the fit's own estimate (config height not used).
Usage: r17_fit_eval.py RUN_DIR TRUTH_JSON OUT_JSON TASK [TASK ...] [--cfg JSON]"""
import json, sys
from pathlib import Path
import numpy as np
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen.segment import cache_name  # noqa: E402
from sfagen import object_fit  # noqa: E402

args = sys.argv[1:]; cfg = {}
if "--cfg" in args:
    i = args.index("--cfg"); cfg = json.loads(args[i + 1]); args = args[:i] + args[i + 2:]
run, truth, out, tasks = Path(args[0]), json.loads(Path(args[1]).read_text()), Path(args[2]), args[3:]
res = {"cfg": {**object_fit.DEF, **cfg}}
for task in tasks:
    ctx = Context(str(run / task / "baseline.yaml")); res[task] = {}
    for e in ctx.src.episode_ids:
        if not (ctx.cache_dir / f"recon_ep{e}.npz").exists():    # only reconstructed demos (never start a recon here)
            continue
        if task.startswith("stack"):      # same per-demo arm assignment as r17_object_eval.py
            ev = ctx.robot.gripper_events(ctx.src.arrays(e)[1]); cl = sorted((t, s) for s, d in ev.items() for t in d["closes"])
            proto = {"type": "box", "height": 0.05}; ctx.cfg["objects"] = {}
            for t, (tc, s) in zip(truth[task][str(e)], cl):
                ctx.cfg["objects"][f"block_{t['colour']}"] = {"grasped_by": s, "grasp_index": sum(1 for x, y in cl if y == s and x < tc), "proxy": dict(proto)}
        rec = Recon(ctx, e, "cuda:0"); rc = ctx.cfg["reconstruction"]
        z = np.load(ctx.cache_dir / cache_name(rc, e, True)); order = sorted(range(len(rec.objects)), key=lambda k: rec.objects[k]["grasp_frame"]); rows = []
        for k, t in zip(order, truth[task][str(e)]):
            ok = z[f"objok{k}"] if f"objok{k}" in z.files else np.zeros(rec.T, bool)
            T, d, info = object_fit.fit(rec, k, ok, cfg)
            r = {"name": rec.objects[k]["name"], "colour": t["colour"], "info": info}
            if T is not None:
                a, b = sorted(d[:2]), sorted(t["dims"][:2]); yaw = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])) % 90)
                r.update({"centre_err_cm": float(100 * np.linalg.norm(T[:2, 3] - np.array(t["xy"]))), "dims_cm": [100 * x for x in d],
                          "footprint_err_cm": [100 * (a[0] - b[0]), 100 * (a[1] - b[1])], "height_err_cm": float(100 * (d[2] - t["dims"][2])),
                          "yaw_err_deg": abs((yaw - t["yaw_deg"] + 45) % 90 - 45)})
                r["pass"] = r["centre_err_cm"] <= 1.5 and max(map(abs, r["footprint_err_cm"])) <= 1.5 and abs(r["height_err_cm"]) <= 1.5
            else:
                r["pass"] = False
            rows.append(r)
        res[task][str(e)] = rows; del rec
        print(task, e, [(r["colour"], round(r.get("centre_err_cm", -1), 1), [round(x, 1) for x in r.get("dims_cm", [])], r["pass"]) for r in rows], flush=True)
    out.write_text(json.dumps(res, indent=1))
allr = [r for t in tasks for rows in res[t].values() for r in rows]
print("PASS", sum(r["pass"] for r in allr), "/", len(allr))
out.write_text(json.dumps(res, indent=1))
