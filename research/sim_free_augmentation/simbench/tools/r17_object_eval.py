"""R17 object proxy evaluation against the R17 truth (tools/r17_object_truth.py). Camera = R16 Aloha rig camera (1.0 px).
Work dirs (recon caches) under RUN_DIR/<task>/work; config = configs/r15/aloha_<task>.yaml with all source demos.
Objects are matched to truth colours by grasp order (RoboTwin picks red, green, blue in that order).
METHOD: "baseline" = the proxy Recon builds today; "fit" = Recon with reconstruction.object_proxy=fit (R17 v3, wrist views), config
heights removed (pre-registered: height estimated). Env R17_ROBOT=aloha|franka selects configs and the rig camera.
Usage: r17_object_eval.py METHOD RUN_DIR TRUTH_JSON OUT_JSON [TASK ...]   (CUDA via CUDA_VISIBLE_DEVICES)"""
import json, shutil, sys, time
from pathlib import Path
import numpy as np, yaml
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402

method, run, truth, out = sys.argv[1], Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4])
tasks = sys.argv[5:] or list(truth)
import os  # noqa: E402
ROBOT = os.environ.get("R17_ROBOT", "aloha")          # aloha | franka
RUNS = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs"
RIG = RUNS / ("r16_rig_refine" if ROBOT == "aloha" else "r16_rig_franka/refine")
CFG_FMT = os.environ.get("R17_CFG_FMT")          # v3.6: e.g. configs/r17/franka_eef_{t}.yaml (measured tool poses)
CFG = lambda t: SB / CFG_FMT.format(t=t) if CFG_FMT else SB / (f"configs/r15/aloha_{t}.yaml" if ROBOT == "aloha" else (f"configs/r15/franka_{t}.yaml" if t == "place_empty_cup" else f"configs/r16_rule/franka_{t}.yaml"))  # noqa: E731


def setup(task):
    w = run / task / "work"; w.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RIG / "calibration.json", w / "calibration.json")
    for f in ("table_height.json", "lowest_arm.json"):
        shutil.copy2(RIG / task / f, w / f)
    c = yaml.safe_load(CFG(task).read_text()); c["work_dir"] = str(w); c["source"]["episodes"] = "all"
    if method == "fit":                     # R17 v2, pre-registered mode: the height is estimated (config height removed)
        c["reconstruction"]["object_proxy"] = "fit"
        c["wrist_cameras_model"] = str(SB / f"configs/r17/_{ROBOT}_wrist_cameras.yaml")   # R17 v3: robot description (URDF links)
        for oc in c["objects"].values():
            oc["proxy"].pop("height", None)
    c["reconstruction"].update(json.loads(os.environ.get("R17_RC", "{}")))   # speed study: e.g. {"lag_fixed": 0.0} (rig timing)
    p = run / task / f"{method}.yaml"; p.write_text(yaml.safe_dump(c, sort_keys=False)); return Context(str(p))


def footprint_err(dims, tdims):
    a, b = sorted(dims[:2]), sorted(tdims[:2]); return [float(a[0] - b[0]), float(a[1] - b[1])]


res = json.loads(out.read_text()) if out.exists() else {}
for task in tasks:
    ctx = setup(task); res.setdefault(task, {})
    eps = [int(x) for x in os.environ["R17_EPS"].split(",")] if os.environ.get("R17_EPS") else ctx.src.episode_ids   # split across processes
    for e in eps:
        if str(e) in res[task]:
            continue
        if task.startswith("stack"):      # RoboTwin picks the arm per block position: n-th grasp (any arm) = n-th block
            ev = ctx.robot.gripper_events(ctx.src.arrays(e)[1]); cl = sorted((t, s) for s, d in ev.items() for t in d["closes"])
            if len(cl) != len(truth[task][str(e)]):
                res[task][str(e)] = {"skipped": f"{len(cl)} grasps for {len(truth[task][str(e)])} blocks"}; print(task, e, "skipped", flush=True); continue
            proto = next(iter(ctx.cfg["objects"].values()))["proxy"]; ctx.cfg["objects"] = {}
            for t, (tc, s) in zip(truth[task][str(e)], cl):
                ctx.cfg["objects"][f"block_{t['colour']}"] = {"grasped_by": s, "grasp_index": sum(1 for x, y in cl if y == s and x < tc), "proxy": dict(proto)}
        t0 = time.time(); rec = Recon(ctx, e, "cuda:0"); objs = sorted(rec.objects, key=lambda o: o["grasp_frame"]); rows = []
        for o, t in zip(objs, truth[task][str(e)]):
            T = o["table"]; c = T[:2, 3]; d = o["dims"]; fi = rec.info.get("object_fit", {}).get(o["name"], {})
            yaw = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])) % 90); dy = abs((yaw - t["yaw_deg"] + 45) % 90 - 45)
            rows.append({"name": o["name"], "colour": t["colour"], "centre_err_cm": float(100 * np.linalg.norm(c - np.array(t["xy"]))),
                         "dims_cm": [100 * x for x in d], "true_dims_cm": [100 * x for x in t["dims"]],
                         "footprint_err_cm": [100 * x for x in footprint_err(d, t["dims"])], "height_err_cm": float(100 * (d[2] - t["dims"][2])) if len(d) > 2 else None,
                         "yaw_err_deg": dy, "info": rec.info.get("objects", {}).get(o["name"], {}).get("source"),
                         "fit": rec.info.get("object_fit", {}).get(o["name"])})
        for r_ in rows:
            r_["pass"] = r_["centre_err_cm"] <= 1.5 and max(map(abs, r_["footprint_err_cm"])) <= 1.5 and r_["height_err_cm"] is not None and abs(r_["height_err_cm"]) <= 1.5
        res[task][str(e)] = rows; del rec
        print(task, e, f"{time.time() - t0:.0f}s", [(r["colour"], round(r["centre_err_cm"], 1), [round(x, 1) for x in r["dims_cm"]]) for r in rows], flush=True)
        out.write_text(json.dumps(res, indent=1))
