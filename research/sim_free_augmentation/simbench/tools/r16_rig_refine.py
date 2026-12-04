"""R16 rig refine: ONE camera per rig, refined by contour ICP on arm-mask edges pooled over every task recorded on the rig.
Start = the rig selection pick (r16_rig_select.py: lowest pooled track cost, a coarse guard that rejected every candidate
>= 15 px). Per round: each task's first 2 source episodes are reconstructed with the current camera (task's own config, R06
mask flags, scratch work dir); ICP (intrinsics trusted) on the pooled fit frames (1st episode of each task); adopted if the
pooled held-out contour distance (2nd episodes) drops; stop at the first round that is not adopted (max 4).
Fixed before running (post hoc design after R16/R16c per-task failures, stated as such). Pass: <= 5 px vs the recorded camera.
Usage: r16_rig_refine.py SELECT_JSON OUT_DIR TRUTH_JSON TASK:GROUP_CONFIG:GROUP_WORK_DIR ...   (CUDA via CUDA_VISIBLE_DEVICES)"""
import json, shutil, sys, time
from pathlib import Path
import numpy as np, pinocchio as pin
from scipy.spatial.transform import Rotation as Rot
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen import calibrate  # noqa: E402
import yaml  # noqa: E402

sel, out, tj = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()); out.mkdir(parents=True, exist_ok=True)
T = Camera({"intrinsics": tj["intrinsics"], "extrinsics": tj}); dev = "cuda:0"
R06 = {"prompt_object_cut": "none", "mask_repair": None, "object_masks": "sam2", "object_prompt": "select", "arm_prompt": "select"}
ctxs = {}
for arg in sys.argv[4:]:
    t, cfg_in, gw = arg.split(":"); w = out / t; w.mkdir(exist_ok=True)
    c = yaml.safe_load(Path(cfg_in).read_text()); c["reconstruction"] = {**c.get("reconstruction", {}), **R06}; c["work_dir"] = str(w)
    for f in ("table_height.json", "lowest_arm.json"):
        shutil.copy2(Path(gw) / f, w / f)
    (out / f"{t}.yaml").write_text(yaml.safe_dump(c, sort_keys=False)); ctxs[t] = Context(str(out / f"{t}.yaml"))
cam0 = next(iter(ctxs.values())).cam0; p = np.array(json.loads(Path(sel["picked"]["candidate"]).read_text())["params7"], float); p[6] = 0.0   # trusted zoom


def err(cam):
    g = np.stack(np.meshgrid(np.linspace(0.45, 0.95, 11), np.linspace(-0.35, 0.35, 15), np.linspace(0.74, 0.90, 3)), -1).reshape(-1, 3)
    ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H); u, _ = cam.project(g); e = np.linalg.norm(u - ut, axis=1)[vis]
    return {"reproj_px_median": float(np.median(e)), "centre_err_cm": float(100 * np.linalg.norm(cam.t - T.t)), "rot_err_deg": float(np.degrees(Rot.from_matrix(cam.R.T @ T.R).magnitude()))}


res = {"start": sel["picked"]["candidate"], "start_cam": err(cam0.perturbed(p)), "rounds": []}; t0 = time.time(); print("start", res["start_cam"], flush=True)
for rnd in range(4):
    cam = cam0.perturbed(p); fit, val, G = [], [], None
    for t, ctx in ctxs.items():
        ctx.cam = cam; ctx.calib = {"params7": p.tolist(), "adopted": True}; ctx.cache_dir = ctx.work / f"cache_rig{rnd}"; ctx.cache_dir.mkdir(exist_ok=True)
        for i, e in enumerate(ctx.episodes()[:2]):
            rec = Recon(ctx, e, dev); G = rec.G; (fit if i == 0 else val).extend(calibrate.contour_frames(rec)); del rec
        shutil.rmtree(ctx.cache_dir, ignore_errors=True); print("round", rnd, "task", t, len(fit), len(val), flush=True)
    before = (calibrate.contour_pairs(G, cam, fit, 0, dev)[2], calibrate.contour_pairs(G, cam, val, 0, dev)[2])
    new = calibrate.contour_icp(G, cam, fit, dev)
    after = (calibrate.contour_pairs(G, new, fit, 0, dev)[2], calibrate.contour_pairs(G, new, val, 0, dev)[2])
    q = p.copy(); q[:3] = pin.log3(cam0.R.T @ new.R); q[3:6] = new.t - cam0.t
    h = {"round": rnd, "contour_px_fit": before[:1] + after[:1], "contour_px_heldout": [before[1], after[1]], "adopted": bool(after[1] < before[1]),
         "frames_fit": len(fit), "frames_heldout": len(val), "cam_after": err(new), "params7": q.tolist()}
    res["rounds"].append(h); print(json.dumps(h), flush=True); del fit, val
    if not h["adopted"]:
        break
    p = q
res["final_cam"] = err(cam0.perturbed(p)); res["params7"] = p.tolist(); res["pass_5px"] = res["final_cam"]["reproj_px_median"] <= 5; res["elapsed_s"] = time.time() - t0
(out / "rig_refine_result.json").write_text(json.dumps(res, indent=1)); (out / "calibration.json").write_text(json.dumps({"params7": p.tolist(), "adopted": True, "rig_refine": True}, indent=1))
print("FINAL", res["final_cam"], res["pass_5px"], flush=True)
