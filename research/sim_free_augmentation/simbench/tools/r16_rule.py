"""R16 held-out test of the camera rule on tasks never calibrated before (Franka: move_can_pot, place_container_plate,
stack_blocks_two, stack_blocks_three). Fixed before running (2026-11-29, after seeing only Franka place_empty_cup):
  1 `calibrate --search` (silhouette IoU);                       adopted -> start = search camera
  2 not adopted -> `calibrate --tracks` (point tracks + joints) -> start = tracks camera
  3 `table` (if missing), then `calibrate --refine` with R06 mask flags, intrinsics: trusted, refine_rounds 4, refine_episodes 4
Pass: median reprojection error vs the recorded camera <= 5 px (arena grid, as R15). Truth is read only for scoring.
Usage: r16_rule.py CONFIG RUN_DIR NAME TRUTH_JSON      (CUDA via CUDA_VISIBLE_DEVICES)"""
import json, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, yaml
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent; SB = HERE.parent; SF = SB.parent / "sfagen"; sys.path.insert(0, str(SF))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402

cfg_in, run, name, truth = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3], json.loads(Path(sys.argv[4]).read_text())
work = run / name; work.mkdir(parents=True, exist_ok=True); (run / "logs").mkdir(exist_ok=True); C = SB / "configs/r16_rule"; C.mkdir(parents=True, exist_ok=True)
c = yaml.safe_load(cfg_in.read_text())
c["reconstruction"] = {**c.get("reconstruction", {}), "prompt_object_cut": "none", "mask_repair": None, "object_masks": "sam2", "object_prompt": "select", "arm_prompt": "select"}
c["calibration"] = {**c.get("calibration", {}), "refine_rounds": 4, "refine_episodes": 4, "intrinsics": "trusted"}
c["work_dir"] = str(work); cfg = C / f"{name}.yaml"; cfg.write_text(yaml.safe_dump(c, sort_keys=False)); log = run / "logs" / f"{name}.log"


def sh(*a):
    with open(log, "a") as f:
        subprocess.run([sys.executable, "-B", "-m", "sfagen", *a, str(cfg), "--device", "cuda:0"], cwd=SF, stdout=f, stderr=subprocess.STDOUT, check=True)


def err():
    ctx = Context(str(cfg)); T = Camera({"intrinsics": truth["intrinsics"], "extrinsics": truth}); cm = ctx.cam
    g = np.stack(np.meshgrid(np.linspace(0.45, 0.95, 11), np.linspace(-0.35, 0.35, 15), np.linspace(0.74, 0.90, 3)), -1).reshape(-1, 3)
    ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H); u, _ = cm.project(g); e = np.linalg.norm(u - ut, axis=1)[vis]
    return {"reproj_px_median": float(np.median(e)), "centre_err_cm": float(100 * np.linalg.norm(cm.t - T.t)),
            "rot_err_deg": float(np.degrees(Rot.from_matrix(cm.R.T @ T.R).magnitude())), "focal_ratio": float(cm.K[0, 0] / T.K[0, 0])}


t0 = time.time(); res = {"name": name, "config": str(cfg), "steps": {}}
sh("calibrate", "--search"); s = json.loads((work / "calibration.json").read_text()); shutil.copy2(work / "calibration.json", work / "calibration_search.json")
res["steps"]["search"] = {"adopted": s["adopted"], "heldout_iou": s["heldout_iou"], "cam": err()}
if not s["adopted"]:
    (work / "calibration.json").unlink(); sh("calibrate", "--tracks"); shutil.copy2(work / "calibration.json", work / "calibration_tracks.json")
    res["steps"]["tracks"] = {"cam": err(), "track_cost_px": json.loads((work / "calibration.json").read_text())["track_cost_px"]}
res["start"] = "search" if s["adopted"] else "tracks"
if not (work / "table_height.json").exists():
    sh("table")
sh("calibrate", "--refine"); cal = json.loads((work / "calibration.json").read_text())
res["steps"]["refine"] = {"cam": err(), "rounds": (cal.get("refine") or {}).get("rounds")}
res["pass_5px"] = res["steps"]["refine"]["cam"]["reproj_px_median"] <= 5.0; res["elapsed_s"] = time.time() - t0
(work / "r16_rule_result.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("name", "start", "pass_5px")}), flush=True)
