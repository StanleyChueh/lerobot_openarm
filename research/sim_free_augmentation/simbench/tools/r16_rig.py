"""R16 rig (copy of r16_refine.py): the camera belongs to the rig, not to an arm group -> calibrate on ALL source episodes of the
task (source.episodes = all, both arms) with refine_episodes 8 (fit/held-out alternate, so both arms appear in each). Fixed before running,
after R16 move_can_pot (L group: 4 one-arm demos, 61 fit frames) stopped at 7.4 px. Otherwise as R16 (copy of R15 with the intrinsics fix; mode from env R16_MODE = trusted | fit): does the image-only camera refinement (R06 `calibrate --refine`, contour ICP on SAM2 arm masks) bring the
camera used by R12 (`calibrate --search`) close to the simulator's recorded camera, on every RoboTwin task, and does the
same command run unchanged on a real dataset (OpenArm)?
Pre-registered (fixed before running): start = the run's own --search calibration.json (R12); R06 mask flags; refine_rounds 4
(stop rule: first round whose held-out contour distance does not drop); calibration.intrinsics = R16_MODE;
refine_episodes = the first 4 source episodes of the group (fit on 1st/3rd, held out on 2nd/4th); pass = median
reprojection error vs the recorded camera <= 5 px over the arena grid (table plane +- 15 cm). Real data has no recorded
camera: reported by the held-out contour distance only.
Usage: r15_refine.py CONFIG START_WORK_DIR RUN_DIR NAME [TRUTH_JSON]     (CUDA via CUDA_VISIBLE_DEVICES)"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np, yaml
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent; SB = HERE.parent; SF = SB.parent / "sfagen"
sys.path.insert(0, str(SF))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402

cfg_in, start, run, name = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]).resolve(), sys.argv[4]
truth = json.loads(Path(sys.argv[5]).read_text()) if len(sys.argv) > 5 else None
R06 = {"prompt_object_cut": "none", "mask_repair": None, "object_masks": "sam2", "object_prompt": "select", "arm_prompt": "select"}
work = run / name; work.mkdir(parents=True, exist_ok=True); (run / "logs").mkdir(exist_ok=True)
MODE = os.environ["R16_MODE"]; assert MODE in ("trusted", "fit"); C = SB / f"configs/r16_rig_{MODE}"; C.mkdir(parents=True, exist_ok=True); cfg = C / f"{name}.yaml"
c = yaml.safe_load(cfg_in.read_text())
c["reconstruction"] = {**c.get("reconstruction", {}), **R06}
c["calibration"] = {**c.get("calibration", {}), "refine_rounds": 4, "refine_episodes": 8, "intrinsics": MODE}
c["source"] = {k: v for k, v in c["source"].items() if k != "episodes"}   # all episodes of the rig
c["work_dir"] = str(work); cfg.write_text(yaml.safe_dump(c, sort_keys=False))
for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
    if (start / f).exists() and not (work / f).exists():
        shutil.copy2(start / f, work / f)
shutil.copy2(work / "calibration.json", work / "calibration_search.json")
PY = [sys.executable, "-B"]; log = run / "logs" / f"{name}.log"


def sh(*a):
    with open(log, "a") as f:
        subprocess.run(PY + ["-m", "sfagen", *a, str(cfg), "--device", "cuda:0"], cwd=SF, stdout=f, stderr=subprocess.STDOUT, check=True)


def cam_err(ctx):
    if truth is None:
        return None
    T = Camera({"intrinsics": truth["intrinsics"], "extrinsics": truth})
    g = np.stack(np.meshgrid(np.linspace(0.45, 0.95, 11), np.linspace(-0.35, 0.35, 15), np.linspace(0.74, 0.90, 3)), -1).reshape(-1, 3)
    uv_t, _ = T.project(g); vis = (uv_t[:, 0] >= 0) & (uv_t[:, 0] < 640) & (uv_t[:, 1] >= 0) & (uv_t[:, 1] < 480)
    out = {}
    for k, cm in (("initial_guess", ctx.cam0), ("current", ctx.cam)):
        uv, _ = cm.project(g); e = np.linalg.norm(uv - uv_t, axis=1)[vis]
        out[k] = {"focal_ratio": float(cm.K[0, 0] / T.K[0, 0]), "rot_err_deg": float(np.degrees(Rot.from_matrix(cm.R.T @ T.R).magnitude())), "centre_err_cm": float(100 * np.linalg.norm(cm.t - T.t)),
                  "reproj_px_median": float(np.median(e)), "reproj_px_p95": float(np.percentile(e, 95))}
    return out


t0 = time.time()
before = cam_err(Context(str(cfg)))
if not (work / "table_height.json").exists():
    sh("table")
sh("calibrate", "--refine")
cal = json.loads((work / "calibration.json").read_text()); after = cam_err(Context(str(cfg)))
res = {"name": name, "config": str(cfg), "start": str(start), "search": before, "refined": after, "refine": cal.get("refine"),
       "pass_5px": None if after is None else after["current"]["reproj_px_median"] <= 5.0, "elapsed_s": time.time() - t0}
(work / "r15_result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res), flush=True)
