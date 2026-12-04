"""R14 pilot: does the object-image fix remove the "gripper next to the object" distortion? Same R12 recipe
(same speed, spawn-area targets, robot-pair certificate) on a few source demos of one task, with
  masks   R06 rules: each object its own SAM2 track competing with the arms per pixel, object prompt chosen by agreement
          with the proxy, arm prompts per link, no object cut (results/reports/R06_segmentation.md, 18/18 gold frames
          with the true camera);
  camera  VARIANT=recorded: RoboTwin's recorded head camera (benchmark-provided; no image calibration step);
          VARIANT=fitted:   the R12 image-calibrated camera (calibration.json copied), to separate mask and camera effects.
Steps: configs -> table -> reconstruct sources + freeze positions -> R12 configs -> generate -> render.
Usage: r14_pilot.py TASK GROUP VARIANT RUN_DIR EPISODES...   (CUDA via CUDA_VISIBLE_DEVICES)"""
import copy, json, os, shutil, subprocess, sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent; SB = HERE.parent; SF = SB.parent / "sfagen"; WT = SB.parents[2]
task, grp, variant, run = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]).resolve(); eps = [int(e) for e in sys.argv[5:]]
C = SB / f"configs/r14pilot_{variant}"; C.mkdir(parents=True, exist_ok=True); (run / "logs").mkdir(parents=True, exist_ok=True)
R12 = WT / "artifacts/simbench_runs/r12_robotwin_same_speed" / task / grp
TRUTH = json.loads((SB / "results/r13/aloha_camera_truth.json").read_text())
PY = [sys.executable, "-B"]; env = {**os.environ, "SFAGEN_RT_CONFIGS": str(C)}
R06 = {"prompt_object_cut": "none", "mask_repair": None, "object_masks": "sam2", "object_prompt": "select", "arm_prompt": "select"}


def sh(args, log):
    with open(run / "logs" / log, "a") as f:
        subprocess.run(args, cwd=SF, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def make(base_name, work):
    c = yaml.safe_load((SB / "configs/robotwin" / base_name).read_text())
    c["reconstruction"] = {**c.get("reconstruction", {}), **R06}
    if variant == "recorded":
        c["camera"] = {"intrinsics": TRUTH["intrinsics"], "extrinsics": {"position": TRUTH["position"], "quat_wxyz": TRUTH["quat_wxyz"]},
                       "note": "RoboTwin recorded head camera (aloha-agilex embodiment config); not image-calibrated"}
    c["source"]["episodes"] = eps; c["work_dir"] = str(work)
    return c


rig = run / task / "rig"; work = run / task / grp
for d in (rig, work):
    d.mkdir(parents=True, exist_ok=True)
if variant == "fitted":
    for d in (rig, work):
        shutil.copy2(R12 / "calibration.json", d / "calibration.json")
(C / f"{task}_base.yaml").write_text(yaml.safe_dump(make(f"{task}_base.yaml", rig), sort_keys=False))
g = make(f"{task}_{grp}.yaml", work); (C / f"{task}_{grp}.yaml").write_text(yaml.safe_dump(g, sort_keys=False))
if not (rig / "table_height.json").exists():
    sh(PY + ["-m", "sfagen", "table", str(C / f"{task}_base.yaml"), "--device", "cuda:0"], "table.log")
for f in ("table_height.json", "lowest_arm.json"):
    if (rig / f).exists() and not (work / f).exists():
        shutil.copy2(rig / f, work / f)
# reconstruct the sources (SAM2 masks cached in the group work dir, reused by generate) and freeze the target object x/y
sys.path.insert(0, str(SF))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
ctx = Context(str(C / f"{task}_{grp}.yaml")); obj = g["variations"]["object_targets"]["object"]; pos = {}
for e in eps:
    rec = Recon(ctx, e, "cuda:0"); o = next(o for o in rec.objects if o["name"] == obj); pos[e] = [float(o["table"][0, 3]), float(o["table"][1, 3])]; del rec
g["variations"]["object_targets"]["source_positions_xy_m"] = pos; (C / f"{task}_{grp}.yaml").write_text(yaml.safe_dump(g, sort_keys=False))
(run / "source_positions.json").write_text(json.dumps(pos, indent=1)); print("positions", pos, flush=True)
sh(PY + [str(HERE / "r12_configs.py"), task, str(run)], "configs.log")
cfg = C / "r12" / f"{task}_{grp}.yaml"
sh(PY + ["-m", "sfagen", "generate", str(cfg), "--device", "cuda:0"], f"generate_{task}_{grp}.log")
sh(PY + ["-m", "sfagen", "render", str(cfg), "--device", "cuda:0"], f"render_{task}_{grp}.log")
print("done", flush=True)
