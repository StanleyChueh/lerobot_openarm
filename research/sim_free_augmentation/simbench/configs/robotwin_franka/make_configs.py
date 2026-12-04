"""R13: sfagen configs for RoboTwin 2.0 tasks on the dual Franka Panda, made from the Aloha configs (same pipeline
recipe: reconstruction, render, checks, calibration, plan, video blocks unchanged). Only the robot description changes:
  robot   tools/make_dual_urdf.py (RoboTwin franka-panda folder, arms 0.8 m apart, fitted to the recorded endposes:
          median 0.5-1.5 mm) + tools/dae_to_stl.py; gripper from RoboTwin's config (finger joint limit 0.04 m);
  camera  tools/robotwin_camera_guess.py (nominal head mount + the same seeded 8 deg / 8 cm error), refined by
          `sfagen calibrate --search` from the images;
  source  artifacts/simbench_data/robotwin2_franka_pilot/<task> (first 10 franka_clean_50 episodes, robotwin_raw_to_lerobot.py);
  groups  from the gripper close events of the action (threshold 0.5), objects in grasp order (same rule as Aloha);
          object proxies copied from the Aloha configs by object name.
Usage: make_configs.py RUN_DIR [POSITIONS_DIR [TASK]]"""
import copy, json, sys
from pathlib import Path

import glob, numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent; ALOHA = HERE.parent / "robotwin"; WT = HERE.parents[4]; DATA = WT / "artifacts/simbench_data"
EMB = DATA / "rt_assets/embodiments/franka-panda"
run_dir = Path(sys.argv[1]).resolve()
pos = {k: v for f in sorted(Path(sys.argv[2]).glob("*.json")) if not f.stem.endswith("_recon_summary") for k, v in json.loads(f.read_text()).items()} if len(sys.argv) > 2 and Path(sys.argv[2]).exists() else {}
only = sys.argv[3] if len(sys.argv) > 3 else None
cam = yaml.safe_load((HERE / "_camera_guess.yaml").read_text())["camera"]
grip = lambda s, i: {"state_index": i, "open_raw": 1.0, "closed_raw": 0.0, "finger_joints": [f"{s}_panda_finger_joint1", f"{s}_panda_finger_joint2"],  # noqa: E731
                     "finger_open": 0.04, "close_threshold": 0.5}  # RoboTwin franka: finger = -0.01 + 0.06 * command, clipped to [0, 0.04]
robot = {"urdf": str(EMB / "sfagen/dual_panda_stl.urdf"), "package_dirs": [str(EMB / "sfagen")],
         "arms": {"L": {"joints": [f"l_panda_joint{k}" for k in range(1, 8)], "state_indices": list(range(0, 7)), "tcp_frame": "l_tcp", "gripper": grip("l", 7)},
                  "R": {"joints": [f"r_panda_joint{k}" for k in range(1, 8)], "state_indices": list(range(8, 15)), "tcp_frame": "r_tcp", "gripper": grip("r", 15)}}}
OBJECTS = {"place_empty_cup": ["cup"], "stack_blocks_two": ["block_a", "block_b"], "stack_blocks_three": ["block_a", "block_b", "block_c"],
           "place_container_plate": ["container"], "move_can_pot": ["can"]}  # in grasp order (Aloha configs: block_a = grasped first)


def groups(task, src):
    """{grasp-order string: episodes} from the gripper close events of the action (state index 7 = L, 15 = R)."""
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(src / "data/*/*.parquet")))); out = {}
    for e, g in d.groupby("episode_index"):
        A = np.stack(g["action"]); ev = []
        for arm, c in (("L", 7), ("R", 15)):
            cl = A[:, c] < 0.5; ev += [(int(i), arm) for i in np.flatnonzero(cl[1:] & ~cl[:-1]) + 1]
        out.setdefault("".join(a for _, a in sorted(ev)), []).append(int(e))
    return out


for task, names in OBJECTS.items():
    if only and task != only:
        continue
    abase = yaml.safe_load((ALOHA / f"{task}_base.yaml").read_text())
    aobj = {k: v for f in ALOHA.glob(f"{task}_*.yaml") if f.stem != f"{task}_base" for k, v in yaml.safe_load(f.read_text())["objects"].items()}
    root = DATA / "robotwin2_franka_pilot" / task
    base = {**copy.deepcopy(abase), "robot": robot, "camera": cam, "work_dir": str(run_dir / task / "rig")}
    base["source"] = {**abase["source"], "repo_id": f"local/robotwin2_franka_{task}", "root": str(root), "episodes": list(range(10))}
    (HERE / f"{task}_base.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    aloha_group = yaml.safe_load(next(f for f in sorted(ALOHA.glob(f"{task}_*.yaml")) if f.stem != f"{task}_base").read_text())
    for g, eps in groups(task, root).items():
        assert len(g) == len(names), (task, g)
        objs = {n: {"grasped_by": arm, "grasp_index": g[:i].count(arm), "proxy": aobj[n]["proxy"]} for i, (n, arm) in enumerate(zip(names, g))}
        c = copy.deepcopy(base); c["source"]["episodes"] = eps; c["objects"] = objs; c["work_dir"] = str(run_dir / task / g)
        c["variations"] = copy.deepcopy(aloha_group["variations"]); ot = c["variations"]["object_targets"]
        ot["positions_xy_m"] = "auto"; ot["source_positions_xy_m"] = {int(e): p for e, p in pos.get(task, {}).items()} or {}
        (HERE / f"{task}_{g}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        print(task, g, eps, "objects", {n: o["grasped_by"] for n, o in objs.items()}, "source positions", len(ot["source_positions_xy_m"]))
