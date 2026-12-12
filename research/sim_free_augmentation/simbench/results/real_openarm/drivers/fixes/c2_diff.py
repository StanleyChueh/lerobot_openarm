"""F1 check C2: task_structure patterns + same-object candidates with --handover-ties ON vs OFF, every task. Writes c2_diff.json."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/sfagen")
from sfagen.autoconfig import task_structure
from sfagen.robot import Robot
R = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts")
jobs = [(t.name[6:], t / "cfg.yaml", R / "simbench_data/robotwin_all50" / t.name[6:]) for t in sorted((R / "simbench_runs/final_strict/run").glob("setup_*"))
        if (t / "cfg.yaml").exists() and (R / "simbench_data/robotwin_all50" / t.name[6:]).exists()]
jobs += [(t, R / f"simbench_runs/real_openarm/run/setup_{t}/cfg.yaml", R / f"simbench_data/openarm_real/{t}") for t in ("pringles_v01", "insertbattery_v03")]
out = {}
for name, cfg, root in jobs:
    robot = Robot(yaml.safe_load(open(cfg))["robot"])
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/*/*.parquet"))))
    eps = sorted(df.episode_index.unique().tolist())
    acts = {e: np.stack(df[df.episode_index == e].sort_values("frame_index")["action"].to_numpy()).astype(float) for e in eps}
    sts = {e: np.stack(df[df.episode_index == e].sort_values("frame_index")["observation.state"].to_numpy()).astype(float) for e in eps}
    tcps = {e: {s: robot.tcp_from_state(sts[e], s) for s in robot.gripper_events(acts[e])} for e in eps}
    res = {}
    for flag in (False, True):
        cand = {}; pat = task_structure(robot, acts, tcps=tcps, cand=cand, ties_close_first=flag)
        res[flag] = ({int(e): "".join(s for s, _ in p) for e, p in pat.items()}, {int(e): {int(k): list(v) for k, v in c.items()} for e, c in cand.items()})
    changed = sorted(e for e in res[False][0] if res[False][0][e] != res[True][0][e] or res[False][1].get(e) != res[True][1].get(e))
    out[name] = {"episodes": len(eps), "changed": changed, "off": {e: res[False][0][e] for e in changed}, "on": {e: res[True][0][e] for e in changed}}
    print(name, len(eps), "changed", changed, {e: (res[False][0][e], res[True][0][e]) for e in changed}, flush=True)
Path(__file__).with_name("c2_diff.json").write_text(json.dumps(out, indent=1))
print("tasks", len(out), "with changes", sum(bool(v["changed"]) for v in out.values()))
