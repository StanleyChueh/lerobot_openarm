"""Model body clearance of real evaluation rollouts, per episode, for one or more robot models.

For each episode of a LeRobot eval dataset (observation.state = measured joints): the right gripper's close frame, the
right TCP xy there (nearest planned eval start -> placement name), and the minimum right-arm-to-body distance over the
episode (collision meshes, links 3..fingers) for every given model config, with its frame and part.
Usage: r09_eval_clearance.py OUT.json WORK_DIR EVAL_ROOT[,EVAL_ROOT...] NAME=CONFIG [NAME=CONFIG ...]"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

SB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402

out, work, roots = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
models = dict(a.split("=", 1) for a in sys.argv[4:])
EVAL = np.array(json.loads((SB.parent / "sfagen/results/v02/planned_targets.json").read_text())["eval_xy_m"])
NAMES = (["front-right"] * 4 + ["rear-right"] * 4 + ["rear-left"] * 3 + ["front-left"] * 5 + ["middle"] * 4) * 2  # measured can starts of the two v00 evals

M = {}
for name, cfg in models.items():
    ctx = Context(cfg, work); r = ctx.robot; cm = r.col.copy(); cm.removeAllCollisionPairs()
    n = [g.name for g in cm.geometryObjects]; b = n.index("openarm_body_link0_0")
    right = [i for i, x in enumerate(n) if x.startswith("openarm_right_") and "camera" not in x and not any(k in x for k in ("link0", "link1", "link2"))]
    for i in right:
        cm.addCollisionPair(pin.CollisionPair(b, i))
    M[name] = (r, cm, pin.GeometryData(cm), n)
r0 = next(iter(M.values()))[0]; gi = r0.grip["R"]["state_index"]; g = r0.grip["R"]

res = []
for root in roots:
    df = pd.read_parquet(sorted(Path(root).glob("data/*/*.parquet"))); tag = Path(root).name
    for e, d in df.groupby("episode_index"):
        S = np.stack(d.sort_values("frame_index")["observation.state"].to_numpy()).astype(float)
        closed = np.where((S[:, gi] - S[0, gi]) * np.sign(g.get("closed_raw", 0.0) - g["open_raw"]) > 0.2)[0]  # first 0.2 rad closing from the start
        tc = int(closed[0]) if len(closed) else None
        xy = r0.tcp_from_state(S[tc:tc + 1], "R")[0, :2, 3] if tc is not None else None
        k = int(np.argmin(np.linalg.norm(EVAL - xy, axis=1))) if xy is not None else None
        row = dict(dataset=tag, episode=int(e), frames=len(S), close_frame=tc, tcp_close_xy_cm=None if xy is None else np.round(100 * xy, 1).tolist(),
                   placement=None if k is None else NAMES[k], nearest_start_cm=None if k is None else round(100 * float(np.linalg.norm(EVAL[k] - xy)), 1))
        for name, (r, cm, cd, n) in M.items():
            sp = r.split(S); best = (9.0, None, None)
            for t in range(len(S)):
                q = r.q_full({s: sp[s][t] for s in r.arms}, {s: sp["g" + s][t] for s in r.arms})
                pin.updateGeometryPlacements(r.m, r.d, cm, cd, q)
                for p in range(len(cm.collisionPairs)):
                    dd = pin.computeDistance(cm, cd, p).min_distance
                    if dd < best[0]:
                        best = (dd, t, n[cm.collisionPairs[p].second])
            row[name] = dict(min_mm=round(1e3 * best[0], 1), frame=best[1], part=best[2].replace("openarm_right_", ""))
        res.append(row); print(tag[-40:], e, row["placement"], row["frames"], {k: row[k] for k in models})
Path(out).write_text(json.dumps(res, indent=1))
