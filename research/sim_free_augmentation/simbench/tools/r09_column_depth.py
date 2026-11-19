"""Signed gap between the right gripper (hand + fingers, mesh vertices) and the body column (60 mm box, z 0.30-0.60 m in
the body frame): negative = how deep the model puts the gripper inside the column. Per episode minimum, for real demos
and eval rollouts, so penetration depth can be compared with observed real contact.
Usage: r09_column_depth.py CONFIG WORK_DIR OUT.json DATASET_ROOT[,DATASET_ROOT...]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pinocchio as pin
SB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
cfg, work, out, roots = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
ctx = Context(cfg, work); r = ctx.robot; G = r.col.geometryObjects; names = [g.name for g in G]; gd = pin.GeometryData(r.col)
grip = [i for i, n in enumerate(names) if n.startswith("openarm_right_") and ("hand" in n or "finger" in n)]
body = names.index("openarm_body_link0_0"); V = {i: np.asarray(G[i].geometry.vertices()) for i in grip + [body]}
col = V[body][(V[body][:, 2] > .30) & (V[body][:, 2] < .60)]; lo, hi = col.min(0), col.max(0); lo[2], hi[2] = .30, .60
res = []
for root in roots:
    df = pd.read_parquet(sorted(Path(root).glob("data/*/*.parquet")))
    for e, d in df.groupby("episode_index"):
        S = np.stack(d.sort_values("frame_index")["observation.state"].to_numpy()).astype(float); sp = r.split(S); best = (9.0, None)
        for t in range(len(S)):
            pin.updateGeometryPlacements(r.m, r.d, r.col, gd, r.q_full({s: sp[s][t] for s in r.arms}, {s: sp["g" + s][t] for s in r.arms}))
            Mb = gd.oMg[body]; P = np.vstack([V[i] @ gd.oMg[i].rotation.T + gd.oMg[i].translation for i in grip]); pb = (P - Mb.translation) @ Mb.rotation
            ins = np.all((pb > lo) & (pb < hi), 1); g = np.where(ins, -np.min(np.minimum(pb - lo, hi - pb), 1), np.linalg.norm(np.maximum(0, np.maximum(lo - pb, pb - hi)), axis=1)).min()
            if g < best[0]: best = (g, t)
        res.append(dict(dataset=Path(root).name, episode=int(e), column_gap_mm=round(1e3 * best[0], 1), frame=best[1]))
        print(Path(root).name[-30:], e, res[-1]["column_gap_mm"], best[1])
Path(out).write_text(json.dumps(res, indent=1))
