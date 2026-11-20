"""3D before/after view of a robot-model geometry fix (here: the OpenArm gripper rail). Writes one self-contained HTML.
Exports both models' gated collision meshes (vertex-clustered, the hand at full resolution), and for each requested real
frame both models' mesh placements and their closest body pair (distance + witness points), plus a per-demo table.
Option --text=FILE.json: page labels by element id suffix (kicker, h1, lede, bb, ba, lb, la; card="" hides the table card) and
`diff`, a regex of mesh names drawn as the before-model outline in "Both" (default the hand / rail).
Usage: r09_slidefix_view.py BEFORE.yaml AFTER.yaml WORK_DIR REAL_TABLE.json OUT.html EP:FRAME [EP:FRAME ...] [--text=FILE.json]"""
import json, sys
from pathlib import Path

import numpy as np
import pinocchio as pin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "sfagen"))
from r09_explainer_data import decimate  # noqa: E402
from sfagen.clearance import Clearance  # noqa: E402
from sfagen.context import Context  # noqa: E402

text = next((json.loads(Path(a[7:]).read_text()) for a in sys.argv if a.startswith("--text=")), None)
args = [a for a in sys.argv if not a.startswith("--")]
before, after, work, table, out = args[1:6]
frames = [tuple(map(int, a.split(":"))) for a in args[6:]]
D = dict(models={}, frames=[f"demo {e}, frame {t}" for e, t in frames], table=json.loads(Path(table).read_text()), text=text)
for tag, cfg in (("before", before), ("after", after)):
    ctx = Context(cfg, work); r = ctx.robot; cl = Clearance(r); names = [g.name for g in cl.cm.geometryObjects]
    gm = cl.cm.copy(); gm.removeAllCollisionPairs(); b = names.index("openarm_body_link0_0")
    right = [i for i, n in enumerate(names) if n.startswith("openarm_right_") and "camera" not in n and not any(k in n for k in ("link0", "link1", "link2"))]
    for i in right:
        gm.addCollisionPair(pin.CollisionPair(b, i))
    gd = pin.GeometryData(gm); meshes = []
    for g in cl.cm.geometryObjects:
        V = np.asarray(g.geometry.vertices()); F = np.array([[t[0], t[1], t[2]] for t in (g.geometry.tri_indices(j) for j in range(g.geometry.num_tris))], int)
        if "hand" not in g.name and "finger" not in g.name:
            V, F = decimate(V, F)
        meshes.append(dict(name=g.name, v=np.round(V, 5).ravel().tolist(), f=F.ravel().tolist()))
    poses = []
    for e, t in frames:
        st = np.asarray(ctx.src.arrays(e)[0]); sp = r.split(st)
        x = r.q_full({s: sp[s][t] for s in r.arms}, {s: sp["g" + s][t] for s in r.arms if "g" + s in sp})
        pin.updateGeometryPlacements(r.m, r.d, gm, gd, x)
        best = min(((pin.computeDistance(gm, gd, k).min_distance, k) for k in range(len(gm.collisionPairs))))
        res = gd.distanceResults[best[1]]
        poses.append(dict(g=[np.r_[M.translation, pin.Quaternion(M.rotation).coeffs()].round(5).tolist() for M in gd.oMg],
                          dist_mm=round(1000 * best[0], 1), part=names[gm.collisionPairs[best[1]].second],
                          wit=[np.round(res.getNearestPoint1(), 5).tolist(), np.round(res.getNearestPoint2(), 5).tolist()]))
    D["models"][tag] = dict(meshes=meshes, poses=poses)
page = (HERE / "r09_slidefix_template.html").read_text().replace("__DATA__", json.dumps(D, separators=(",", ":")))
Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(page); print(out, len(page) // 1024, "KB")
