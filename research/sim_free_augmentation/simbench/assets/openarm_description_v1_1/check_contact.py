"""Model contact on the 10 real Pringles demos (observation.state, every frame): v1.0 vs rail fix vs v1.1.
Per demo and model: coal minimum distance arm-body / arm-arm (pairs across owners; link0/link1 skipped on the arm side
only, since the body's own name contains "link0"), arm-to-body-camera distance, and the R10 signed column depth of each
gripper (hand + fingers vertices inside the body's z 0.30-0.60 m box; negative = inside; r10_replay10.py rule).
Real demos are diagnostic only (the real arm never touched the body). usage: python -I check_contact.py OUT.json"""
import copy, json, sys
from pathlib import Path
import numpy as np, pinocchio as pin
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1].parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.robot import Robot      # noqa: E402

out = Path(sys.argv[1]); ctx = Context(H.parents[1] / "configs/r10/openarm_pringles_railfix.yaml", out.parent / "work")
base = ctx.cfg["robot"]; V10 = "/home/stanley/Stanley_ws/lerobot_openarm/model"
def variant(urdf, dirs):  # URDF only: the R10 config's extra wrist-mount collision_attachments are dropped
    c = copy.deepcopy(base); c["urdf"] = urdf; c["package_dirs"] = dirs; c.pop("collision_attachments", None); return Robot(c, ctx.base)
MODELS = {"v1.0": variant(f"{V10}/openarm_description.urdf", [f"{V10}/meshes"]),
          "railfix": variant(base["urdf"], base["package_dirs"]),
          "v1.1": variant(str(H / "openarm_description.urdf"), [str(H)])}
R = {"models": {k: r.cfg["urdf"] for k, r in MODELS.items()}, "demos": {}}
prep = {}
for tag, r in MODELS.items():
    cm = r.col.copy(); cm.removeAllCollisionPairs(); names = [g.name for g in cm.geometryObjects]; own = r.col_arm; cat = []
    for i in range(len(own)):
        for j in range(i + 1, len(own)):
            if own[i] == own[j] or any(s in "".join(names[k] for k in (i, j) if own[k] != "B") for s in ("link0", "link1")): continue
            cm.addCollisionPair(pin.CollisionPair(i, j))
            o = {own[i], own[j]}; bn = names[i] if own[i] == "B" else names[j]
            cat.append("L-R" if o == {"L", "R"} else ("cam-" if bn == "openarm_body_camera_0" else "body-") + (o - {"B"}).pop())
    b = names.index("openarm_body_link0_0"); Vb = np.asarray(cm.geometryObjects[b].geometry.vertices())
    col = Vb[(Vb[:, 2] > .30) & (Vb[:, 2] < .60)]; lo, hi = col.min(0), col.max(0); lo[2], hi[2] = .30, .60
    grip = {s: [i for i, n in enumerate(names) if n.startswith(f"openarm_{ {'R': 'right', 'L': 'left'}[s]}_") and ("hand" in n or "finger" in n)] for s in "RL"}
    prep[tag] = dict(r=r, cm=cm, gd=pin.GeometryData(cm), cat=np.array(cat), b=b, lo=lo, hi=hi, grip=grip,
                     V={i: np.asarray(cm.geometryObjects[i].geometry.vertices()) for i in grip["R"] + grip["L"]})
    print(tag, "column box", np.round(lo, 3), np.round(hi, 3), "pairs", dict(zip(*np.unique(cat, return_counts=True))), flush=True)
for e in ctx.episodes():
    S = np.asarray(ctx.src.arrays(e)[0]); R["demos"][int(e)] = {}
    for tag, p in prep.items():
        r, cm, gd = p["r"], p["cm"], p["gd"]; sp = r.split(S); cats = sorted(set(p["cat"])); D = {c: [] for c in cats}; dep = {"R": [], "L": []}
        for t in range(len(S)):
            q = r.q_full({s: sp[s][t] for s in r.arms}, {s: sp["g" + s][t] for s in r.arms})
            pin.computeDistances(r.m, r.d, cm, gd, q); d = np.array([x.min_distance for x in gd.distanceResults])
            for c in cats: D[c].append(d[p["cat"] == c].min())
            Mb = gd.oMg[p["b"]]
            for s in "RL":
                P = np.vstack([p["V"][i] @ gd.oMg[i].rotation.T + gd.oMg[i].translation for i in p["grip"][s]]); pb = (P - Mb.translation) @ Mb.rotation
                ins = np.all((pb > p["lo"]) & (pb < p["hi"]), 1)
                dep[s].append(np.where(ins, -np.min(np.minimum(pb - p["lo"], p["hi"] - pb), 1), np.linalg.norm(np.maximum(0, np.maximum(p["lo"] - pb, pb - p["hi"])), axis=1)).min())
        R["demos"][int(e)][tag] = {**{c: {"min_mm": round(1e3 * float(np.min(v)), 1), "contact_frames": int((np.array(v) <= 1e-4).sum())} for c, v in D.items()},
                                   **{f"column_depth_{s}_mm": round(1e3 * float(np.min(v)), 1) for s, v in dep.items()},
                                   **{f"column_depth_{s}_frame": int(np.argmin(v)) for s, v in dep.items()}, "frames": len(S)}
        x = R["demos"][int(e)][tag]; print(e, tag, {k: (v["min_mm"], v["contact_frames"]) if isinstance(v, dict) else v for k, v in x.items()}, flush=True)
out.write_text(json.dumps(R, indent=1))
