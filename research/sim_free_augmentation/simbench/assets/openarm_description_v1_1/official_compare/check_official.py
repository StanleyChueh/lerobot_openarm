"""Replay the 10 real Pringles demos (observation.state, every frame) through v1.0 (ours), v1.1 and the official
enactic openarm_description v1/default_bimanual (commit 80c6b27, visuals stripped). URDF geometry only.
Per model: right/left arm vs body min coal distance + which body part, contact frames, hand-hand distance, and the R10
column depth of each gripper (hand+finger vertices in the body column box, z 0.30-0.60). usage: python -I check_official.py OUT.json"""
import copy, json, sys
from pathlib import Path
import numpy as np, pinocchio as pin
SB = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation"); sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.robot import Robot      # noqa: E402
H = Path(__file__).resolve().parent; out = Path(sys.argv[1])
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", out.parent / "work"); base = ctx.cfg["robot"]
V10 = "/home/stanley/Stanley_ws/lerobot_openarm/model"; V11 = SB / "simbench/assets/openarm_description_v1_1"
def variant(urdf, dirs):
    c = copy.deepcopy(base); c["urdf"] = str(urdf); c["package_dirs"] = [str(d) for d in dirs]; c.pop("collision_attachments", None); return Robot(c, ctx.base)
MODELS = {"ours_v1.0": variant(f"{V10}/openarm_description.urdf", [f"{V10}/meshes"]), "ours_v1.1": variant(V11 / "openarm_description.urdf", [V11]),
          "official": variant(H / "official_v1_bimanual_novis.urdf", [H / "pkgs"])}
prep = {}
for tag, r in MODELS.items():
    cm = r.col.copy(); cm.removeAllCollisionPairs(); names = [g.name for g in cm.geometryObjects]; own = r.col_arm; cat = []
    for i in range(len(own)):
        for j in range(i + 1, len(own)):
            if own[i] == own[j] or any(s in "".join(names[k] for k in (i, j) if own[k] != "B") for s in ("link0", "link1")): continue
            cm.addCollisionPair(pin.CollisionPair(i, j)); o = {own[i], own[j]}; cat.append("L-R" if o == {"L", "R"} else "body-" + (o - {"B"}).pop())
    gd = pin.GeometryData(cm); pin.updateGeometryPlacements(r.m, r.d, cm, gd, pin.neutral(r.m))
    W = lambda i: np.asarray(cm.geometryObjects[i].geometry.vertices()) @ gd.oMg[i].rotation.T + gd.oMg[i].translation  # noqa: E731
    Bv = [i for i, s in enumerate(own) if s == "B" and "camera" not in names[i]]
    colg = [i for i in Bv if W(i)[:, 2].min() < .30 and W(i)[:, 2].max() > .60]; P = np.vstack([W(i) for i in colg])  # body part(s) spanning the column height
    Pz = P[(P[:, 2] > .30) & (P[:, 2] < .60)]; P = Pz if len(Pz) else P   # mesh body: vertices in range; convex box: its own extent
    lo, hi = P.min(0), P.max(0); lo[2], hi[2] = .30, .60
    grip = {s: [i for i, n in enumerate(names) if n.startswith(f"openarm_{ {'R': 'right', 'L': 'left'}[s]}_") and ("hand" in n or "finger" in n)] for s in "RL"}
    hv = np.asarray(cm.geometryObjects[[i for i in grip["R"] if "hand" in names[i]][0]].geometry.vertices())
    print(tag, "body parts", [names[i] for i in Bv], "column box", np.round(lo, 3).tolist(), np.round(hi, 3).tolist(), "right hand mesh extent (m)", np.round(hv.min(0), 4).tolist(), np.round(hv.max(0), 4).tolist(), flush=True)
    prep[tag] = dict(r=r, cm=cm, gd=gd, cat=np.array(cat), names=names, lo=lo, hi=hi, grip=grip, V={i: np.asarray(cm.geometryObjects[i].geometry.vertices()) for i in grip["R"] + grip["L"]})
R = {"official_commit": "80c6b2718353bf8aa48ac0e4f70f9bf384e0e1e9", "demos": {}}
for e in ctx.episodes():
    S = np.asarray(ctx.src.arrays(e)[0]); R["demos"][int(e)] = {}
    for tag, p in prep.items():
        r, cm, gd = p["r"], p["cm"], p["gd"]; sp = r.split(S); D = {c: [] for c in sorted(set(p["cat"]))}; part = {c: [] for c in D}; dep = {"R": [], "L": []}
        for t in range(len(S)):
            q = r.q_full({s: sp[s][t] for s in r.arms}, {s: sp["g" + s][t] for s in r.arms})
            pin.computeDistances(r.m, r.d, cm, gd, q); d = np.array([x.min_distance for x in gd.distanceResults])
            for c in D:
                k = np.flatnonzero(p["cat"] == c)[np.argmin(d[p["cat"] == c])]; D[c].append(d[k]); pr = cm.collisionPairs[int(k)]
                part[c].append(p["names"][pr.first] + " | " + p["names"][pr.second])
            for s in "RL":
                Pg = np.vstack([p["V"][i] @ gd.oMg[i].rotation.T + gd.oMg[i].translation for i in p["grip"][s]])
                ins = np.all((Pg > p["lo"]) & (Pg < p["hi"]), 1)
                dep[s].append(np.where(ins, -np.min(np.minimum(Pg - p["lo"], p["hi"] - Pg), 1), np.linalg.norm(np.maximum(0, np.maximum(p["lo"] - Pg, Pg - p["hi"])), axis=1)).min())
        x = {c: {"min_mm": round(1e3 * float(np.min(v)), 1), "contact_frames": int((np.array(v) <= 1e-4).sum()), "closest": part[c][int(np.argmin(v))], "frame": int(np.argmin(v))} for c, v in D.items()}
        x.update({f"column_depth_{s}_mm": round(1e3 * float(np.min(v)), 1) for s, v in dep.items()}); R["demos"][int(e)][tag] = x
        print(e, tag, {c: (v["min_mm"], v["contact_frames"], v["closest"]) if isinstance(v, dict) else v for c, v in x.items()}, flush=True)
out.write_text(json.dumps(R, indent=1))
