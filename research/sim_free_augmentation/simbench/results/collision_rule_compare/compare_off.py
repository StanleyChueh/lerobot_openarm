"""Collision-aware (20 mm body margin, R10 setup) vs no body rule: same 895 candidates. For every candidate that passes
WITHOUT the rule but not with it, measure how close its arm gets to the body in the rail-fix model (mesh distance, column
depth of the gripper), classify, plot dots + right-gripper paths on the body camera, and write a demos json for an Isaac
replay of picked episodes. usage: python -B compare_off.py SWEEP_DIR OUT_DIR"""
import collections, json, shutil, sys, tempfile
from pathlib import Path
import cv2, numpy as np, pinocchio as pin, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
SW, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SW / "code/research/sim_free_augmentation/sfagen"))
from sfagen.context import Context  # noqa: E402
CFG = {g: yaml.safe_load((SW / f"cfg/m20_{g}.yaml").read_text()) for g in ("all", "extra")}
SRC = {int(k): np.array(v, float) for k, v in CFG["all"]["variations"]["object_targets"]["source_positions_xy_m"].items()}
tmp = Path(tempfile.mkdtemp())
for f in ("calibration.json", "table_height.json"): shutil.copy(SW / "run/m20/all" / f, tmp / f)
ctx = Context(SW / "cfg/m20_all.yaml", tmp); r = ctx.robot; cam = ctx.cam0  # the user's Isaac body_cam mount (fitted)
cm = r.col.copy(); cm.removeAllCollisionPairs(); gn = [g.name for g in cm.geometryObjects]
body = [i for i, s in enumerate(r.col_arm) if s == "B" and "openarm_body" in gn[i]]
arm = [i for i, n in enumerate(gn) if r.col_arm[i] in ("R", "L") and not any(k in n for k in ("link0", "link1", "link2"))]
for i in body:
    for j in arm: cm.addCollisionPair(pin.CollisionPair(min(i, j), max(i, j)))
gd = pin.GeometryData(cm); b0 = gn.index("openarm_body_link0_0"); Vb = np.asarray(cm.geometryObjects[b0].geometry.vertices())
C = Vb[(Vb[:, 2] > .3) & (Vb[:, 2] < .6)]; LO, HI = C.min(0)[:2], C.max(0)[:2]
grip = list(arm)  # depth over every arm part (links 3-7, hand, fingers, both arms), not only the gripper


def body_gap(S):
    """min over frames: mesh distance arm<->body (mm, 0 = touching) and deepest arm-part column depth (mm, <0 inside)."""
    sp = r.split(S); dmin, depth, fr = np.inf, np.inf, 0
    for t in range(0, len(S), 2):
        q = r.q_full({a: sp[a][t] for a in r.arms}, {a: sp["g" + a][t] for a in r.arms}); pin.computeDistances(r.m, r.d, cm, gd, q)
        d = min(x.min_distance for x in gd.distanceResults)
        G = np.vstack([np.asarray(cm.geometryObjects[i].geometry.vertices()) @ gd.oMg[i].rotation.T + gd.oMg[i].translation for i in grip])[:, :2]
        ins = np.all((G > LO) & (G < HI), 1)
        dep = float(np.where(ins, -np.min(np.minimum(G - LO, HI - G), 1), np.linalg.norm(np.maximum(0, np.maximum(LO - G, G - HI)), axis=1)).min())
        if dep < depth: depth, fr = dep, t
        dmin = min(dmin, d)
    return 1e3 * dmin, 1e3 * depth, fr


def load(tag):
    rows = {}
    for g in ("all", "extra"):
        ot = CFG[g]["variations"]["object_targets"]
        for f in sorted((SW / "run" / tag / g / "candidates").glob("ep*/checks.json")):
            e = int(f.parent.name[2:])
            for k, v in json.loads(f.read_text()).items():
                pos = np.array(ot["positions_xy_m"][int(k.rsplit("_", 1)[1])], float) if k.startswith("can_target") else SRC[e]
                rows[(g, e, k)] = dict(can=k.startswith("can_target"), pos=pos, ok=bool(v["pass"]), npz=f.parent / f"{k}.npz", err=str(v.get("error", ""))[:160])
    return rows


ON, OFF = load("m20"), load("off")
assert ON.keys() == OFF.keys()
gained = [k for k in OFF if OFF[k]["ok"] and not ON[k]["ok"]]; lost = [k for k in OFF if ON[k]["ok"] and not OFF[k]["ok"]]
print("certified with rule", sum(v["ok"] for v in ON.values()), "without", sum(v["ok"] for v in OFF.values()), "gained", len(gained), "lost", len(lost), flush=True)
G = []
for k in gained:
    S = np.load(OFF[k]["npz"])["state"]; d, dep, fr = body_gap(S)
    cls = "deep: arm > 10 mm inside the body" if dep < -10 else ("shallow: arm 0-10 mm inside (model-error range)" if dep < 0 else ("touching another part" if d <= 0.05 else "clear but < 20 mm"))
    G.append(dict(key=list(map(str, k)), pos_cm=(OFF[k]["pos"] * 100).round(1).tolist(), mesh_dist_mm=round(d, 1), column_depth_mm=round(dep, 1), frame=fr, cls=cls))
cnt = collections.Counter(g["cls"] for g in G); print(dict(cnt), flush=True)
# certified on positions
def certpos(R): return {tuple(np.round(v["pos"], 4)) for v in R.values() if v["can"] and v["ok"]}
P_on, P_off = certpos(ON), certpos(OFF); allP = {tuple(np.round(v["pos"], 4)) for v in ON.values() if v["can"]}
cell = lambda p: tuple(np.floor(np.asarray(p) / .03).astype(int))  # noqa: E731
pos_cls = {}
for g in G:
    p = tuple(np.round(np.array(g["pos_cm"]) / 100, 4)); order = ["clear but < 20 mm", "touching another part", "shallow: arm 0-10 mm inside (model-error range)", "deep: arm > 10 mm inside the body"]
    if p not in P_on and g["key"][2].startswith("can_target"):
        pos_cls[p] = min([pos_cls.get(p, order[-1]), g["cls"]], key=order.index)  # best (least deep) gained episode at that position
S_ = {"with_rule": dict(certified=sum(v["ok"] for v in ON.values()), positions=len(P_on), cells=len({cell(p) for p in P_on})),
      "without_rule": dict(certified=sum(v["ok"] for v in OFF.values()), positions=len(P_off), cells=len({cell(p) for p in P_off})),
      "proposed_positions": len(allP), "proposed_cells": len({cell(p) for p in allP}), "gained_episodes": len(gained), "lost_episodes": len(lost),
      "gained_by_class": dict(cnt), "gained_positions_by_best_class": dict(collections.Counter(pos_cls.values())), "gained": G}
(OUT / "collision_rule_compare.json").write_text(json.dumps(S_, indent=1))
# ---- figure: dots on body cam + top view
plate = np.median(np.stack([ctx.src.decode(ctx.src.body, e)[0] for e in ctx.episodes()]), 0).astype(np.uint8); Z = ctx.table_height + 0.23
uv = lambda P: cam.project(np.c_[np.atleast_2d(P), np.full(len(np.atleast_2d(P)), Z)])[0]  # noqa: E731
COLS = {"clear but < 20 mm": "#2f9e44", "touching another part": "#8c6bb1", "shallow: arm 0-10 mm inside (model-error range)": "#e8a33d", "deep: arm > 10 mm inside the body": "#d33333"}
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.33, 1], "wspace": 0.05})
for a, top in ((axs[0], False), (axs[1], True)):
    f = (lambda P: np.c_[np.atleast_2d(P)[:, 1] * 100, np.atleast_2d(P)[:, 0] * 100]) if top else uv
    if not top: a.imshow(plate); a.set_xlim(0, cam.W); a.set_ylim(cam.H, 0); a.axis("off")
    rej = np.array([p for p in allP if p not in P_on and p not in pos_cls])
    if len(rej): q = f(rej); a.scatter(q[:, 0], q[:, 1], s=20, marker="x", c="#c9ccd1", lw=1, label=f"rejected either way ({len(rej)})")
    q = f(np.array(sorted(P_on))); a.scatter(q[:, 0], q[:, 1], s=55, facecolors="none", edgecolors="#2f5ea8", lw=1.6, label=f"certified WITH the body rule ({len(P_on)})")
    for c, col in COLS.items():
        P = np.array([p for p, v in pos_cls.items() if v == c])
        if len(P): q = f(P); a.scatter(q[:, 0], q[:, 1], s=34, c=col, label=f"only WITHOUT: {c} ({len(P)})")
    q = f(np.array(list(SRC.values()))); a.scatter(q[:, 0], q[:, 1], s=60, c="k", marker="*", label="real demo starts (10)")
    if top:
        a.set_aspect("equal"); a.grid(color="#e6e8ec"); a.invert_xaxis(); a.set_xlabel("y (cm, robot left ->)"); a.set_ylabel("x (cm, forward)")
        for s in ("top", "right"): a.spines[s].set_visible(False)
axs[0].legend(loc="lower left", fontsize=7.2, framealpha=0.9); fig.savefig(OUT / "collision_rule_positions.png", dpi=110, bbox_inches="tight"); plt.close(fig)
# ---- right-gripper paths on the body camera for gained episodes (coloured by class) + certified paths (blue, thin)
im = plate.copy().astype(np.float32) * 0.75 + 255 * 0.25; im = im.astype(np.uint8); tcp = r.tcp["R"]
def path(S):
    sp = r.split(S); out = []
    for t in range(0, len(S), 3):
        r.fk({a: sp[a][t] for a in r.arms}); out.append(r.frame(tcp)[:3, 3])
    return cam.project(np.array(out))[0]
rng = np.random.default_rng(0)
cert_keys = [k for k in ON if ON[k]["ok"] and ON[k]["npz"].exists()]
for k in rng.choice(len(cert_keys), min(25, len(cert_keys)), replace=False):
    u = path(np.load(ON[cert_keys[k]]["npz"])["state"]); cv2.polylines(im, [u.astype(np.int32)], False, (47, 94, 168), 1, cv2.LINE_AA)
hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))  # noqa: E731
for g in sorted(G, key=lambda g: -g["column_depth_mm"])[:60]:
    k = tuple([g["key"][0], int(g["key"][1]), g["key"][2]]); u = path(np.load(OFF[k]["npz"])["state"])
    cv2.polylines(im, [u.astype(np.int32)], False, hexrgb(COLS[g["cls"]]), 2, cv2.LINE_AA)
cv2.imwrite(str(OUT / "collision_rule_paths.jpg"), cv2.cvtColor(cv2.resize(im, None, fx=1.5, fy=1.5), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
# ---- Isaac replay picks: deepest gained, a shallow (model-error range) gained, one certified control
deep = min(G, key=lambda g: g["column_depth_mm"]); shallow = [g for g in G if -10 <= g["column_depth_mm"] < 0]
shallow = min(shallow, key=lambda g: abs(g["column_depth_mm"] + 5)) if shallow else None
ctrl = cert_keys[0]
picks = [("deep", tuple([deep["key"][0], int(deep["key"][1]), deep["key"][2]]), OFF), ("shallow", tuple([shallow["key"][0], int(shallow["key"][1]), shallow["key"][2]]), OFF) if shallow else None, ("certified", ctrl, ON)]
D = {"source": "synthetic candidates, margin sweep (no body rule) vs 20 mm", "fps": 30, "episodes": [], "picks": {},
     "names": json.load(open("/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/simbench/results/r10/isaac_replay/demos.json"))["names"]}
for i, p in enumerate([p for p in picks if p]):
    tag, k, R = p; z = np.load(R[k]["npz"]); E = 1000 + i
    D["episodes"].append(dict(episode=E, state=z["state"].tolist(), action=z["action"].tolist())); D["picks"][str(E)] = dict(tag=tag, key=list(map(str, k)), pos_cm=(R[k]["pos"] * 100).round(1).tolist())
(OUT / "replay_picks.json").write_text(json.dumps(D)) if not (OUT / "replay_picks.json").exists() else None  # keep the replayed picks; print("picks", D["picks"], flush=True)
