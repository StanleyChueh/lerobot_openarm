"""Margin sweep summary: same 895 candidates (R10 rail-fix proposals, code 45ec17ef), body margin 20 / 10 / 5 mm.
Per margin: certified candidates, certified can positions (>= 1 source demo passes), 3 cm cells, Q=2-capped count,
rear-left coverage, rejection reasons; dots on the body camera (lid plane, as r10_railfix_compare.py) + top view.
usage: python -B analyze.py SWEEP_DIR OUT_DIR"""
import base64, collections, io, json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
SW, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SB = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/simbench")
sys.path.insert(0, str(SW / "code/research/sim_free_augmentation/sfagen"))
from sfagen.context import Context  # noqa: E402
CFG = {g: yaml.safe_load((SW / f"cfg/m20_{g}.yaml").read_text()) for g in ("all", "extra")}
SRC = {int(k): np.array(v, float) for k, v in CFG["all"]["variations"]["object_targets"]["source_positions_xy_m"].items()}
REAR_LEFT = np.array(json.loads((SB / "results/r08/stage1/stage1_metrics.json").read_text())["rear_left_starts_xy_m"])
MARGINS = ["m20", "m10", "m05"]; LABEL = {"m20": "20 mm (current)", "m10": "10 mm", "m05": "5 mm"}


def reason(v):
    if v["pass"]: return "pass"
    e = str(v.get("error", ""))
    if "no feasible clearance direction" in e and "body_link0" in e: return "arm too close to the body"
    if "no feasible clearance direction" in e: return "too close to other robot part / object"
    if "exceeds state limits" in e: return "repair needs a joint beyond its limit"
    if "swept" in e or v.get("swept_clearance"): return "swept clearance (other)"
    return "other check (speed, IK, placement, schedule)"


def load(run):
    rows = {}
    for g in ("all", "extra"):
        ot = CFG[g]["variations"]["object_targets"]
        for f in sorted((run / g / "candidates").glob("ep*/checks.json")):
            e = int(f.parent.name[2:])
            for k, v in json.loads(f.read_text()).items():
                pos = np.array(ot["positions_xy_m"][int(k.rsplit("_", 1)[1])], float) if k.startswith("can_target") else SRC[e]
                rows[(g, e, k)] = dict(can=k.startswith("can_target"), pos=pos, ok=bool(v["pass"]), why=reason(v))
    return rows


D = {m: load(SW / "run" / m) for m in MARGINS}
S = {}
allT = sorted({tuple(np.round(r["pos"], 4)) for r in D["m20"].values() if r["can"]})
cell = lambda p: tuple(np.floor(np.asarray(p) / .03).astype(int))  # noqa: E731
allcells = {cell(p) for p in allT}
for m in MARGINS:
    R = D[m]; T = collections.defaultdict(int)
    for r in R.values():
        if r["can"] and r["ok"]: T[tuple(np.round(r["pos"], 4))] += 1
    cert = [p for p in allT if T.get(p)]
    cells = collections.Counter(cell(p) for p in cert)
    S[m] = dict(candidates=len(R), certified=sum(r["ok"] for r in R.values()), certified_can=sum(r["ok"] for r in R.values() if r["can"]),
                target_positions=len(allT), target_positions_certified=len(cert), cells_3cm_proposed=len(allcells), cells_3cm_certified=len(cells),
                q2_capped=sum(min(c, 2) for c in cells.values()),
                rear_left_within_4cm=[int(sum(np.linalg.norm(np.array(p) - s) <= .04 for p in cert)) for s in REAR_LEFT],
                reasons=dict(collections.Counter(r["why"] for r in R.values())))
    S[m]["_cert"] = cert
assert D["m20"].keys() == D["m10"].keys() == D["m05"].keys(), "different candidate sets"
flip = {m: sum(1 for k in D["m20"] if not D["m20"][k]["ok"] and D[m][k]["ok"]) for m in ("m10", "m05")}
lost = {m: sum(1 for k in D["m20"] if D["m20"][k]["ok"] and not D[m][k]["ok"]) for m in ("m10", "m05")}

# body camera plate + projection (calibrated camera of the run, lid plane = table + 0.23 m as R10)
tmp = Path(tempfile.mkdtemp())
for f in ("calibration.json", "table_height.json"): shutil.copy(SW / "run/m20/all" / f, tmp / f)
ctx = Context(SW / "cfg/m20_all.yaml", tmp); cam, src = ctx.cam, ctx.src
plate = np.median(np.stack([src.decode(src.body, e)[0] for e in ctx.episodes()]), 0).astype(np.uint8); Z = ctx.table_height + 0.23
uv = lambda P: cam.project(np.c_[np.atleast_2d(P), np.full(len(np.atleast_2d(P)), Z)])[0]  # noqa: E731
fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), gridspec_kw={"height_ratios": [1, 0.95], "hspace": 0.12, "wspace": 0.04})
A = np.array(allT); srcP = np.array(list(SRC.values()))
for c, m in enumerate(MARGINS):
    cert = np.array(S[m]["_cert"]); rej = np.array([p for p in allT if p not in set(S[m]["_cert"])])
    a = axs[0, c]; a.imshow(plate); a.set_xlim(0, cam.W); a.set_ylim(cam.H, 0); a.axis("off")
    if len(rej): q = uv(rej); a.scatter(q[:, 0], q[:, 1], s=24, marker="x", c="#c9ccd1", lw=1.1, label=f"rejected ({len(rej)})")
    if len(cert): q = uv(cert); a.scatter(q[:, 0], q[:, 1], s=46, facecolors="none", edgecolors="#2a9d8f", lw=1.6, label=f"certified ({len(cert)})")
    q = uv(srcP); a.scatter(q[:, 0], q[:, 1], s=40, c="#d33333", marker="o", label="real demo starts (10)")
    a.set_title(f"body margin {LABEL[m]}\n{len(cert)}/{len(allT)} positions, {S[m]['cells_3cm_certified']}/{len(allcells)} cells of 3 cm", fontsize=10, loc="left")
    a.legend(loc="lower left", fontsize=7.5, framealpha=0.85)
    b = axs[1, c]; b.set_aspect("equal"); b.grid(color="#e6e8ec")
    if len(rej): b.scatter(rej[:, 1] * 100, rej[:, 0] * 100, s=20, marker="x", c="#c9ccd1", lw=1)
    if len(cert): b.scatter(cert[:, 1] * 100, cert[:, 0] * 100, s=40, facecolors="none", edgecolors="#2a9d8f", lw=1.5)
    b.scatter(srcP[:, 1] * 100, srcP[:, 0] * 100, s=34, c="#d33333"); b.invert_xaxis(); b.set_xlabel("y (cm, robot left ->)"); b.set_ylabel("x (cm, forward)" if c == 0 else "")
    for s in ("top", "right"): b.spines[s].set_visible(False)
fig.savefig(OUT / "margin_sweep_positions.png", dpi=110, bbox_inches="tight"); plt.close(fig)
for m in MARGINS: S[m].pop("_cert")
S["flips_vs_20mm"] = {"fail_to_pass": flip, "pass_to_fail": lost}
(OUT / "margin_sweep.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))
