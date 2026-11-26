"""R10: v05 (R08 collision-free planner, original gripper rail) vs the same run with only the rail fixed.

Same proposals, rules, margins, recon cache, camera calibration and N=100 selector; only the robot model differs. Shows
where the can may start (certified proposals and the N=100 selection) as dots on the body camera and in top view, the
proposals that flip pass/fail, and why proposals fail. Self-contained local HTML.
Usage: r10_railfix_compare.py BEFORE_RUN AFTER_RUN BEFORE_SELECTION AFTER_SELECTION CFG_ALL CFG_EXTRA OUT_DIR"""
import base64, collections, html, io, json, shutil, sys, tempfile
from pathlib import Path

import numpy as np, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

SB = Path(__file__).resolve().parents[1]; SF = SB.parent / "sfagen"; sys.path.insert(0, str(SF))
from sfagen.context import Context  # noqa: E402

before, after, sel_b, sel_a, cfg_all, cfg_extra, out = sys.argv[1:8]
before, after, out = Path(before), Path(after), Path(out); out.mkdir(parents=True, exist_ok=True)
CFG = {"all": yaml.safe_load(Path(cfg_all).read_text()), "extra": yaml.safe_load(Path(cfg_extra).read_text())}
SRC = {int(k): np.array(v, float) for k, v in CFG["all"]["variations"]["object_targets"]["source_positions_xy_m"].items()}
# measured v04 eval starts (lid detector on body frame 0, r09_eval_distribution.py; agrees with config source positions to 0.3-2 cm)
EVAL = np.array([r["xy_cm"] for r in json.loads((SB / "results/r09/eval_distribution/v00_v04_eval_starts.json").read_text())["datasets"]["v04"]["eval"]]) / 100
REAR_LEFT = np.array(json.loads((SB / "results/r08/stage1/stage1_metrics.json").read_text())["rear_left_starts_xy_m"])


def reason(v):
    if v["pass"]:
        return "pass"
    e = str(v.get("error", ""))
    if "no feasible clearance direction" in e and "body_link0" in e:
        return "arm within 20 mm of the body"
    if "no feasible clearance direction" in e:
        return "within 20 mm of other robot part / object"
    if "exceeds state limits" in e:
        return "repair needs a joint beyond its limit"
    return "other check (speed, IK, placement, schedule)"


def load(run):
    rows = {}
    for g in ("all", "extra"):
        ot = CFG[g]["variations"]["object_targets"]
        for f in sorted((run / g / "candidates").glob("ep*/checks.json")):
            e = int(f.parent.name[2:])
            for k, v in json.loads(f.read_text()).items():
                pos = np.array(ot["positions_xy_m"][int(k.rsplit("_", 1)[1])], float) if k.startswith("can_target") else SRC[e]
                rows[(g, e, k)] = dict(group=g, source=e, key=k, can=k.startswith("can_target"), pos=pos,
                                       ok=bool(v["pass"]), why=reason(v))
    return rows


B, A = load(before), load(after)
assert B.keys() == A.keys(), "runs propose different candidates"
SEL = {"before": json.loads(Path(sel_b).read_text())["selection"], "after": json.loads(Path(sel_a).read_text())["selection"]}


def targets(R):  # can positions -> certified by >= 1 source demo
    d = collections.defaultdict(bool)
    for r in R.values():
        if r["can"]:
            d[tuple(np.round(r["pos"], 4))] |= r["ok"]
    return d


TB, TA = targets(B), targets(A)


def spread(P):
    P = np.vstack([P, np.array(list(SRC.values()))])
    nn = [float(np.min(np.linalg.norm(P - p, axis=1))) * 100 for p in EVAL]
    return dict(x_range_cm=round(100 * float(np.ptp(P[:, 0])), 1), y_range_cm=round(100 * float(np.ptp(P[:, 1])), 1),
                hull_area_cm2=round(1e4 * ConvexHull(P).volume, 0), cells_3cm=len({tuple(np.round(p / .03).astype(int)) for p in P}),
                eval_nn_median_cm=round(float(np.median(nn)), 1), eval_nn_max_cm=round(max(nn), 1), eval_nn_over_3cm=sum(x > 3 for x in nn),
                rear_left_within_4cm=[int(np.sum(np.linalg.norm(P - s, axis=1) <= .04)) for s in REAR_LEFT])


S = {}
for tag, R, T in (("before", B, TB), ("after", A, TA)):
    P = np.array([s["pos"] for s in SEL[tag]])
    S[tag] = dict(candidates=len(R), certified=sum(r["ok"] for r in R.values()),
                  certified_can=sum(r["ok"] for r in R.values() if r["can"]),
                  target_positions=len(T), target_positions_certified=sum(T.values()),
                  selected=len(SEL[tag]), selection=spread(P), certified_positions=spread(np.array([p for p, o in T.items() if o])),
                  reasons=dict(collections.Counter(r["why"] for r in R.values())))
flips = dict(fail_to_pass=[k for k in B if not B[k]["ok"] and A[k]["ok"]], pass_to_fail=[k for k in B if B[k]["ok"] and not A[k]["ok"]])
newT = [p for p in TA if TA[p] and not TB[p]]; lostT = [p for p in TB if TB[p] and not TA[p]]
S["flips"] = {k: len(v) for k, v in flips.items()}; S["target_positions_newly_certified"] = len(newT); S["target_positions_lost"] = len(lostT)
(out / "compare.json").write_text(json.dumps(dict(summary=S, flips=[list(map(str, k)) for k in flips["fail_to_pass"]],
                                                  lost=[list(map(str, k)) for k in flips["pass_to_fail"]]), indent=1))

# body camera of the run (calibrated camera, table height, first frame of every real demo -> median plate)
tmp = Path(tempfile.mkdtemp())
for f in ("calibration.json", "table_height.json"):
    shutil.copy(after / "all" / f, tmp / f)
ctx = Context(cfg_all, tmp); cam, src = ctx.cam, ctx.src
plate = np.median(np.stack([src.decode(src.body, e)[0] for e in ctx.episodes()]), 0).astype(np.uint8)
Z = ctx.table_height + 0.23  # lid plane, as r09_eval_distribution.py


def uv(P):
    P = np.atleast_2d(P); return cam.project(np.c_[P, np.full(len(P), Z)])[0]


def fig_png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=100, bbox_inches="tight"); plt.close(fig); return base64.b64encode(b.getvalue()).decode()


srcP, ev = np.array(list(SRC.values())), EVAL


def panel(a, T, sel, title, top, new=(), lost=()):
    f = (lambda P: np.c_[np.atleast_2d(P)[:, 1], np.atleast_2d(P)[:, 0]]) if top else uv
    if not top:
        a.imshow(plate); a.set_xlim(0, cam.W); a.set_ylim(cam.H, 0); a.axis("off")
    bad = np.array([p for p, o in T.items() if not o]); ok = np.array([p for p, o in T.items() if o])
    if len(bad):
        q = f(bad); a.scatter(q[:, 0], q[:, 1], s=26, marker="x", c="#9aa0a6", lw=1.2, label=f"proposed, rejected ({len(bad)})")
    if len(ok):
        q = f(ok); a.scatter(q[:, 0], q[:, 1], s=60, facecolors="none", edgecolors="#2a9d8f", lw=1.6, label=f"proposed, certified ({len(ok)})")
    P = np.array([s["pos"] for s in sel]); q = f(P + np.random.default_rng(0).normal(0, .003, P.shape))
    a.scatter(q[:, 0], q[:, 1], s=16, c="#1d4ed8", alpha=.85, label=f"N=100 selected ({len(P)})", zorder=3)
    if len(new):
        q = f(np.array(new)); a.scatter(q[:, 0], q[:, 1], s=170, facecolors="none", edgecolors="#16a34a", lw=2.6, label=f"newly certified by rail fix ({len(new)})", zorder=4)
    if len(lost):
        q = f(np.array(lost)); a.scatter(q[:, 0], q[:, 1], s=170, facecolors="none", edgecolors="#dc2626", lw=2.6, label=f"no longer certified ({len(lost)})", zorder=4)
    q = f(srcP); a.scatter(q[:, 0], q[:, 1], s=230, marker="*", c="#f59e0b", edgecolors="k", label="10 real demos", zorder=5)
    q = f(ev); a.scatter(q[:, 0], q[:, 1], s=70, marker="X", c="#dc2626", edgecolors="w", label="20 v04 eval starts (measured)", zorder=5)
    if top:
        for i, p in enumerate(REAR_LEFT):
            a.add_patch(plt.Circle((p[1], p[0]), .04, fill=False, ec="#7c3aed", lw=1.8, label="4 cm around rear-left eval starts" if i == 0 else None))
        a.set_aspect("equal"); a.invert_xaxis(); a.grid(alpha=.3); a.set_xlabel("robot y (m), left ->"); a.set_ylabel("robot x (m)")
    a.set_title(title, fontsize=11); a.legend(fontsize=8, loc="lower left" if not top else "upper left", framealpha=.85)


imgs = {}
for top in (False, True):
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.6 if not top else 8.5), sharex=top, sharey=top)
    panel(ax[0], TB, SEL["before"], "Before: v05, original rail (84.1 mm half)", top)
    panel(ax[1], TA, SEL["after"], "After: same run, rail fixed (76.1 mm half)", top, newT, lostT)
    imgs["top" if top else "cam"] = fig_png(fig)

# why each can position is rejected (rail-fixed run): most common first-failing check over the source demos tried there
COL = {"arm within 20 mm of the body": "#dc2626", "repair needs a joint beyond its limit": "#f59e0b",
       "within 20 mm of other robot part / object": "#7c3aed", "other check (speed, IK, placement, schedule)": "#6b7280"}
why_pos = collections.defaultdict(collections.Counter)
for r in A.values():
    if r["can"]:
        why_pos[tuple(np.round(r["pos"], 4))][r["why"]] += 1
fig, a = plt.subplots(figsize=(8.5, 8.5)); top_reason = collections.Counter()
for p, c in why_pos.items():
    if c["pass"]:
        a.scatter(p[1], p[0], s=70, facecolors="none", edgecolors="#2a9d8f", lw=1.6)
        continue
    k = c.most_common(1)[0][0]; top_reason[k] += 1
    a.scatter(p[1], p[0], s=60, marker="s", c=COL[k], alpha=.85)
for k, col in COL.items():
    a.scatter([], [], s=60, marker="s", c=col, label=f"{k} ({top_reason[k]})")
a.scatter([], [], s=70, facecolors="none", edgecolors="#2a9d8f", label=f"certified ({sum(1 for c in why_pos.values() if c['pass'])})")
a.scatter(srcP[:, 1], srcP[:, 0], s=230, marker="*", c="#f59e0b", edgecolors="k", label="10 real demos", zorder=5)
a.scatter(ev[:, 1], ev[:, 0], s=70, marker="X", c="#111827", edgecolors="w", label="20 v04 eval starts (measured)", zorder=5)
a.set_aspect("equal"); a.grid(alpha=.3); a.set_xlabel("robot y (m), left ->"); a.set_ylabel("robot x (m)")
a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.08), ncol=2); a.set_title("Rail fixed: why each proposed can position is rejected", fontsize=11)
imgs["why"] = fig_png(fig); S["position_top_reason_after"] = dict(top_reason)

# per-source certified counts before/after
fig, a = plt.subplots(figsize=(8, 3.2)); xs = np.arange(10)
cb = [sum(r["ok"] for r in B.values() if r["source"] == e) for e in xs]; ca = [sum(r["ok"] for r in A.values() if r["source"] == e) for e in xs]
a.bar(xs - .2, cb, .4, color="#9aa0a6", label="before (original rail)"); a.bar(xs + .2, ca, .4, color="#2a9d8f", label="after (rail fixed)")
a.set_xticks(xs); a.set_xlabel("source demo"); a.set_ylabel("certified candidates"); a.legend(fontsize=8); a.grid(axis="y", alpha=.3)
imgs["src"] = fig_png(fig)

sb, sa = S["before"], S["after"]
row = lambda n, b, a_, u="": f"<tr><td>{n}</td><td>{b}{u}</td><td>{a_}{u}</td></tr>"  # noqa: E731
reasons = sorted(set(sb["reasons"]) | set(sa["reasons"]), key=lambda k: -sb["reasons"].get(k, 0))
tab = "".join([
    row("Candidates proposed (same set)", sb["candidates"], sa["candidates"]),
    row("Candidates certified (pass every check)", sb["certified"], sa["certified"]),
    row("Can positions proposed", sb["target_positions"], sa["target_positions"]),
    row("Can positions with ≥ 1 certified candidate", sb["target_positions_certified"], sa["target_positions_certified"]),
    row("Selected (N=100 selector)", sb["selected"], sa["selected"]),
    row("Selected + real: x range (toward/away from robot)", sb["selection"]["x_range_cm"], sa["selection"]["x_range_cm"], " cm"),
    row("Selected + real: y range (left–right)", sb["selection"]["y_range_cm"], sa["selection"]["y_range_cm"], " cm"),
    row("Selected + real: area covered (convex hull)", sb["selection"]["hull_area_cm2"], sa["selection"]["hull_area_cm2"], " cm²"),
    row("Selected + real: 3 cm cells occupied", sb["selection"]["cells_3cm"], sa["selection"]["cells_3cm"]),
    row("Eval start → nearest training position, median", sb["selection"]["eval_nn_median_cm"], sa["selection"]["eval_nn_median_cm"], " cm"),
    row("Eval start → nearest training position, max", sb["selection"]["eval_nn_max_cm"], sa["selection"]["eval_nn_max_cm"], " cm"),
    row("Eval starts with no training position within 3 cm", f'{sb["selection"]["eval_nn_over_3cm"]}/20', f'{sa["selection"]["eval_nn_over_3cm"]}/20'),
    row("Training positions within 4 cm of the 3 rear-left eval starts", sb["selection"]["rear_left_within_4cm"], sa["selection"]["rear_left_within_4cm"]),
])
rtab = "".join(row(html.escape(k), sb["reasons"].get(k, 0), sa["reasons"].get(k, 0)) for k in reasons)
d_cert = sa["certified"] - sb["certified"]
page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Rail Fix Distribution</title><style>
:root{{--bg:#f7f8f6;--fg:#1c2321;--mute:#5b6763;--card:#fff;--line:#d9dfdc;--acc:#2a9d8f}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141917;--fg:#e6ece9;--mute:#9aa8a3;--card:#1d2421;--line:#33403b;--acc:#5ccfbf;color-scheme:dark}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif;margin:0;padding:24px max(16px,env(safe-area-inset-right)) 48px max(16px,env(safe-area-inset-left))}}
main{{max-width:1180px;margin:auto;display:grid;gap:22px}} h1{{margin:0;font-size:1.6rem}} h2{{margin:0 0 8px;font-size:1.15rem}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;min-width:0}}
.big{{font-size:1.05rem}} .mute{{color:var(--mute);font-size:.9rem}} img{{max-width:100%;border-radius:6px;background:#fff}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%}} td,th{{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left}}
td:nth-child(n+2),th:nth-child(n+2){{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
</style></head><body><main>
<header><h1>Rail fix: where can the can start?</h1><p class=mute>v05 (R08 collision-free planner, 20 mm body margin) rerun with only the gripper rail fixed. Same proposals, rules, margins,
reconstruction, camera calibration and N=100 selector. Local only, no dataset built, nothing pushed.</p></header>
<section class="card big"><h2>Answer</h2><p>With the rail fixed, <b>{sa["certified"]}</b> of {sa["candidates"]} candidates pass (before: {sb["certified"]}, change {d_cert:+d}).
{len(newT)} can positions become usable and {len(lostT)} stop being usable. The selected set covers {sa["selection"]["hull_area_cm2"]:.0f} cm² (before {sb["selection"]["hull_area_cm2"]:.0f} cm²),
and the three rear-left eval starts have {sa["selection"]["rear_left_within_4cm"]} training positions within 4 cm (before {sb["selection"]["rear_left_within_4cm"]}). <b>The rail is not what makes the set narrow:</b> {S["position_top_reason_after"].get("arm within 20 mm of the body", 0)} of the
{sum(S["position_top_reason_after"].values())} rejected positions fail because the arm would pass within 20 mm of the body. That covers the whole band near the robot, including where real demos 2 and 8 were recorded,
which the real robot did without touching. A 20 mm margin on a model that is about 2 cm off removes exactly this band.</p></section>
<section class=card><h2>Body camera: every proposed can position</h2><p class=mute>Lid position (table + 23 cm) projected with the run's calibrated body camera onto the median first frame of the 10 real demos.
Grey x = rejected at every source demo, green ring = at least one certified candidate, blue dot = selected for the dataset (small jitter so overlapping picks stay visible).</p>
<img alt="Can positions on the body camera, before and after the rail fix" src="data:image/png;base64,{imgs["cam"]}"></section>
<section class=card><h2>Top view (same positions)</h2><img alt="Top view before and after" src="data:image/png;base64,{imgs["top"]}"></section>
<section class=card><h2>Why the distribution is narrow</h2><p class=mute>Each square is a proposed can position that no source demo could reach under the rules, coloured by the most common first-failing check there.</p>
<img alt="Rejection reason per can position" src="data:image/png;base64,{imgs["why"]}"></section>
<section class=card><h2>Numbers</h2><div class=tw><table><tr><th></th><th>Before (original rail)</th><th>After (rail fixed)</th></tr>{tab}</table></div>
<p class=mute>Pass→fail flips: {S["flips"]["pass_to_fail"]}; fail→pass flips: {S["flips"]["fail_to_pass"]} (same candidate keys in both runs).</p></section>
<section class=card><h2>Why candidates are rejected</h2><div class=tw><table><tr><th>Reason (first failing check)</th><th>Before</th><th>After</th></tr>{rtab}</table></div></section>
<section class=card><h2>Certified candidates per source demo</h2><img alt="Certified candidates per source demo" src="data:image/png;base64,{imgs["src"]}"></section>
<section class="card mute"><h2>What this does not show</h2><p>Certified means clear of the body by 20 mm in the model. The model still places the right arm about 2 cm closer to the body than the real
robot (R10 replay: demo 8 is 6.6 mm inside even with the rail fixed), so positions near the body remain blocked by a model error the rail fix does not touch.
Eval starts are the 20 real v04 evaluation starts measured on the body camera (±2 cm). Runs: <code>{html.escape(str(before))}</code> vs <code>{html.escape(str(after))}</code>; numbers in <code>compare.json</code>.</p></section>
</main></body></html>"""
(out / "index.html").write_text(page); print(out / "index.html"); print(json.dumps(S, indent=1))
