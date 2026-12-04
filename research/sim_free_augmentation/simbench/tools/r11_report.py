"""R11 report: published v04 RoboTwin sets (R04 N=100, s1g) vs the R11 even-arena sets (Q=2 per 3 cm cell inside the
task's own spawn area), as dots on the head camera and in top view, plus how close a random benchmark spawn is to the
nearest training position (2,000 points sampled uniformly from the spawn area, the area the benchmark draws from).
Usage: r11_report.py RUN_DIR OUT_DIR TASK [TASK ...]   (R04 selections read from artifacts/simbench_runs/s1g/<task>)"""
import base64, html, io, json, os, sys
from pathlib import Path

import numpy as np, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "sfagen"))
import r11_arena as A  # noqa: E402
from sfagen.context import Context  # noqa: E402

run, out, tasks = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3:]; out.mkdir(parents=True, exist_ok=True)
S1G = run.parent / "s1g"; rng = np.random.default_rng(0)
# REPORT_SETS="name=run_dir;name=run_dir" compares other runs (default: v04 R04 vs this run as R11)
SETS = [x.split("=", 1) for x in os.environ["REPORT_SETS"].split(";")] if os.environ.get("REPORT_SETS") else [("v04 (R04, N=100)", S1G), ("R11 even arena (Q=2)", run)]


def spawn_samples(task, n=2000):
    lo = np.min(A.A["tasks"][task]["boxes"], 0)[:, 0]; hi = np.max(A.A["tasks"][task]["boxes"], 0)[:, 1]; P = []
    while len(P) < n:
        w = rng.uniform(lo, hi, (4 * n, 2)); P += list(w[A.inside(task, w)])
    return A.to_robot(np.array(P[:n]))


def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=95, bbox_inches="tight"); plt.close(fig); return base64.b64encode(b.getvalue()).decode()


rows, figs = [], []
for task in tasks:
    g1 = A.groups(task)[0]; cfg = yaml.safe_load((A.C / f"{task}_{g1}.yaml").read_text())
    src = np.array(list(cfg["variations"]["object_targets"]["source_positions_xy_m"].values()), float)
    cells = set(A.arena_cells(task)); E = spawn_samples(task)
    sets = {}
    for name, f in ((n, Path(d) / task / "selection.json") for n, d in SETS):
        if f.exists():
            sets[name] = np.array([s["pos"] for s in json.loads(f.read_text())["selection"]], float).reshape(-1, 2)
    stat = {}
    for name, P in sets.items():
        T = np.vstack([src, P]); nn = 100 * np.min(np.linalg.norm(E[:, None] - T[None], axis=2), 1)
        cnt = np.array([sum(A.cell(p) == c for p in T) for c in sorted(cells)])
        stat[name] = dict(synthetic=len(P), outside_arena=int(sum(A.cell(p) not in cells for p in P)), arena_cells=len(cells),
                          cells_empty=int((cnt == 0).sum()), cells_with_2=int((cnt >= 2).sum()),
                          nn_median=round(float(np.median(nn)), 1), nn_p95=round(float(np.percentile(nn, 95)), 1), nn_max=round(float(nn.max()), 1))
    rows.append((task, stat))
    # head camera of the task (rig calibration of the first group, median first frame of the 10 sources)
    ctx = Context(str(A.C / f"{task}_{g1}.yaml")); cam, sr = ctx.cam, ctx.src; z = ctx.table_height + 0.02
    plate = np.median(np.stack([sr.decode(sr.body, e)[0] for e in ctx.episodes()]), 0).astype(np.uint8)
    uv = lambda P: cam.project(np.c_[np.atleast_2d(P), np.full(len(np.atleast_2d(P)), z)])[0]  # noqa: E731
    fig, ax = plt.subplots(2, len(sets), figsize=(7.5 * len(sets), 12), squeeze=False)
    ccent = np.array(sorted(cells), float) * A.STEP
    for j, (name, P) in enumerate(sets.items()):
        a = ax[0, j]; a.imshow(plate); a.axis("off"); a.set_xlim(0, cam.W); a.set_ylim(cam.H, 0)
        q = uv(E[::8]); a.scatter(q[:, 0], q[:, 1], s=3, c="#facc15", alpha=.35, label="benchmark spawn area")
        q = uv(P); a.scatter(q[:, 0], q[:, 1], s=16, c="#2563eb", edgecolors="w", linewidths=.3, label=f"synthetic ({len(P)})")
        q = uv(src); a.scatter(q[:, 0], q[:, 1], s=170, marker="*", c="#f59e0b", edgecolors="k", label="10 source demos")
        a.legend(loc="lower left", fontsize=8); a.set_title(f"{task}: {name}", fontsize=11)
        b = ax[1, j]; T = np.vstack([src, P])
        cnt = {c: sum(A.cell(p) == c for p in T) for c in cells}
        sc = b.scatter(ccent[:, 1], ccent[:, 0], c=[min(cnt[c], 4) for c in sorted(cells)], marker="s", s=260, cmap="YlGnBu", vmin=0, vmax=4, edgecolors="#999", linewidths=.4)
        b.scatter(P[:, 1], P[:, 0], s=10, c="#dc2626", label="synthetic")
        b.scatter(src[:, 1], src[:, 0], s=150, marker="*", c="#f59e0b", edgecolors="k", label="source demos")
        b.set_aspect("equal"); b.invert_xaxis(); b.grid(alpha=.3); b.set_xlabel("robot y (m)"); b.set_ylabel("robot x (m)")
        b.legend(fontsize=8, loc="upper right"); b.set_title("episodes per 3 cm cell of the spawn area (squares; 4 = 4+)", fontsize=10)
        fig.colorbar(sc, ax=b, shrink=.7)
    figs.append((task, png(fig)))

hdr = ["synthetic episodes", "outside spawn area", "spawn-area cells", "empty cells", "cells with ≥ 2", "spawn → nearest training, median (cm)", "p95 (cm)", "max (cm)"]
keys = ["synthetic", "outside_arena", "arena_cells", "cells_empty", "cells_with_2", "nn_median", "nn_p95", "nn_max"]
tab = "".join(f"<tr><td rowspan={len(st)}><b>{t}</b></td>" + "</tr><tr>".join(f"<td>{html.escape(n)}</td>" + "".join(f"<td>{v[k]}</td>" for k in keys) for n, v in st.items()) + "</tr>" for t, st in rows)
imgs = "".join(f'<section class=card><h2>{t}</h2><img alt="{t} distribution" src="data:image/png;base64,{p}"></section>' for t, p in figs)
page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>RoboTwin Even Arena</title><style>
:root{{--bg:#f6f7f9;--fg:#1b2230;--mute:#5c6678;--card:#fff;--line:#d8dde6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#12161d;--fg:#e4e8ef;--mute:#9aa4b5;--card:#1b212b;--line:#323b49;color-scheme:dark}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif;margin:0;padding:24px max(16px,env(safe-area-inset-right)) 48px max(16px,env(safe-area-inset-left))}}
main{{max-width:1200px;margin:auto;display:grid;gap:20px}} .card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;min-width:0}}
h1{{margin:0;font-size:1.55rem}} h2{{margin:0 0 8px;font-size:1.1rem}} .mute{{color:var(--mute)}} img{{max-width:100%;background:#fff;border-radius:6px}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;font-size:.9rem}} td,th{{padding:5px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}} td:first-child,td:nth-child(2),th:first-child{{text-align:left}}
</style></head><body><main><header><h1>RoboTwin: even coverage of the spawn area</h1><p class=mute>v04 generation method (pipeline v1) for every task. R11 changes only where targets go and what is selected:
targets also fill 3 cm cells of the task's own spawn area that had fewer than 2 usable candidates, and the selector keeps Q=2 episodes per spawn-area cell (source demos count first), nothing outside the spawn area.
Spawn area from RoboTwin's envs/&lt;task&gt;.py; positions are the moved object's table x/y in the robot frame.</p></header>
<section class=card><h2>Numbers</h2><div class=tw><table><tr><th>task</th><th>set</th>{"".join(f"<th>{h}</th>" for h in hdr)}</tr>{tab}</table></div>
<p class=mute>“spawn → nearest training”: 2,000 object positions drawn uniformly from the spawn area (what the benchmark draws from), distance to the closest source or synthetic position. Holes left after the fill are cells no source demo can reach within the unchanged gates (12 cm shift, speed/acceleration vs the source, IK, placement).</p></section>
{imgs}</main></body></html>"""
(out / "index.html").write_text(page); (out / "summary.json").write_text(json.dumps(dict(rows), indent=1)); print(out / "index.html"); print(json.dumps(dict(rows), indent=1))
