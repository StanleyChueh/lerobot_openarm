"""Per-rig calibration result (calibgen_rig/PROTOCOL.md) for the 50-task report: each pool's camera against the gates, and
every task's outcome = its pool's outcome. Writes B/report/rig.html (included at the top of report.html by
calib_broad_report.py) and G/rig_results.json.
Usage: calib_rig_summary.py B G [OUT_NAME LABEL]   (e.g. rig_unseen.html "unseen episodes 10-19")"""
import json, sys, time
from pathlib import Path

B, G = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
OUT, LABEL = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("rig.html", "episodes 0-9, used during development")
pools = {l.split("\t")[0]: l.split("\t")[1].split() for l in (G / "pools.txt").read_text().splitlines() if l.strip()}
rows = {}
for p, tasks in pools.items():
    f = G / f"out_{p}" / "rig_calib.json"
    if not f.exists():
        rows[p] = {"pool": p, "tasks": tasks, "outcome": "PENDING"}; continue
    d = json.loads(f.read_text()); ag = d["rounds"][-1]["agreement"]; ho = d["held_out_contour_px"]; s = d["seconds"]["total"]
    flag = ho > 2 or ag < 0.25 or not d.get("converged", True)
    out = "FLAGGED" if flag else "SILENT" if d["final_mm"] > 3 else "PASS" if s <= 600 * len(tasks) else "SLOW"
    rows[p] = {"pool": p, "tasks": tasks, "outcome": out, "mm": round(d["final_mm"], 2), "px": round(d["final_px"], 2), "held_out_px": round(ho, 2),
               "agreement": round(ag, 3), "seconds": round(s), "s_per_task": round(s / len(tasks)), "attempts": len(d.get("attempts", [])),
               "refine_demos": [x[0].replace("setup_", "") for x in d["demos"]], "code": d.get("code"),
               "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))}
main = [p for p in pools if p.startswith("pool")]
task_out = {t: rows[p]["outcome"] for p in main for t in pools[p]}
n_pass = sum(o == "PASS" for o in task_out.values()); done = all(rows[p]["outcome"] != "PENDING" for p in main)
(G / "rig_results.json").write_text(json.dumps({"pools": rows, "tasks": task_out, "n_pass": n_pass, "n": len(task_out)}, indent=1))
COL = {"PASS": "#0aac23", "SLOW": "#fbb315", "FLAGGED": "#f18a59", "SILENT": "#dc3c3d", "CRASH": "#8a8a8a", "PENDING": "#bbbbbb"}
tr = "".join(f"<tr><td>{p}</td><td><span class='dot' style='color:{COL[r['outcome']]}'>●</span> {r['outcome']}</td><td>{r.get('mm', '')}</td><td>{r.get('held_out_px', '')}</td>"
             f"<td>{r.get('agreement', '')}</td><td>{r.get('seconds', '')}</td><td>{r.get('s_per_task', '')}</td><td>{', '.join(r['tasks'])}</td><td>{', '.join(r.get('refine_demos', []))}</td><td>{r.get('date', '')}</td></tr>"
             for p, r in rows.items())
html = (f"<h2>Per-rig calibration: {LABEL}</h2>"
        f"<p><b>{n_pass} / {len(task_out)} tasks pass</b>{'' if done else ' (pools still running)'}. One camera per rig, fitted from the demos of all tasks recorded on it (here: 10-task pools, "
        "every task in exactly one pool); a task passes when its pool's camera passes. Same gates as per task: ≤ 3 mm, not flagged, ≤ 600 s per task "
        "(pool wall time amortized over its tasks). No settings were added or changed for pooling. Pools and rules fixed before the runs: "
        f"<code>{G / 'PROTOCOL.md'}</code>. <i>hard2</i> pools only the two tasks that fail per task (a stress test, not counted in the 50).</p>"
        "<div style='overflow-x:auto'><table><tr><th>pool</th><th>outcome</th><th>mm</th><th>held-out px</th><th>agreement</th><th>wall s</th><th>s / task</th><th>tasks</th><th>demos used in refinement</th><th>finished</th></tr>"
        f"{tr}</table></div><p><b>Limits:</b> the screen and refinement use demos from the first 6 tasks of a pool (fixed budget: 6 demos, 400 frames); "
        "the other 4 tasks feed only the coarse search. All RoboTwin tasks share one head camera, so a rig camera is exactly right for every task here; "
        "a real rig whose camera moves between sessions needs one calibration per session. Errors are against RoboTwin's true camera (simulation).</p>")
(B / "report" / OUT).write_text(html); print(B / "report" / OUT, n_pass, "/", len(task_out), {p: r["outcome"] for p, r in rows.items()})
