"""Fix progress for the 50-task calibration report: the non-pass tasks of the broad test (B/results.json) rerun with later
rig_calib versions. Each run dir holds out_<task>/rig_calib.json, status.tsv, logs/. The LAST run dir is the current code;
earlier ones are shown for history. Writes B/report/progress.html (included near the top by calib_broad_report.py figs).
Same outcome rule as the broad test, plus "not converged" flags.
Usage: calib_fix_progress.py B NOTES.html LABEL=RUN_DIR [LABEL=RUN_DIR ...]   (oldest first; task list = B's non-pass tasks)"""
import json, sys
from pathlib import Path

COL = {"PASS": "#1a7f37", "SLOW": "#b7791f", "FLAGGED": "#2f6fbf", "SILENT": "#c0392b", "CRASH": "#6b6b6b", "RUNNING": "#999999", "QUEUED": "#bbbbbb", "not run": "#dddddd"}


def outcome(d):
    ag = d["rounds"][-1].get("agreement", 0); flag = d.get("held_out_contour_px", 9) > 2 or ag < 0.25 or not d.get("converged", True)
    return "FLAGGED" if flag else "SILENT" if d["final_mm"] > 3 else "PASS" if d["seconds"]["total"] <= 600 else "SLOW"


def result(V, t, current):
    f = V / f"out_{t}" / "rig_calib.json"
    st = dict(l.split("\t")[:2] for l in (V / "status.tsv").read_text().splitlines() if l.count("\t") >= 1) if (V / "status.tsv").exists() else {}
    if f.exists():
        d = json.loads(f.read_text()); ver = f" <small>(rig_calib {d['code']['rig_calib'][:6]}, recon {d['code']['recon'][:6]})</small>" if "code" in d else ""   # code hashes when recorded
        return outcome(d), round(d["final_mm"], 2), str(round(d["seconds"]["total"])) + ver
    if st.get(t) == "CRASH":
        return "CRASH", "", ""
    if not current or ((V / "tasks_cur.txt").exists() and t not in (V / "tasks_cur.txt").read_text().split()):
        return "not run", "", ""
    return ("RUNNING" if (V / "logs" / f"calib_{t}.log").exists() else "QUEUED"), "", ""


def cell(r):
    return f"<td><span style='color:{COL[r[0]]}'>●</span> {r[0]}</td><td>{r[1]}</td><td>{r[2]}</td>"


def main(B, notes, runs, stamp=""):
    old = {r["task"]: r for r in json.loads((B / "results.json").read_text())["tasks"]}
    tasks = [t for t, r in old.items() if r["outcome"] != "PASS"]
    tasks.sort(key=lambda t: list(old).index(t))
    res = {lab: {t: result(V, t, k == len(runs) - 1) for t in tasks} for k, (lab, V) in enumerate(runs)}
    cur_lab, cur_V = runs[-1]; cur = res[cur_lab]
    rows = "".join(f"<tr><td>{t}</td>{cell((old[t]['outcome'], old[t].get('final_mm', ''), old[t].get('seconds', '')))}" + "".join(cell(res[lab][t]) for lab, _ in runs) + "</tr>" for t in tasks)
    base = sum(r["outcome"] == "PASS" for r in old.values()); done = [t for t in tasks if cur[t][0] not in ("RUNNING", "QUEUED")]
    best = {t: next((res[lab][t] for lab, _ in reversed(runs) if res[lab][t][0] not in ("not run", "QUEUED", "RUNNING")), cur[t]) for t in tasks}
    n_pass = base + sum(best[t][0] == "PASS" for t in tasks); done = [t for t in tasks if best[t][0] not in ("RUNNING", "QUEUED", "not run")]
    head = "<tr><th rowspan=2>task</th><th colspan=3>broad test (v8)</th>" + "".join(f"<th colspan=3>{lab}{' (latest run)' if lab == cur_lab else ''}</th>" for lab, _ in runs) + "</tr><tr>" + "<th>outcome</th><th>mm</th><th>s</th>" * (len(runs) + 1) + "</tr>"
    html = (f"<h2>Fix progress (rerun of the {len(tasks)} non-pass tasks)</h2><p><b>Updated {stamp}.</b></p>"
            f"<p><b>{n_pass} / {len(old)} pass</b>, counting the {base} broad-test passes (not yet rerun on the new code) and, for each of the "
            f"{len(tasks)} reruns, its newest result ({len(done)} have one). Earlier columns are kept for history. "
            f"Version changes and evidence: <code>{cur_V / 'PROTOCOL.md'}</code>. These are development tasks (seen while fixing); the full "
            "50-task regression and unseen episodes (10–19) come after. Rerun timings are less clean than the broad test: other diagnostics "
            "ran on the same machine at times.</p>"
            f"<div style='overflow-x:auto'><table>{head}{rows}</table></div>" + (Path(notes).read_text() if notes else ""))
    (B / "report" / "progress.html").write_text(html); print(B / "report" / "progress.html", f"current {cur_lab}: PASS {n_pass}/{len(old)}, {len(done)}/{len(tasks)} done")


if __name__ == "__main__":
    import time
    main(Path(sys.argv[1]).resolve(), sys.argv[2] or None, [(a.split("=", 1)[0], Path(a.split("=", 1)[1]).resolve()) for a in sys.argv[3:]], time.strftime("%Y-%m-%d %H:%M %Z"))
