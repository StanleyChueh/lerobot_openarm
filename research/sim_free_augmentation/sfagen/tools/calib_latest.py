"""Latest status of every task of the 50-task calibration test: for each task, the newest finished result over the broad
test (B/results.json) and later rerun dirs (oldest first; each holds out_<task>/rig_calib.json). Same outcome rule as
summarize.py, plus "not converged" flags. Writes B/latest.json (results.json schema + run label, out dir, finish date,
code hashes) for calib_broad_report.py.
Usage: calib_latest.py B LABEL=RUN_DIR [LABEL=RUN_DIR ...]"""
import json, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calib_fix_progress import outcome

B = Path(sys.argv[1]).resolve(); runs = [(a.split("=", 1)[0], Path(a.split("=", 1)[1]).resolve()) for a in sys.argv[2:]]


def wilson(k, n, z=1.96):   # as calibgen_all50/summarize.py (a script: importing it would rewrite results.json)
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


from calib_broad_report import task_paths   # noqa: E402

R = json.loads((B / "results.json").read_text()); rows = []
for r in R["tasks"]:
    t = r["task"]; f = task_paths(B, t)[0] / "rig_calib.json"
    new = {**r, "run": "broad test (v8)", "dir": str(f.parent), "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime)) if f.exists() else ""}
    for lab, V in runs:                                      # newest run with a finished result wins
        g = V / f"out_{t}" / "rig_calib.json"
        if g.exists():
            d = json.loads(g.read_text()); ag = d["rounds"][-1].get("agreement", 0); o = outcome(d)
            new = {"task": t, "outcome": o, "final_mm": round(d["final_mm"], 2), "final_px": round(d["final_px"], 2), "seconds": round(d["seconds"]["total"]),
                   "held_out_px": round(d["held_out_contour_px"], 2), "agreement": round(ag, 3), "false_alarm": o == "FLAGGED" and d["final_mm"] <= 3,
                   "converged": d.get("converged", True), "run": lab, "dir": str(g.parent), "code": d.get("code"),
                   "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(g.stat().st_mtime))}
    rows.append(new)
n = len(rows); cnt = {k: sum(r["outcome"] == k for r in rows) for k in ("PASS", "SLOW", "FLAGGED", "SILENT", "CRASH")}
mms = sorted(r["final_mm"] for r in rows if "final_mm" in r); secs = sorted(r["seconds"] for r in rows if "seconds" in r)
q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))] if v else None   # noqa: E731  (as summarize.py)
summ = {"n": n, "counts": cnt, "wilson95": {k: wilson(v, n) for k, v in cnt.items()}, "median_mm": q(mms, 0.5), "p90_mm": q(mms, 0.9),
        "median_s": q(secs, 0.5), "p90_s": q(secs, 0.9), "pending": [], "false_alarms": sum(r.get("false_alarm", False) for r in rows),
        "updated": time.strftime("%Y-%m-%d %H:%M %Z")}
assert n == len(R["tasks"]) and len({r["task"] for r in rows}) == n
(B / "latest.json").write_text(json.dumps({"summary": summ, "tasks": rows}, indent=1)); print(B / "latest.json", cnt)
