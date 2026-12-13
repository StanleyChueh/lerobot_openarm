"""REP-1019 summary with the release rules (collect_results.py): setup pass = no G1-G4 failure and own time + rig share 56.9 s <= 900 s;
generation pass = gate.py; end-to-end = both. Writes summary.json and prints the registered verdict."""
import json, statistics
from pathlib import Path
E = Path(__file__).parent; SHARE = 56.9
setup = json.loads((E / "setup/results.json").read_text()) if (E / "setup/results.json").exists() else {}
gate = {r["task"]: r for r in json.loads((E / "gate.json").read_text())["tasks"]} if (E / "gate.json").exists() else {}
rows = []
for t in sorted(set(setup) | set(gate)):
    s = setup.get(t); g = gate.get(t)
    sp = None
    if s:
        sec = s["seconds"]; tot = sec["total_s"] - sec["rig_calibration_share_s"] + SHARE
        qf = [f for f in s["fail"] if not f.startswith("G5")]
        sp = {"pass": not qf and tot <= 900, "total_s": round(tot, 1), "quality_fail": qf}
    rows.append({"task": t, "setup": sp, "gen": g, "e2e_pass": bool(sp and sp["pass"] and g and g["pass"])})
n = 50; e2e = sum(r["e2e_pass"] for r in rows); gw = [r["gen"]["wall_s"] for r in rows if r["gen"]]
med = statistics.median(gw) if gw else None
verdict = ("nearly all" if e2e >= 48 else "most" if e2e >= 45 else "report failures") if med is not None and med <= 600 else "median time gate failed"
out = {"n_tasks": n, "rows_scored": len(rows), "setup_pass": sum(bool(r["setup"] and r["setup"]["pass"]) for r in rows),
       "gen_pass": sum(bool(r["gen"] and r["gen"]["pass"]) for r in rows), "e2e_pass": e2e, "gen_median_s": med,
       "registered_verdict": verdict, "failures": [r for r in rows if not r["e2e_pass"]], "rows": rows}
(E / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("setup_pass", "gen_pass", "e2e_pass", "gen_median_s", "registered_verdict")}), [r["task"] for r in out["failures"]])
