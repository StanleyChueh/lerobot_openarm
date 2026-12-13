"""E2E-65 verdicts (PROTOCOL 2026-12-11 E2E-65). Per task: rc 0 + 10 episodes; every selected episode passed the in-pipeline
quality gate (checks.json 'quality', sfagen/quality.py, rule frozen in PROTOCOL); ghost check on the saved renders 0 fails
(no visible ring = not applicable); gen wall <= 900 s. Suite: median wall <= 600 s. Also reports the gate's rejection rate."""
import json, statistics, yaml; from pathlib import Path
rows = []
for d in sorted(Path("run").iterdir()):
    tf = d / "e2e_times.json"
    if not tf.exists():
        continue
    tm = json.loads(tf.read_text()); gc = json.loads((d / "ghost_check.json").read_text()) if (d / "ghost_check.json").exists() else {"episodes": []}
    sel = json.loads((d / "lazy_selection.json").read_text())["selection"] if (d / "lazy_selection.json").exists() else []
    q_ok = q_rej = q_tot = 0; sel_q = 0
    for cf in d.glob("cfg_*.yaml"):
        g = Path(yaml.safe_load(cf.read_text())["work_dir"]).name
        for ckf in (d / g / "candidates").glob("ep*/checks.json"):
            e = int(ckf.parent.name[2:])
            for k, ck in json.loads(ckf.read_text()).items():
                if "quality" in ck:
                    q_tot += 1; q_rej += not ck["quality"]["pass"]
                if any(r["group"] == g and r["source"] == e and r["key"] == k for r in sel):
                    sel_q += bool(ck.get("quality", {}).get("pass"))
    gf = sum(1 for e in gc["episodes"] if e["p95"] is not None and e["p95"] > 30)
    v = {"task": d.name, "rc": tm["rc"], "eps": len(sel), "wall_s": round(tm["gen_wall_s"]), "selected_quality_pass": sel_q, "ghost_fail": gf,
         "quality_checked": q_tot, "quality_rejected": q_rej}
    v["pass"] = tm["rc"] == 0 and len(sel) == 10 and sel_q == 10 and gf == 0 and tm["gen_wall_s"] <= 900
    rows.append(v); print(v)
med = statistics.median(r["wall_s"] for r in rows) if rows else None
out = {"tasks": rows, "n_pass": sum(r["pass"] for r in rows), "n": len(rows), "median_wall_s": med, "median_ok": med is not None and med <= 600}
Path("gate.json").write_text(json.dumps(out, indent=1)); print("PASS", out["n_pass"], "/", out["n"], "median wall", med)
