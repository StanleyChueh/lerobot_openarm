# Collect per-task RoboTwin-50 E2E results (setup, generation, by-eye) into one JSON for the results page.
import json, glob, re, statistics
from pathlib import Path
R = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs")
SHARE = 56.9
setup = json.loads((R / "final_strict/run/results.json").read_text())
setup["put_bottles_dustbin"] = json.loads((R / "final_strict/run_r67/results.json").read_text())["put_bottles_dustbin"]
gate = {r["task"]: dict(r, run="r65e2e") for r in json.loads((R / "r65e2e/gate.json").read_text())["tasks"]}
for r in json.loads((R / "r67oom/gate.json").read_text())["tasks"]:
    gate[r["task"]] = dict(r, run="r67oom")
eye = {}
for l in (R / "r66prev/review_all/user_verdicts_20261212.txt").read_text().splitlines():
    if ":" in l and not l.startswith("#"):
        t, v = l.split(":", 1); eye[t.strip()] = {"verdict": v.strip().split(" ")[0], "note": v.split("-", 1)[1].strip() if " - " in v else "", "episodes_viewed": 3}
eye["put_bottles_dustbin"] = {"verdict": "OK", "note": "", "episodes_viewed": 10}
rows = []
for t in sorted(setup):
    s = setup[t]; sec = s["seconds"]; g = gate.get(t)
    own = sec["total_s"] - sec["rig_calibration_share_s"]
    demos = s.get("demos", []); objs = [o for d in demos for o in d.get("objects", [])]
    row = {"task": t,
           "setup": {"demos": len(demos), "objects": len(objs),
                     "proxies": sorted({o.get("proxy") for o in objs if o.get("proxy")}),
                     "quality_fail": [f for f in s["fail"] if not f.startswith("G5")],
                     "autoconfig_s": round(sec["autoconfig_s"], 1), "preflight_s": round(sec["preflight_s"], 1),
                     "recon_s": round(sec["recon_s"], 1), "rig_share_s": SHARE, "total_s": round(own + SHARE, 1)}}
    row["setup"]["pass"] = not row["setup"]["quality_fail"] and row["setup"]["total_s"] <= 900
    if g:
        d = R / g["run"] / "run" / t
        ft = json.loads((d / "fast_timing.json").read_text()) if (d / "fast_timing.json").exists() else {}
        ls = json.loads((d / "lazy_selection.json").read_text()) if (d / "lazy_selection.json").exists() else {}
        frames = 0
        for info in glob.glob(str(d / "*_export/dataset/meta/info.json")):
            frames += json.loads(Path(info).read_text())["total_frames"]
        row["gen"] = {"run": g["run"], "rc": g["rc"], "episodes": g["eps"], "wall_s": g["wall_s"], "quality_pass": g["selected_quality_pass"],
                      "ghost_fail": g["ghost_fail"], "quality_checked": g["quality_checked"], "quality_rejected": g["quality_rejected"],
                      "pass": g["pass"], "frames": frames,
                      "planned": ls.get("planned_candidates"), "evaluated": ls.get("evaluated"), "kinematic_pass": ls.get("passed"),
                      "stages_s": {k: ft.get(k) for k in ("plan_setup", "plan_check", "render", "build", "verify")},
                      "workers": ft.get("workers")}
    row["eye"] = eye.get(t)
    rows.append(row)
st = [r["setup"]["total_s"] for r in rows]; gw = [r["gen"]["wall_s"] for r in rows if "gen" in r]
summ = {"tasks": len(rows), "setup_pass": sum(r["setup"]["pass"] for r in rows), "setup_median_s": statistics.median(st), "setup_max_s": max(st),
        "gen_pass": sum(r.get("gen", {}).get("pass", False) for r in rows), "gen_median_s": statistics.median(gw), "gen_max_s": max(gw),
        "eye_ok": sum(1 for r in rows if (r["eye"] or {}).get("verdict") == "OK"), "eye_graded": sum(1 for r in rows if r["eye"]),
        "episodes": sum(r.get("gen", {}).get("episodes", 0) for r in rows if r.get("gen", {}).get("pass")),
        "frames": sum(r.get("gen", {}).get("frames", 0) for r in rows if r.get("gen", {}).get("pass")),
        "quality_checked": sum(r.get("gen", {}).get("quality_checked", 0) for r in rows), "quality_rejected": sum(r.get("gen", {}).get("quality_rejected", 0) for r in rows)}
out = {"generated": "2026-12-12", "code": "ce21a69 (tag sfagen-v1.3-rc)", "summary": summ, "rows": rows}
Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/simbench/results/e2e_robotwin50/results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(summ, indent=1))
