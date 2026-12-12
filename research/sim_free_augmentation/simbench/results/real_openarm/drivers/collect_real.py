"""Collect the OpenArm real-task results (setup time, generation speed, quality, resources) into real_results.json (PROTOCOL 12:25).
Same definitions as research/.../e2e_robotwin50/collect_results.py. Run in this folder after gen/gate.py."""
import glob, json
from pathlib import Path

H = Path(__file__).resolve().parent
rig = {l.split("\t")[0]: float(l.split("\t")[1]) for l in (H / "rig_seconds.tsv").read_text().splitlines() if l.strip()}
tasks = sorted(x for l in (H / "pools.txt").read_text().splitlines() for x in l.split("\t")[1].split())
share = sum(rig.values()) / len(tasks)
setup = json.loads((H / "run/results.json").read_text())
gate = {r["task"]: r for r in json.loads((H / "gen/gate.json").read_text())["tasks"]} if (H / "gen/gate.json").exists() else {}
calib = json.loads((H / "rig/rig_calib.json").read_text())


def peaks(unit):
    out = {}
    h = H / f"monitor/{unit}_host.log"
    if h.exists():
        v = [int(x.split()[1]) for x in h.read_text().splitlines() if len(x.split()) > 1 and x.split()[1].isdigit()]
        out["host_peak_gib"] = round(max(v) / 2**30, 2) if v else None
    g = H / f"monitor/{unit}_gpu.log"
    if g.exists():
        mem = {}
        for line in g.read_text().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 4:
                mem[p[1]] = max(mem.get(p[1], 0), int(p[3].split()[0]))
        out["gpu_peak_mib"] = mem
    return out


rows = []
for t in tasks:
    s = setup[t]["seconds"]; own = s["total_s"] - s["rig_calibration_share_s"]
    r = {"task": t, "setup": {"autoconfig_s": round(s["autoconfig_s"], 1), "preflight_s": round(s["preflight_s"], 1), "recon_s": round(s["recon_s"], 1),
                              "own_s": round(own, 1), "rig_share_s": round(share, 1), "total_s": round(own + share, 1),
                              "quality_fail": [f for f in setup[t]["fail"] if not f.startswith("G5")]}}
    r["setup"]["pass"] = not r["setup"]["quality_fail"] and r["setup"]["total_s"] <= 900
    g = gate.get(t)
    if g:
        d = H / "gen/run" / t
        ft = json.loads((d / "fast_timing.json").read_text()) if (d / "fast_timing.json").exists() else {}
        ls = json.loads((d / "lazy_selection.json").read_text()) if (d / "lazy_selection.json").exists() else {}
        gc = json.loads((d / "ghost_check.json").read_text()) if (d / "ghost_check.json").exists() else {"episodes": []}
        frames = sum(json.loads(Path(p).read_text())["total_frames"] for p in glob.glob(str(d / "*_export/dataset/meta/info.json")))
        r["gen"] = {**{k: g[k] for k in ("rc", "eps", "wall_s", "selected_quality_pass", "ghost_fail", "quality_checked", "quality_rejected", "pass")},
                    "s_per_episode": round(g["wall_s"] / g["eps"], 1) if g["eps"] else None, "frames": frames,
                    "planned": ls.get("planned_candidates"), "evaluated": ls.get("evaluated"), "passed_all_checks": ls.get("passed"),
                    "stages_s": {k: ft.get(k) for k in ("plan_setup", "plan_check", "render", "build", "verify")}, "workers": ft.get("workers"),
                    "ghost_scored": sum(e["p95"] is not None for e in gc["episodes"]), "ghost_not_applicable": sum(e["p95"] is None for e in gc["episodes"])}
    rows.append(r)
out = {"rig": {"tasks": tasks, "seconds": rig, "share_per_task_s": round(share, 1),
               "camera": {"held_out_contour_px": calib.get("held_out_contour_px"), "gate_px": 2.0, "converged": calib.get("converged"),
                          "attempts": [{k: a.get(k) for k in ("ok", "held_out_px", "agreement")} for a in calib.get("attempts", [])]},
               "plane": "FAIL: 0 free bottoms (rule table used)" if not (H / "rig_plane.json").exists() else json.loads((H / "rig_plane.json").read_text())},
       "resources": {u: peaks(u) for u in ("realA2", "realA4diag", "realG2")}, "rows": rows}
(H / "real_results.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)[:3000])
