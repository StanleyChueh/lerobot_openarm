"""P0-4 per-task generation cost (informative): wall, episodes, CPU core-hours, peak RAM, peak/mean GPU memory and util.
Task window = [e2e_times.json mtime - gen_wall_s, mtime] (generation only; the ghost check after it is reported separately).
Reads resources.csv (resmon.sh, 5 s samples). Writes cost.json + cost.md."""
import csv, json, os
from pathlib import Path

E = Path(__file__).resolve().parent
rows = [dict((k, float(v)) for k, v in r.items()) for r in csv.DictReader(open(E / "resources.csv"))] if (E / "resources.csv").exists() else []
out = []
for t in os.environ.get("TASKS", "adjust_bottle lift_pot dump_bin_bigbin beat_block_hammer handover_block pick_dual_bottles open_laptop place_empty_cup press_stapler").split():
    f = E / "run" / t / "e2e_times.json"
    if not f.exists():
        continue
    j = json.loads(f.read_text()); t1 = f.stat().st_mtime; t0 = t1 - j["gen_wall_s"]
    eps = 0
    for i in (E / "run" / t).glob("*_export/dataset/meta/info.json"):   # groups L/R or LR (bimanual)
        eps += json.loads(i.read_text())["total_episodes"]
    w = [r for r in rows if t0 <= r["unix"] <= t1]
    d = {"task": t, "rc": j["rc"], "episodes": eps, "gen_wall_min": round(j["gen_wall_s"] / 60, 1),
         "s_per_episode": round(j["gen_wall_s"] / max(eps, 1), 1), "samples": len(w)}
    if len(w) > 2 and w[-1]["unix"] - w[0]["unix"] > 0.5 * j["gen_wall_s"]:
        cpu_h = (w[-1]["cpu_usage_usec"] - w[0]["cpu_usage_usec"]) / 3.6e9
        span = w[-1]["unix"] - w[0]["unix"]
        d.update(cpu_core_h=round(cpu_h, 2), mean_cores=round(cpu_h * 3600 / span, 1),
                 peak_ram_gb=round(max(r["ram_bytes"] for r in w) / 1e9, 1),
                 **{f"gpu{k}_peak_gb": round(max(r[f"gpu{k}_mem_mib"] for r in w) / 1024, 1) for k in (0, 1)},
                 **{f"gpu{k}_mean_util": round(sum(r[f"gpu{k}_util"] for r in w) / len(w)) for k in (0, 1)})
        busy = sum(r["gpu0_util"] + r["gpu1_util"] for r in w) / len(w) / 100 * j["gen_wall_s"]   # GPU-busy seconds summed over both GPUs
        d.update(gpu_busy_min=round(busy / 60, 1), gpu_s_per_episode=round(busy / max(eps, 1), 1), cpu_s_per_episode=round(cpu_h * 3600 / max(eps, 1), 1))
    out.append(d)
(E / "cost.json").write_text(json.dumps(out, indent=1))
cols = ["task", "rc", "episodes", "gen_wall_min", "s_per_episode", "cpu_core_h", "mean_cores", "peak_ram_gb", "gpu0_peak_gb", "gpu1_peak_gb", "gpu0_mean_util", "gpu1_mean_util", "gpu_busy_min", "gpu_s_per_episode", "cpu_s_per_episode"]
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(d.get(c, "n/a")) for c in cols) + " |" for d in out]
(E / "cost.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
