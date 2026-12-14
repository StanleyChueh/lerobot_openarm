"""P0-4 Amendment 2 per-task progress table, old run (p04_policy, v1.3-rc rule) vs new (p04_a2, Amendment 2). Rebuilt after
every task by run_all.sh. Writes progress.md + progress.json. Reads lazy_selection.json, e2e_times.json, ghost_check.json."""
import json
from pathlib import Path
E = Path(__file__).resolve().parent; OLD = E.parent / "p04_policy"
TASKS = "adjust_bottle lift_pot dump_bin_bigbin beat_block_hammer handover_block pick_dual_bottles open_laptop place_empty_cup press_stapler".split()
def one(root, t):
    d = root / "run" / t; j = lambda f: json.loads((d / f).read_text()) if (d / f).exists() else None  # noqa: E731
    s, tm, g = j("lazy_selection.json"), j("e2e_times.json"), j("ghost_check.json")
    if not tm:
        return None
    eps = sum(json.loads(i.read_text())["total_episodes"] for i in d.glob("*_export/dataset/meta/info.json"))
    return {"rc": tm["rc"], "episodes": eps, "wall_min": round(tm["gen_wall_s"] / 60, 1), "planned": s and s["planned_candidates"],
            "evaluated": s and s.get("evaluated"), "passed": s and s.get("passed"),
            "topup": s and "+".join(f"T{x['tier']}:+{x['added']}" for x in s.get("topup", [])) or "-",
            "ghost_fail": None if g is None else sum(1 for e in g["episodes"] if e["p95"] is not None and e["p95"] > 30)}
rows = []
for t in TASKS:
    o, n = one(OLD, t), one(E, t)
    rows.append({"task": t, "old": o, "new": n})
(E / "progress.json").write_text(json.dumps(rows, indent=1))
f = lambda x, k: "…" if x is None else ("n/a" if x.get(k) is None else str(x[k]))  # noqa: E731
cols = ["task", "status", "episodes old→new", "passed old→new", "evaluated old→new", "planned old→new", "top-up", "ghost fails new", "wall min old→new", "rc new"]
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
for r in rows:
    o, n = r["old"], r["new"]; st = "pending" if n is None else ("done ✓" if n["rc"] == 0 and n["episodes"] >= 100 else ("done, short" if n["rc"] == 0 else "FAILED"))
    md.append("| " + " | ".join([r["task"], st, f"{f(o,'episodes')}→{f(n,'episodes')}", f"{f(o,'passed')}→{f(n,'passed')}", f"{f(o,'evaluated')}→{f(n,'evaluated')}",
                                  f"{f(o,'planned')}→{f(n,'planned')}", f(n, "topup"), f(n, "ghost_fail"), f"{f(o,'wall_min')}→{f(n,'wall_min')}", f(n, "rc")]) + " |")
done = [r for r in rows if r["new"]]
md.append(f"\n{len(done)}/9 tasks done; episodes so far {sum(r['new']['episodes'] for r in done)} (old run for the same tasks: {sum(r['old']['episodes'] for r in done if r['old'])}).")
(E / "progress.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
