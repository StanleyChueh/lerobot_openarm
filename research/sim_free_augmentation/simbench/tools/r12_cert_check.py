"""R12 pre-check: would the frozen R08 collision certificate (v05: all non-adjacent URDF link pairs incl. same-arm
self-collision, swept between frames, 20 mm free margin, per-pair source minimum where the demos come closer) stop
RoboTwin from covering the spawn area evenly?

Applies the certificate, read-only, to every v04-passing rendered candidate of an R11 run (all groups incl. fills) and
compares Q=2 spawn-area coverage with and without it. Configs are derived with general_clearance_config.py (the same
frozen policy as R08); Recon caches are copied to a temp dir, so the run is not modified.
Option --source-margins: per robot pair, margin = min(free_m, closest that pair comes in the source demos - 1 mm), the
same form as v04's clearance rule (min(source, floor) - 1 mm); frozen R08 policy otherwise.
Usage: r12_cert_check.py RUN_DIR OUT_DIR WORKERS [--source-margins] TASK [TASK ...]"""
import collections, json, shutil, subprocess, sys, tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; SF = HERE.parents[1] / "sfagen"
sys.path.insert(0, str(SF)); sys.path.insert(0, str(HERE))
import r11_arena as A  # noqa: E402


def category(pair):
    p = pair or ["?"]
    if any("object:" in x for x in p): return "object"
    if any("base" in x or "body" in x for x in p): return "body"
    sides = {x.split("_")[0] for x in p}
    return "inter-arm" if len(sides) == 2 else "self (same arm)"


def check_episode(job):
    cfg, cache, e, rows, src_min = job
    from sfagen.context import Context
    from sfagen.recon import Recon
    from sfagen.swept import SweptClearance
    ctx = Context(cfg, cache); rec = Recon(ctx, e, "cpu")
    sw = SweptClearance(ctx.robot, ctx.cfg["checks"]["swept_clearance"], rec.objects); out = []
    if src_min is not None:
        for k, (i, j) in enumerate(sw.geometry.pairs):
            key = f"{sw.names[i]} | {sw.names[j]}"
            if key in src_min:
                sw.margins[k] = max(min(sw.margins[k], src_min[key] - 0.001), 0.0)
    for r in rows:
        z = np.load(r["npz"])
        c = dict(state=z["state"].astype(np.float64), action=z["action"].astype(np.float64),
                 objects=z["objects"] if z["objects"].size else np.zeros((0,)), tau=z["tau"] if "tau" in z.files else np.arange(len(z["state"])))
        v = sw.check(rec, c); f = v.get("failure") or {}
        out.append({**{k: r[k] for k in ("task", "group", "source", "key", "family", "pos")}, "certified": bool(v.get("pass_")),
                    "fail_pair": f.get("pair"), "fail_category": None if v.get("pass_") else category(f.get("pair")),
                    "fail_clearance_mm": None if not f else 1000 * f.get("sample_clearance_m", float("nan"))})
    return out


def main():
    srcm = "--source-margins" in sys.argv; argv = [a for a in sys.argv if a != "--source-margins"]
    run, out, workers, tasks = Path(argv[1]).resolve(), Path(argv[2]).resolve(), int(argv[3]), argv[4:]
    out.mkdir(parents=True, exist_ok=True); (out / "configs").mkdir(exist_ok=True); tmp = Path(tempfile.mkdtemp(prefix="r12cert_"))
    jobs = []
    for T in tasks:
        src, _, _ = A.counts(T, run / T)
        for g in sorted(p for p in (run / T).iterdir() if p.is_dir() and (p / "candidates").exists() and not p.name.endswith("_export")):
            base = A.C / f"{T}_{g.name}.yaml"
            base = base if base.exists() else A.C / "r11" / f"{T}_{g.name}.yaml"
            work = tmp / T / g.name; work.mkdir(parents=True)
            shutil.copytree(g / "cache", work / "cache")
            for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
                shutil.copy2(g / f, work / f)
            cfg = out / "configs" / f"{T}_{g.name}.yaml"
            subprocess.run([sys.executable, "-B", str(HERE / "general_clearance_config.py"), str(base), str(cfg), str(work)], check=True, capture_output=True)
            per = collections.defaultdict(list)
            for cj in sorted((g / "candidates").glob("ep*/checks.json")):
                e = int(cj.parent.name[2:])
                for k, v in json.loads(cj.read_text()).items():
                    if v["pass"] and (g / "body" / f"{e}_{k}.json").exists():
                        moved = v["family"] in ("object_workspace", "object_position")
                        pos = (src[e] + np.asarray(v["shift_m"][:2])) if moved else src[e]
                        per[e].append(dict(task=T, group=g.name, source=e, key=k, family=v["family"], pos=[float(x) for x in pos],
                                           npz=str(g / "candidates" / f"ep{e}" / f"{k}.npz")))
            src_min = None
            mj = out / "configs" / f"{T}_{g.name}_source_min.json"
            if srcm and mj.exists():  # reuse: depends only on the source demos and the frozen policy
                src_min = json.loads(mj.read_text())
            elif srcm:  # closest approach of every robot pair below free_m in the source demos (state + action rows)
                from sfagen.context import Context
                from sfagen.preflight import pairs_below_margin
                ctx = Context(str(cfg), str(work))
                src_min = {k: v["min_m"] for k, v in pairs_below_margin(ctx.robot, [(e, ctx.src.arrays(e)) for e in ctx.episodes()],
                                                                       ctx.cfg["checks"]["swept_clearance"]).items()}
                (out / "configs" / f"{T}_{g.name}_source_min.json").write_text(json.dumps(src_min, indent=1))
            jobs += [(str(cfg), str(work), e, rows, src_min) for e, rows in sorted(per.items())]
    parts = out / "parts.jsonl"; done = set()  # one line per finished (task, group, source): a restart resumes
    if parts.exists():
        done = {(d["task"], d["group"], d["source"]) for d in map(json.loads, parts.read_text().splitlines()) if d}
    todo = [j for j in jobs if (j[3][0]["task"], j[3][0]["group"], j[2]) not in done]
    print(f"{len(jobs)} episode jobs, {len(jobs) - len(todo)} already done", flush=True)
    with Pool(workers, maxtasksperchild=1) as pool, parts.open("a") as fh:  # fresh worker per job: frees each Recon
        for part in pool.imap_unordered(check_episode, todo):
            fh.write(json.dumps(dict(task=part[0]["task"], group=part[0]["group"], source=part[0]["source"], rows=part)) + "\n"); fh.flush()
    res = [r for d in map(json.loads, parts.read_text().splitlines()) if d for r in d["rows"]]
    shutil.rmtree(tmp)
    (out / "candidates.json").write_text(json.dumps(res, indent=1))
    summary = {}
    for T in tasks:
        cfgsrc, _, _ = A.counts(T, run / T); cells = A.arena_cells(T); cs = set(cells)
        real = collections.Counter(A.cell(p) for p in cfgsrc.values()); R = [r for r in res if r["task"] == T]
        def cov(rows, Q=2):
            cand = collections.Counter(A.cell(r["pos"]) for r in rows)
            return dict(cells_reaching_Q=sum(real[c] + cand[c] >= Q for c in cells), empty_cells=sum(real[c] + cand[c] == 0 for c in cells),
                        max_selection_Q2=sum(min(Q, real[c] + cand[c]) - min(Q, real[c]) for c in cells))
        inside = [r for r in R if A.cell(r["pos"]) in cs]
        summary[T] = dict(arena_cells=len(cells), v04_passing=len(R), v04_passing_in_arena=len(inside),
                          certified=sum(r["certified"] for r in R), certified_in_arena=sum(r["certified"] for r in inside),
                          uncertified_by_category=dict(collections.Counter(r["fail_category"] for r in R if not r["certified"])),
                          coverage_v04=cov(inside), coverage_v04_plus_certificate=cov([r for r in inside if r["certified"]]))
        print(T, json.dumps(summary[T]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
