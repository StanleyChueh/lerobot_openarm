"""Speed S3: lazy plan + check. The even-spread N-mode selector (simbench/tools/balanced_select.py --prerender, R04
Amendment 1) is walked in its own pick order and a candidate is planned and checked only when the selector asks for it;
a failure is discarded and the next candidate of the same cell in the same order is tried. The pick order never depends
on other candidates' pass/fail (cell = lowest count, then farthest from everything occupied; inside a cell least-used
source, then smaller shift, then key), so the kept set equals the eager one (all candidates checked, then selected) --
proved offline on saved outcomes (simbench/tools/lazy_select_replay.py) and checked again on every run against
balanced_select when the eager reference exists.
Every source episode still gets candidates/ep{E}/checks.json (+ manifest, npz) in variation order; candidates that were
never evaluated are recorded as {"pass": false, "lazy_unevaluated": true}, so render/build/select work unchanged.
Usage: python -m sfagen.lazy RUN_DIR SELECT_CFG N CFG [CFG ...] [--device cuda:0]
  RUN_DIR     parent of the group work dirs (group name = work dir name, as balanced_select)
  SELECT_CFG  config whose object_targets.source_positions_xy_m holds every group's source positions
Writes RUN_DIR/lazy_selection.json (selection rows in balanced_select's format + counts and timing)."""
from __future__ import annotations
import collections, json, sys, time
from pathlib import Path
import numpy as np, yaml


def select(rows, src, N, step, evaluate):
    """rows: candidate dicts in balanced_select row order (group, source, key, family, shift_cm, pos, cell); evaluate(row)
    -> bool plans + checks it. Returns the kept rows. Same rule as balanced_select.py N mode with prerender scores (0)."""
    cell = lambda p: tuple(int(v) for v in np.round(np.asarray(p, float) / step))  # noqa: E731
    count = collections.Counter(cell(p) for p in src.values()); used = collections.Counter(); keep = []
    pools = collections.defaultdict(list)
    for r in rows:
        pools[r["cell"]].append(r)
    centre = {c: np.array(c, float) * step for c in pools}; occ = np.array(list(src.values()))
    dist = {c: float(np.linalg.norm(occ - centre[c], axis=1).min()) for c in pools}
    order = lambda r: (used[r["source"]], 0.0, r["shift_cm"], r["key"])  # noqa: E731
    while len(keep) < N and any(pools.values()):
        c = min((c for c in pools if pools[c]), key=lambda c: (count[c], -dist[c], c))
        r = None
        while pools[c]:
            cand = min(pools[c], key=order); pools[c].remove(cand)
            if evaluate(cand):
                r = cand; break
        if r is None:          # every candidate of this cell failed: the eager selector never saw this cell
            continue
        keep.append(r); used[r["source"]] += 1; count[c] += 1
        p = np.asarray(r["pos"]); dist = {k: min(v, float(np.linalg.norm(centre[k] - p))) for k, v in dist.items()}
    return keep


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; dev = "cuda:0"
    if "--device" in sys.argv:
        dev = sys.argv[sys.argv.index("--device") + 1]; args.remove(dev)
    run, sel_cfg, N, cfgs = Path(args[0]).resolve(), args[1], int(args[2].split("=")[-1]), args[3:]
    from .context import Context
    from .checks import Checker
    from .recon import Recon
    from .generate import EpisodeGenerator
    t0 = time.time(); scfg = yaml.safe_load(Path(sel_cfg).read_text()); step = .03
    src = {int(k): np.asarray(v, float) for k, v in scfg["variations"]["object_targets"]["source_positions_xy_m"].items()}
    cell = lambda p: tuple(int(v) for v in np.round(np.asarray(p, float) / step))  # noqa: E731
    groups = {}
    for cf in cfgs:
        ctx = Context(cf); ck = Checker(ctx); ck.envelope(ctx.episodes()); gname = Path(ctx.work).name
        gens = {e: EpisodeGenerator(ctx, Recon(ctx, e, dev), ck) for e in ctx.episodes()}
        groups[gname] = {"ctx": ctx, "gens": gens, "vars": {e: g.variations() for e, g in gens.items()}}
        print("group", gname, "episodes", list(gens), "loaded", round(time.time() - t0, 1), "s", flush=True)
    t_setup = time.time() - t0
    rows = []   # balanced_select row order: groups sorted by name, episodes in sorted('ep*') order, keys in variation order
    for gname in sorted(groups):
        G = groups[gname]
        for e in sorted(G["gens"], key=lambda e: f"ep{e}"):
            for key, fam, obj, d in G["vars"][e]:
                if fam == "interaction_timing":
                    shift = np.zeros(3)
                else:
                    shift = np.asarray(d, float)
                pos = src[e] + shift[:2] if fam in ("object_workspace", "object_position") else src[e]
                rows.append({"group": gname, "source": e, "key": key, "family": fam, "obj": obj, "d": d, "score": 0.0,
                             "shift_cm": 100 * float(np.hypot(*shift[:2])), "pos": [float(x) for x in pos], "cell": cell(pos)})
    stats = collections.Counter()

    def evaluate(r):
        ck = groups[r["group"]]["gens"][r["source"]].evaluate(r["key"], r["family"], r["obj"], np.asarray(r["d"], float))
        stats["evaluated"] += 1; stats["passed"] += bool(ck["pass"]); stats["certificate_runs"] += "swept_clearance" in ck
        return bool(ck["pass"])
    keep = select(rows, src, N, step, evaluate); t_sel = time.time() - t0 - t_setup
    for gname, G in groups.items():
        for e, gen in G["gens"].items():
            order = [k for k, *_ in G["vars"][e]]
            extra = {k: {"pass": False, "family": fam, "shift_m": np.asarray(d, float).tolist(), "lazy_unevaluated": True}
                     for k, fam, obj, d in G["vars"][e]}
            gen.finish(extra, order)
    out = {"rule": f"N={N} lazy (sfagen.lazy): balanced_select N-mode prerender order, candidates checked only when picked",
           "planned_candidates": len(rows), **stats, "selected": len(keep), "seconds": {"setup_recon_load": round(t_setup, 1), "lazy_plan_check": round(t_sel, 1)},
           "selection": [{k: v for k, v in r.items() if k not in ("cell", "obj", "d")} for r in keep]}
    (run / "lazy_selection.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "selection"}), flush=True)


if __name__ == "__main__":
    main()
