"""Offline replay of 'check only what selection needs' (lazy checking) on saved candidate outcomes. Read-only.
Today: every planned candidate is checked (fast checks, then the swept certificate), then balanced_select.py --prerender picks.
Lazy: walk balanced_select's own pick order and check a candidate only when the selector wants it; a failure is discarded and
the next candidate in the same order is tried. N mode: the pick order never depends on other candidates' pass/fail
(cell choice = count, farthest point, non-empty pool), so the lazy result must equal the eager one exactly.
Q mode: eager orders cells by their number of PASSING candidates; lazy can only use PLANNED counts, so the kept set may differ.
Usage: lazy_select_replay.py RUN_DIR [Q=2|N=100] [STEP=0.03]  -> prints JSON (identical?, checks, certificate runs saved)"""
import collections, json, sys
from pathlib import Path
import numpy as np, yaml

run = Path(sys.argv[1]); cfg = yaml.safe_load((run / "cfg.yaml").read_text())
mode, val = (sys.argv[2] if len(sys.argv) > 2 else "Q=2").split("="); Q = N = int(val); step = float(sys.argv[3]) if len(sys.argv) > 3 else .03
src = {int(k): np.asarray(v, float) for k, v in cfg["variations"]["object_targets"]["source_positions_xy_m"].items()}
cell = lambda p: tuple(int(v) for v in np.round(np.asarray(p, float) / step))  # noqa: E731
cands = []
for cj in sorted((run / "L/candidates").glob("ep*/checks.json")):
    e = int(cj.parent.name[2:])
    for k, v in json.loads(cj.read_text()).items():
        sh = v.get("shift_m"); fam = v.get("family")
        if sh is None:            # no schedule: planning failed before a target pose existed; cost = planning only
            cands.append({"source": e, "key": k, "pass": False, "cert": False, "cell": None}); continue
        pos = src[e] + np.asarray(sh[:2]) if fam in ("object_workspace", "object_position") else src[e]
        cands.append({"source": e, "key": k, "pass": bool(v["pass"]), "cert": "fast_rejection_reasons" not in v and "error" not in v,
                      "shift_cm": 100 * float(np.hypot(*sh[:2])), "pos": pos, "cell": cell(pos)})


def select(lazy, cell_order_by):
    """returns kept [(source,key)], examined set. cell_order_by: 'passing' (eager rule) or 'planned' (what lazy can know)."""
    pool = collections.defaultdict(list)
    for c in cands:
        if c["cell"] is not None and (lazy or c["pass"]):
            pool[c["cell"]].append(c)
    count = collections.Counter(cell(p) for p in src.values()); used = collections.Counter(); keep, examined = [], set()
    order = lambda r: (used[r["source"]], 0.0, r["shift_cm"], r["key"])  # noqa: E731  (prerender: score 0)

    def take(c):  # best passing candidate of cell c in pick order, examining (checking) lazily
        while pool[c]:
            r = min(pool[c], key=order); pool[c].remove(r); examined.add((r["source"], r["key"]))
            if r["pass"]:
                return r
        return None
    if mode == "Q":
        npass = collections.Counter(c["cell"] for c in cands if c["pass"] and c["cell"] is not None)
        nplan = collections.Counter(c["cell"] for c in cands if c["cell"] is not None)
        key = (lambda c: (npass[c], c)) if cell_order_by == "passing" else (lambda c: (nplan[c], c))
        for c in sorted((c for c in pool if (npass[c] if not lazy else nplan[c])), key=key):
            while count[c] < Q:
                r = take(c)
                if r is None:
                    break
                keep.append(r); used[r["source"]] += 1; count[c] += 1
    else:
        centre = {c: np.array(c, float) * step for c in pool}; occ = np.array(list(src.values()))
        dist = {c: float(np.linalg.norm(occ - centre[c], axis=1).min()) for c in pool}
        while len(keep) < N and any(pool.values()):
            c = min((c for c in pool if pool[c]), key=lambda c: (count[c], -dist[c], c))
            r = take(c)
            if r is None:
                continue
            keep.append(r); used[r["source"]] += 1; count[c] += 1
            p = np.asarray(r["pos"]); dist = {k: min(v, float(np.linalg.norm(centre[k] - p))) for k, v in dist.items()}
    return [(r["source"], r["key"]) for r in keep], examined


eager, _ = select(False, "passing")
lazy, ex = select(True, "planned" if mode == "Q" else "passing")
byk = {(c["source"], c["key"]): c for c in cands}
cert_eager = sum(c["cert"] for c in cands); cert_lazy = sum(byk[k]["cert"] for k in ex)
kept = lambda s: {"n": len(s), "mean_shift_cm": round(float(np.mean([byk[k]["shift_cm"] for k in s])), 2), "cells": len({byk[k]["cell"] for k in s}),  # noqa: E731
                  "per_source": dict(sorted(collections.Counter(k[0] for k in s).items()))}
print(json.dumps({"run": str(run), "mode": f"{mode}={val}", "planned": len(cands), "identical_kept_set": set(eager) == set(lazy),
                  "only_eager": len(set(eager) - set(lazy)), "only_lazy": len(set(lazy) - set(eager)),
                  "checked_eager": len(cands), "checked_lazy": len(ex), "certificate_runs_eager": cert_eager, "certificate_runs_lazy": cert_lazy,
                  "eager": kept(eager), "lazy": kept(lazy), "eager_keys": sorted(map(list, eager))}, indent=1))
