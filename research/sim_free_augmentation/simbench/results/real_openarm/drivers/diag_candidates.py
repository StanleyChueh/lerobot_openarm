"""Phase-1 diagnostic (PROTOCOL.md 2026-12-12): per-candidate check results for N random candidates of the first K demos of each
config of a COPIED setup (the copy gets the same generation flags as e2e_task_r67.sh). Writes OUT/diag_<task>.jsonl + a summary.
Usage: diag_candidates.py SETUP_COPY OUT_DIR [N=30] [K=2]"""
import json, os, random, sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/sfagen")
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen.checks import Checker  # noqa: E402
from sfagen.generate import EpisodeGenerator  # noqa: E402

S, OUT = Path(sys.argv[1]), Path(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 30; K = int(sys.argv[4]) if len(sys.argv) > 4 else 2
QG = {"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}
for f in S.glob("cfg*.yaml"):                       # same edits as drivers/e2e_task_r67.sh
    c = yaml.safe_load(f.read_text())
    c.setdefault("render", {}).update(membrane_fill=True, arm_hole_inpaint="fill_keep")
    c.setdefault("plan", {}).update(persist_to_end=True, co_grasp=True)
    c["variations"]["object_targets"]["max_shift_m"] = 0.11
    # quality gate (needs the rig background made in plan+check) is NOT evaluated here: this diagnostic covers kinematic/collision checks
    c["render"].update(effect_mask={"radius": 25, "tau": 12}, robot_atlas_pool=True, rig_geo=True, object_trim=True, object_erode=3, object_texture=True)
    if f.name != "cfg.yaml":                       # freeze source object positions from the reconstruction, as sfagen.fast does
        obj = c["variations"]["object_targets"]["object"]; cache = Path(c["work_dir"]) / "cache"; pos = {}
        for z in sorted(cache.glob("recon_ep*.npz")):
            o = next(o for o in json.loads(str(np.load(z, allow_pickle=True)["objects"])) if o["name"] == obj)
            pos[int(z.stem[8:])] = [float(v) for v in np.asarray(o["table"])[:2, 3]]
        c["variations"]["object_targets"]["source_positions_xy_m"] = pos
    f.write_text(yaml.safe_dump(c, sort_keys=False))


def failed(ck):
    """names of the sub-checks that failed (dict entries with pass/pass_/ok False, or bool keys ending in _ok/_pass)."""
    out = []
    for k, v in ck.items():
        if isinstance(v, dict) and any(v.get(x) is False for x in ("pass", "pass_", "ok")):
            out.append(k)
        elif isinstance(v, bool) and not v and (k.endswith("_ok") or k.endswith("_pass")):
            out.append(k)
    return out or (["error: " + str(ck["error"])[:120]] if "error" in ck else [])


def small(v):
    if isinstance(v, (int, float, bool, str)) or v is None:
        return v
    if isinstance(v, dict):
        return {k: small(x) for k, x in list(v.items())[:40]}
    if isinstance(v, (list, tuple)):
        return [small(x) for x in v[:12]]
    if isinstance(v, np.ndarray):
        return small(v.tolist()) if v.size <= 12 else f"array{v.shape}"
    return str(v)[:80]


OUT.mkdir(parents=True, exist_ok=True); rng = random.Random(20261212); task = S.name.replace("setup_", "")
rows = []
for cf in sorted(S.glob("cfg_*.yaml")):
    ctx = Context(str(cf)); ck_ = Checker(ctx); ck_.envelope(ctx.episodes())
    for e in ctx.episodes()[:K]:
        rec = Recon(ctx, e, "cuda:0"); g = EpisodeGenerator(ctx, rec, ck_, log=lambda *a: None)
        var = g.variations(); pick = rng.sample(var, min(N, len(var)))
        for key, fam, obj, d in pick:
            ck = g.evaluate(key, fam, obj, np.asarray(d, float))
            r = {"task": task, "cfg": cf.stem, "ep": int(e), "key": key, "family": fam, "pass": bool(ck["pass"]), "failed": failed(ck),
                 "detail": small({k: v for k, v in ck.items() if k not in ("marks",)})}
            rows.append(r); print(json.dumps({k: r[k] for k in ("cfg", "ep", "key", "pass", "failed")}), flush=True)
        print(f"{cf.stem} ep{e}: {len(var)} variations, sampled {len(pick)}", flush=True)
(OUT / f"diag_{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
from collections import Counter
summ = {"task": task, "n": len(rows), "pass": sum(r["pass"] for r in rows), "failed_checks": Counter(x for r in rows for x in r["failed"]).most_common()}
(OUT / f"diag_{task}_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ))
