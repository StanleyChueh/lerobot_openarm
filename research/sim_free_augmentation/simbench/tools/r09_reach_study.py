"""R09 reach study: how far can ONE source demo move its object, and which check stops it?

Each source demo e gets rings of object targets around its own object position (distances R_CM, N_DIR directions) and
is planned + checked with the unchanged sfagen planner and the frozen R08 rules (configs/r08/general/openarm_pringles.yaml
by default). Only the variation list is replaced (own source only, no cross-assignment, no other families); planner,
repair, certificate and gates are the pipeline's own. Writes WORK/candidates/ep{e}/checks.json (+ npz) and reach.json.
Usage: r09_reach_study.py WORK_DIR SEED_RUN_DIR [CONFIG] [WORKERS]   (SEED_RUN_DIR supplies calibration/table/cache)"""
import json, shutil, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[4]; SB = WT / "research/sim_free_augmentation/simbench"; SF = SB.parent / "sfagen"
sys.path.insert(0, str(SF))
R_CM = (2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20)
N_DIR = 16


def ring(e):
    return [(f"ring_r{r:04.1f}_a{int(360 * i / N_DIR):03d}", "object_workspace", "can",
             np.array([r / 100 * np.cos(2 * np.pi * i / N_DIR), r / 100 * np.sin(2 * np.pi * i / N_DIR), 0.]))
            for r in R_CM for i in range(N_DIR)]


def classify(v):
    """First failing check, in plain words (pipeline order: schedule/repair -> fast gates -> certificate -> other gates)."""
    if v["pass"]:
        return "pass"
    err = v.get("error")
    if isinstance(err, dict):
        s = " ".join(err.values())
        if "exceeds state limits" in s:
            return "joint limit (while keeping clearance)"
        if "contact TCP shifted" in s:
            return "clearance fix would move the grasp"
        if "no feasible clearance direction" in s:
            return "arm/hand within 20 mm of the body" if "body" in s else "arm within 20 mm of itself / other arm"
        return "no valid schedule"
    if isinstance(err, str) and err.startswith("necessary-condition"):
        r = set(v.get("fast_rejection_reasons", []))
        if r & {"speed", "accel"}:
            return "faster than the real demo (same duration)"
        if "limits" in r:
            return "joint limit"
        return "IK error"
    sw = v.get("swept_clearance")
    if isinstance(sw, dict) and not sw.get("pass_") and sw.get("failure"):
        p = sw["failure"].get("pair", [])
        if any("object" in x for x in p):
            return "can within 20 mm of a non-grasping part"
        return "arm/hand within 20 mm of the body" if any("body" in x for x in p) else "arm within 20 mm of itself / other arm"
    if isinstance(sw, str) and "'pass_': False" in sw:
        return "can within 20 mm of a non-grasping part" if "object:" in sw else "arm within 20 mm (certificate)"
    pl = v.get("placement")
    if pl is not None and ("'ok': False" in str(pl) or (isinstance(pl, dict) and not pl.get("ok", True))):
        return "object placement / visibility"
    return "other gate (table, hands, timing)"


def job(args):
    e, work, cfg = args
    from sfagen.context import Context
    from sfagen.checks import Checker
    from sfagen.recon import Recon
    from sfagen import generate
    ctx = Context(cfg, work)
    ck = Checker(ctx); ck.envelope(ctx.episodes())
    rec = Recon(ctx, e, "cpu")
    generate.variation_list = lambda cfg, rec: ring(rec.e)  # own-source rings only; everything else unchanged
    res = generate.run_episode(ctx, rec, ck, log=lambda *a: None)
    return e, res


def main():
    work = Path(sys.argv[1]).resolve(); seed = Path(sys.argv[2]).resolve()
    cfg = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else SB / "configs/r08/general/openarm_pringles.yaml"
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    work.mkdir(parents=True, exist_ok=True)
    for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
        if not (work / f).exists():
            shutil.copy2(seed / f, work / f)
    if not (work / "cache").exists():
        shutil.copytree(seed / "cache", work / "cache")
    import yaml
    src = {int(k): v for k, v in yaml.safe_load(cfg.read_text())["variations"]["object_targets"]["source_positions_xy_m"].items()}
    with Pool(min(workers, len(src))) as pool:
        out = dict(pool.map(job, [(e, str(work), str(cfg)) for e in sorted(src)]))
    rows = []
    for e, res in sorted(out.items()):
        for k, v in res.items():
            r, a = float(k[6:10]), int(k[12:15])
            t = np.array(src[e]) + r / 100 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            rows.append(dict(source=e, key=k, r_cm=r, angle_deg=a, target=t.tolist(), ok=bool(v["pass"]), why=classify(v),
                             speed=v.get("speed_ratio_to_real_max"), accel=v.get("accel_ratio_to_real_max")))
    (work / "reach.json").write_text(json.dumps(dict(config=str(cfg), r_cm=R_CM, n_dir=N_DIR, sources=src, rows=rows), indent=1))
    print(json.dumps({r: sum(x["ok"] for x in rows if x["r_cm"] == r) for r in R_CM}))


if __name__ == "__main__":
    main()
