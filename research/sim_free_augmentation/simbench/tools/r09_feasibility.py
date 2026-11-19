"""R09 Step B: does rotating the grasp about the object's symmetry axis add certifiable area? (CPU, no generation)

For each target in the run's target list and each eligible source (the NEAREST closest sources within [min, max] shift),
take the source's full-offset segment (hand within approach margin of the object .. grasp+10, where the planner moves the
hand rigidly with the object). Rotate that whole hand segment about the object's vertical axis by yaw in YAWS (cylinder
symmetry: the grasp stays valid), translate it to the target, solve IK frame by frame (warm-started, joint limits) and
record the minimum slack over every certificate robot pair (20 mm free / 2 mm two-edge, gripper-internal skipped).
yaw = 0 is the v05 planner's segment. A necessary-condition test: it ignores transit, speed gates and object pairs.
Usage: r09_feasibility.py RUN_DIR CONFIG OUT.json [WORKERS] [NEAREST]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfagen"))
YAWS = np.radians(np.arange(-90, 91, 30))
STEP = 5


def job(args):
    e, targets, run, cfg = args
    from sfagen.context import Context
    from sfagen.recon import Recon
    from sfagen.clearance import Clearance
    from sfagen.swept import pair_margins, skipped_pairs
    from sfagen.plan import ik, state_bounds
    from sfagen.workspace_plan import f1w_schedule
    ctx = Context(cfg, Path(run) / "all"); r = ctx.robot; rec = Recon(ctx, e, "cpu"); o = rec.objects[0]; arm = o["arm"]
    pol = ctx.cfg["checks"]["swept_clearance"]; cl = Clearance(r); pairs = np.flatnonzero(~skipped_pairs(cl, pol)); marg = pair_margins(cl, pol)
    m = f1w_schedule(rec, 0, ctx.cfg["variations"]["object_targets"].get("approach_margin_m", .10))
    frames = np.arange(m["t_approach"], m["t_grasp"] + 11, STEP)
    sp = r.split(rec.state); lo, hi = state_bounds(rec, arm, sp[arm]); TT = r.tcp_from_state(rec.state, arm)
    c = np.asarray(o["table"])[:3, 3]; out = []
    for t_xy in targets:
        d = np.r_[np.asarray(t_xy) - c[:2], 0.]; res = {}
        for yaw in YAWS:
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            q = sp[arm][frames[0]].copy(); worst, err = np.inf, 0.
            for t in frames:
                T = TT[t].copy(); T[:3, :3] = Rz @ T[:3, :3]; T[:3, 3] = Rz @ (T[:3, 3] - c) + c + d
                q = ik(r, arm, T, q, {a: sp[a][t] for a in r.arms}, lo[t], hi[t], iters=60)
                x = r.q_full({**{a: sp[a][t] for a in r.arms}, arm: q}, {a: sp["g" + a][t] for a in r.arms if "g" + a in sp})
                b = cl.place(x); import pinocchio as pin; pin.updateFramePlacements(r.m, r.d)
                err = max(err, float(np.linalg.norm(r.d.oMf[r.tcp[arm]].translation - T[:3, 3])))
                worst = min(worst, cl.nearest(b, pairs, marg)[0])
            res[int(round(np.degrees(yaw)))] = dict(slack_mm=round(1000 * worst, 1), ik_mm=round(1000 * err, 2))
        out.append(dict(source=e, target=list(map(float, t_xy)), yaws=res))
    return out


def main():
    run, cfg, outp = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 6; nearest = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    import yaml
    C = yaml.safe_load(cfg.read_text()); ot = C["variations"]["object_targets"]
    src = {int(k): np.asarray(v) for k, v in ot["source_positions_xy_m"].items()}
    T = set()
    for g in sorted(p for p in run.iterdir() if p.is_dir() and (p / "candidates").exists() and not p.name.endswith("_export")):
        man = next((g / "candidates").glob("ep*/generation_manifest.json"))
        T |= {tuple(np.round(p, 4)) for p in json.loads(man.read_text())["config"]["variations"]["object_targets"]["positions_xy_m"]}
    assign = {e: [] for e in src}
    for t in sorted(T):
        dist = sorted((np.linalg.norm(np.asarray(t) - p), e) for e, p in src.items() if ot["min_shift_m"] <= np.linalg.norm(np.asarray(t) - p) <= ot["max_shift_m"] + 1e-9)
        for _, e in dist[:nearest]:
            assign[e].append(t)
    with Pool(workers) as pool:
        rows = [x for part in pool.map(job, [(e, ts, str(run), str(cfg)) for e, ts in assign.items() if ts]) for x in part]
    ok = lambda y, row: row["yaws"][y]["slack_mm"] >= 0 and row["yaws"][y]["ik_mm"] < 1  # noqa: E731
    per = {}
    for row in rows:
        k = tuple(row["target"]); p = per.setdefault(k, dict(target=list(k), zero=False, any=False, best=None))
        p["zero"] |= bool(ok(0, row))
        good = [y for y in row["yaws"] if ok(y, row)]
        if good:
            p["any"] = True; p["best"] = p["best"] or dict(source=row["source"], yaw=min(good, key=abs))
    summ = dict(targets=len(per), safe_segment_yaw0=sum(p["zero"] for p in per.values()), safe_segment_any_yaw=sum(p["any"] for p in per.values()),
                yaws_deg=[int(round(np.degrees(y))) for y in YAWS], nearest_sources=nearest, frame_step=STEP)
    outp.write_text(json.dumps(dict(summary=summ, targets=list(per.values()), rows=rows), indent=1, default=lambda v: v.item()))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
