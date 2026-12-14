"""Offline re-estimate (Amendment 2 clarification e): the production planner (v1.4 plan_with_time_scale: local ladder, then the
matched clock) on the 446 saved P0-4 speed/accel-only rejects, with the Amendment-2 limits. Counts how many now meet the
joint limits + hand-speed band (the later collision/quality checks are not run here)."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_v14/research/sim_free_augmentation/sfagen")
from sfagen.context import Context
from sfagen.checks import Checker, speed_ratios
from sfagen.recon import Recon
from sfagen import workspace_plan as WP
P04 = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_policy"); OUT = Path(__file__).parent
rows = json.load(open(P04 / "speed_review/join_diag/rejects.json")); groups = {}
for r in rows: groups.setdefault((r["task"], r["group"], r["ep"]), []).append(r)
A2 = dict(speed_ratio=1.3, accel_ratio=1.6, envelope_floor_frac=0.5, speed_similarity=[0.6, 1.25])
out = []; t0 = time.time()
for (task, grp, ep), rs in groups.items():
    wd = P04 / "run" / task / f"{grp}_export"; ctx = Context(str(P04 / "run" / task / f"cfg_{grp}.yaml"), str(wd))
    ck = Checker(ctx); ck.cfg.update(A2); ck.envelope(ctx.episodes())
    rec = Recon(ctx, int(ep[2:]), "cuda:0"); ow = ctx.cfg["variations"]["object_targets"]; pa = ctx.cfg.get("plan", {})
    checks = json.loads((wd / "candidates" / ep / "checks.json").read_text())
    for r in rs:
        meta = checks[r["key"]]; k = [o["name"] for o in rec.objects].index(meta["object"]); d = np.asarray(meta["shift_m"], float)
        bs = meta.get("blend_space", "cartesian"); bs = "cartesian" if bs not in ("cartesian", "joint") else bs
        c = WP.plan_with_time_scale(rec, k, d, ck, tuple(ow["time_scales"]), ow.get("approach_margin_m", 0.10), action_bounds=bool(pa.get("action_aware_bounds")),
                                    margin=float(pa.get("action_bound_margin_rad", 0.0)), wide=bool(ow.get("wide_blend")), blend_space=bs,
                                    clocks=("local", "matched"), speed_band=tuple(A2["speed_similarity"]))
        res = dict(task=task, group=grp, ep=ep, key=r["key"], planned=c is not None)
        if c is not None:
            v, a = ck.kin(c["action"]); vr = float((v / np.maximum(ck.env["speed"], 1e-9)).max()); ar = float((a / np.maximum(ck.env["accel"], 1e-9)).max())
            arms = c["moved_arms"]; S = c["state"]
            pk, mn = speed_ratios(rec.robot, rec.ctx.src.fps, S, rec.state, np.asarray(c["edited"], bool), arms, c["tau"])
            res.update(clock=c["marks"]["retiming_mode"], stretch=round(len(c["tau"]) / rec.T, 3), v=vr, a=ar, band=[float(x) for x in pk + mn],
                       limits_ok=vr <= A2["speed_ratio"] + 1e-9 and ar <= A2["accel_ratio"] + 1e-9, band_ok=all(0.6 <= x <= 1.25 for x in pk + mn))
            res["ok"] = res["limits_ok"] and res["band_ok"]
        out.append(res)
    print(task, grp, ep, len(rs), f"{time.time() - t0:.0f}s", sum(o.get("ok", False) for o in out), "/", len(out), flush=True)
    json.dump(out, open(OUT / "estimate.json", "w"), indent=0)
from collections import Counter
print("recovered", sum(o.get("ok", False) for o in out), "/", len(out), "| by clock", Counter(o.get("clock") for o in out if o.get("ok")))
print("per task", dict(Counter(o["task"] for o in out if o.get("ok"))))
