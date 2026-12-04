"""Stage funnel (read-only on runs): how many items survive each generation stage, and why candidates are rejected.
Rejection reason = every failed condition of sfagen/checks.py (same thresholds: checks.DEFAULTS + the run's `checks:` config);
'first' = the first failed one in pipeline order, so the reasons partition the rejected candidates.
Usage: stage_funnel.py OUT.json LABEL=RUN_DIR [...]   (RUN_DIR has cfg.yaml, L/candidates, selection.json, L_export)"""
import collections, json, sys
from pathlib import Path
import yaml

SF = Path(__file__).resolve().parents[2] / "sfagen"; sys.path.insert(0, str(SF))
from sfagen.checks import DEFAULTS  # noqa: E402

ORDER = ["no schedule", "joint limits", "speed", "accel", "ik", "ik_blend", "collision (swept certificate)", "collision (mesh)",
         "hand-hand distance", "arm below table", "start state", "untouched arm / rejoin", "object sinks", "placement (view/support)",
         "timing", "other"]


def reasons(ck, cfg):
    if "fast_rejection_reasons" in ck:
        m = {"speed": "speed", "accel": "accel", "ik": "ik", "ik_blend": "ik_blend", "limits": "joint limits"}
        return [m.get(r, "other") for r in ck["fast_rejection_reasons"]] or ["other"]
    if "error" in ck:
        return ["no schedule"]
    if "speed_ratio_to_real_max" not in ck:  # early exit from the swept certificate
        return ["collision (swept certificate)"]
    f = []
    if ck.get("limit_violations", 0): f.append("joint limits")
    if ck["speed_ratio_to_real_max"] > cfg["speed_ratio"]: f.append("speed")
    if ck["accel_ratio_to_real_max"] > cfg["accel_ratio"]: f.append("accel")
    if ck["ik_pos_err_mm_max"] > cfg["ik_pos_mm"] or ck["ik_rot_err_deg_max"] > cfg["ik_rot_deg"]: f.append("ik")
    if ck["ik_pos_err_mm_max_blend"] > cfg["ik_blend_pos_mm"] or ck["ik_rot_err_deg_max_blend"] > cfg["ik_blend_rot_deg"]: f.append("ik_blend")
    sw = ck.get("swept_clearance")
    if isinstance(sw, dict) and not sw.get("pass", True): f.append("collision (swept certificate)")
    if sw is None and ck["min_mesh_distance_mm"] < min(ck["source_min_mesh_distance_same_frames_mm"], 1000 * cfg["clearance_floor_m"]) - 1.0:
        f.append("collision (mesh)")
    if ck.get("min_hand_distance_mm", 1e9) < ck.get("source_min_hand_distance_same_frames_mm", 0) - 1000 * cfg["hand_tol_m"]: f.append("hand-hand distance")
    if ck["start_state_err_rad"] > cfg["start_tol_rad"]: f.append("start state")
    if not (ck["untouched_bit_identical"] and ck["identical_after_rejoin"]): f.append("untouched arm / rejoin")
    if ck.get("object_lowest_point_vs_source_mm", 0) < -5.0: f.append("object sinks")
    if isinstance(ck.get("placement"), dict) and not ck["placement"].get("ok", True): f.append("placement (view/support)")
    if not ck.get("timing_ok", True): f.append("timing")
    return f or ["arm below table" if ck["lowest_arm_z_m"] < 0 else "other"]  # table check needs env; rare


def funnel(run):
    cfg = yaml.safe_load((run / "cfg.yaml").read_text()); th = {**DEFAULTS, **cfg.get("checks", {})}
    cands, first, anyr, per_src = 0, collections.Counter(), collections.Counter(), {}
    passing = 0
    for f in sorted((run / "L/candidates").glob("ep*/checks.json")):
        d = json.loads(f.read_text()); e = f.parent.name[2:]; p = sum(ck["pass"] for ck in d.values())
        per_src[e] = [p, len(d)]; cands += len(d); passing += p
        for ck in d.values():
            if ck["pass"]:
                continue
            rs = reasons(ck, th); first[min(rs, key=ORDER.index)] += 1
            for r in set(rs): anyr[r] += 1
    sel = json.loads((run / "selection.json").read_text()) if (run / "selection.json").exists() else {}
    ver = run / "L_export/verification.json"
    vj = json.loads(ver.read_text()) if ver.exists() else {}
    prof = collections.defaultdict(float)
    for l in (run / "L/profile.jsonl").read_text().splitlines():
        s = json.loads(l); prof[s["stage"].split(" ep")[0]] += s["seconds"]
    timing = dict(l.split("\t") for l in (run / "timing.tsv").read_text().splitlines() if "\t" in l and not l.startswith("stage"))
    return {"source_demos": len(per_src), "candidates": cands, "passing": passing, "selected": sel.get("selected"),
            "cells_with_episodes": sel.get("cells_with_episodes"), "verify_pass": vj.get("pass") if isinstance(vj, dict) else None,
            "first_reason": dict(first.most_common()), "any_reason": dict(anyr.most_common()), "per_source": per_src,
            "swept_certificate": bool(cfg.get("checks", {}).get("swept_clearance")),
            "stage_seconds": {k: round(float(v), 1) for k, v in timing.items()}, "profile_seconds": {k: round(v, 1) for k, v in prof.items()}}


if __name__ == "__main__":
    out = {a.split("=", 1)[0]: funnel(Path(a.split("=", 1)[1])) for a in sys.argv[2:]}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1)); print(json.dumps({k: {x: v[x] for x in ("candidates", "passing", "selected", "first_reason", "swept_certificate", "verify_pass")} for k, v in out.items()}, indent=1))
