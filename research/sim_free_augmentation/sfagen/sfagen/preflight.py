"""Real-demo preflight: collision add-ons that touch the robot (invalid model parts) and modeled robot pairs below margin.

Source demos are assumed collision-free, so any modeled contact here is a model diagnostic, never a real collision.
"""
import json

import numpy as np
import pinocchio as pin

from .clearance import Clearance
from .swept import pair_margins, skipped_pairs


def _configs(robot, rows):
    parts = robot.split(np.asarray(rows, np.float32))
    return [robot.q_full({s: parts[s][i] for s in robot.arms},
                         {s: parts["g" + s][i] for s in robot.arms if "g" + s in parts}) for i in range(len(rows))]


def attachment_contacts(robot, episodes, config):
    """Minimum modeled distance from each collision add-on to robot geometry over recorded states (m)."""
    g = Clearance(robot, include_ungated=True)
    names = [o.name for o in g.cm.geometryObjects]
    skip = skipped_pairs(g, config)
    index = {a: np.array([p for p, (i, j) in enumerate(g.pairs) if names.index(a) in (i, j) and not skip[p]], int)
             for a in robot.attachments}
    out = {a: dict(min_m=float("inf"), episode=None, frame=None, pair=None, gated=a not in robot.ungated) for a in index}
    for e, rows in episodes:
        for t, q in enumerate(_configs(robot, rows)):
            bounds = g.place(q)
            for a, idx in index.items():
                if not len(idx):
                    continue
                d, w = g.nearest(bounds, idx)
                if d < out[a]["min_m"]:
                    out[a].update(min_m=float(d), episode=int(e), frame=t, pair=[names[k] for k in g.pairs[w]])
    return out


def invalid_gated(contacts):
    return {a: v for a, v in contacts.items() if v["gated"] and v["min_m"] <= 0}


def pairs_below_margin(robot, episodes, config):
    """Gated robot pairs below their margin in the recorded state and command rows (diagnostic)."""
    g = Clearance(robot)
    names = [o.name for o in g.cm.geometryObjects]
    margins = pair_margins(g, config)
    active = np.flatnonzero(~skipped_pairs(g, config))
    hits = {}
    for e, (state, action) in episodes:
        for stream, rows in (("state", state), ("action", action)):
            for q in _configs(robot, rows):
                bounds = g.place(q)
                for k in active[bounds[active] < margins[active]]:
                    d = pin.computeDistance(g.cm, g.cd, int(k)).min_distance
                    if d < margins[k]:
                        key = " | ".join(names[x] for x in g.pairs[k])
                        h = hits.setdefault(key, dict(margin_m=float(margins[k]), rows=0, min_m=float("inf"),
                                                      episodes=set(), streams=set()))
                        h["rows"] += 1
                        h["min_m"] = min(h["min_m"], float(d))
                        h["episodes"].add(int(e))
                        h["streams"].add(stream)
    return {k: {**v, "episodes": sorted(v["episodes"]), "streams": sorted(v["streams"])}
            for k, v in sorted(hits.items(), key=lambda kv: kv[1]["min_m"])}


def run(ctx):
    config = ctx.cfg.get("checks", {}).get("swept_clearance")
    if config is None:
        raise ValueError("preflight requires checks.swept_clearance")
    r = ctx.robot
    arrays = [(e, ctx.src.arrays(e)) for e in ctx.episodes()]
    contacts = attachment_contacts(r, [(e, s) for e, (s, _) in arrays], config)
    invalid = invalid_gated(contacts)
    rows = sum(len(s) + len(a) for _, (s, a) in arrays)
    result = dict(episodes=[int(e) for e, _ in arrays], rows_state_plus_action=int(rows), policy=config,
                  sources_collision_free=bool(config.get("sources_collision_free")),
                  attachments=contacts, invalid_gated_attachments=sorted(invalid),
                  ungated_attachments=sorted(r.ungated),
                  pairs_below_margin=pairs_below_margin(r, arrays, config),
                  generation_allowed=not invalid)
    path = ctx.work / "preflight.json"
    path.write_text(json.dumps(result, indent=1, default=float))
    print(f"preflight: {len(arrays)} episodes, {rows} state+action rows; invalid gated attachments: {sorted(invalid) or 'none'}; "
          f"pairs below margin in source rows (diagnostic): {len(result['pairs_below_margin'])}; wrote {path}")
    return result
