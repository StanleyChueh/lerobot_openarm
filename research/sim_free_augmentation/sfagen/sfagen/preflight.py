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


def source_pair_minima(ctx, config, wait_s=1800):
    """R12 source margins: {pair: closest it comes in the source state+action rows} = pairs_below_margin(all episodes)[pair]['min_m'].
    Speed P2: computed per episode (rows are independent, min is exact in any order) and cached in cache/source_margins/,
    so the plan workers, which all need the same table, share the work: a worker claims an episode with an O_EXCL lock
    file, computes it, then waits for the episodes others claimed. The key hashes the robot config, the URDF bytes, the
    margin settings and the episode's state/action bytes. shortcut: mesh files are not hashed; a mesh edited between two runs
    in the SAME run dir would reuse stale entries."""
    import hashlib, os, time
    from pathlib import Path
    r = ctx.robot; d = ctx.cache_dir / "source_margins"; d.mkdir(exist_ok=True)
    base = hashlib.sha256(json.dumps(r.cfg, sort_keys=True, default=str).encode() + json.dumps(config, sort_keys=True, default=str).encode())
    base.update(Path(r.cfg["urdf"] if Path(r.cfg["urdf"]).is_absolute() else ctx.base / r.cfg["urdf"]).read_bytes())
    files = {}
    for e in ctx.episodes():
        S, A = ctx.src.arrays(e); h = base.copy()
        for x in (S, A):
            x = np.ascontiguousarray(x); h.update(f"{x.dtype}{x.shape}".encode()); h.update(x.tobytes())
        files[e] = (d / f"ep{e}_{h.hexdigest()[:24]}.json", (S, A))
    for e, (f, arrays) in files.items():
        if f.exists():
            continue
        try:
            fd = os.open(f.with_suffix(".lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue                                  # another worker computes it
        m = {k: v["min_m"] for k, v in pairs_below_margin(r, [(e, arrays)], config).items()}
        tmp = f.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(json.dumps(m)); os.replace(tmp, f)
    out = {}; t0 = time.time()
    for e, (f, arrays) in files.items():
        while not f.exists():
            if time.time() - t0 > wait_s:             # claimer died: compute it here (same values)
                f.write_text(json.dumps({k: v["min_m"] for k, v in pairs_below_margin(r, [(e, arrays)], config).items()}))
                break
            time.sleep(0.5)
        for k, v in json.loads(f.read_text()).items():
            out[k] = min(out.get(k, float("inf")), v)
    return dict(sorted(out.items(), key=lambda kv: kv[1]))   # closest first, like pairs_below_margin (consumers look pairs up by name)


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
