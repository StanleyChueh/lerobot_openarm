"""Data for the R09 3D pipeline explainer (read-only on runs; CPU).

One source demo E: the robot's gated collision meshes (vertex-clustered), and per-frame mesh placements, gripper TCP,
object pose and the closest certificate pair (slack to its margin + witness points) for three trajectories:
  source   = the real recording;
  accepted = the selected v05 candidate of E with the largest object shift (arrays as saved by the run);
  rejected = the v05 target of E nearest REJ_XY whose v05 record failed on body clearance, re-planned here with the
             same planner and clearance repair switched off, to show what the repair could not fix.
Options: --alt=CONFIG  a second robot model (same kinematics, e.g. the original gripper rail): its differing meshes and, per source
                      frame, the closest right-arm <-> body pair + signed depth inside the body column, for a model toggle;
         --work=DIR    Context work dir (default RUN_DIR/all; pass a copy to keep the run untouched).
Usage: r09_explainer_data.py RUN_DIR CONFIG OUT.json [E=8] [REJ_X REJ_Y] [--alt=CONFIG] [--work=DIR]"""
import json, sys
from pathlib import Path

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfagen"))
from sfagen.checks import Checker  # noqa: E402
from sfagen.clearance import Clearance  # noqa: E402
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen.swept import pair_margins, skipped_pairs  # noqa: E402
from sfagen.workspace_plan import plan_with_time_scale  # noqa: E402


def decimate(V, F, cell=.004):
    """Vertex clustering: snap to a `cell` grid, average each cluster, drop collapsed triangles."""
    _, inv, cnt = np.unique(np.floor(V / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel(); W = np.zeros((len(cnt), 3)); np.add.at(W, inv, V); W /= cnt[:, None]
    G = inv[F]; G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])]
    return W, np.unique(np.sort(G, 1), axis=0) if len(G) else G


def trajectory(robot, cl, pairs, margins, state, obj, step=2):
    parts = robot.split(state); names = [g.name for g in cl.cm.geometryObjects]; out = []
    for t in range(0, len(state), step):
        x = robot.q_full({s: parts[s][t] for s in robot.arms}, {s: parts["g" + s][t] for s in robot.arms if "g" + s in parts})
        b = cl.place(x); pin.updateFramePlacements(robot.m, robot.d)
        d, i = cl.nearest(b, pairs, margins)
        res = cl.cd.distanceResults[i]
        a, c = res.getNearestPoint1(), res.getNearestPoint2()
        geo = [np.r_[M.translation, pin.Quaternion(M.rotation).coeffs()] for M in cl.cd.oMg]  # x y z qx qy qz qw
        out.append(dict(t=t, g=np.round(geo, 4).tolist(), tcp={s: np.round(robot.d.oMf[robot.tcp[s]].translation, 4).tolist() for s in robot.arms},
                        obj=np.round(obj(t)[:3, 3], 4).tolist(), slack_mm=round(1000 * d, 1),
                        pair=[names[k] for k in cl.pairs[i]], margin_mm=round(1000 * margins[i]), wit=[np.round(a, 4).tolist(), np.round(c, 4).tolist()]))
    return out


def tris(g):
    return np.array([[t[0], t[1], t[2]] for t in (g.geometry.tri_indices(j) for j in range(g.geometry.num_tris))], int)


class BodyGap:
    """closest right-arm part (links 3.., hand, fingers; no camera mounts) to the body, and the signed gap of the right
    gripper to the body column (60 mm box, z 0.30-0.60 m in the body frame; negative = inside)."""
    def __init__(self, robot):
        self.r = robot; self.cm = robot.col.copy(); self.cm.removeAllCollisionPairs(); n = self.names = [g.name for g in self.cm.geometryObjects]
        self.b = n.index("openarm_body_link0_0")
        for i, x in enumerate(n):
            if x.startswith("openarm_right_") and "camera" not in x and not any(k in x for k in ("link0", "link1", "link2")):
                self.cm.addCollisionPair(pin.CollisionPair(self.b, i))
        self.cd = pin.GeometryData(self.cm); G = self.cm.geometryObjects
        self.grip = [i for i, x in enumerate(n) if x.startswith("openarm_right_") and ("hand" in x or "finger" in x)]
        self.V = {i: np.asarray(G[i].geometry.vertices()) for i in self.grip + [self.b]}
        c = self.V[self.b]; c = c[(c[:, 2] > .30) & (c[:, 2] < .60)]; self.lo, self.hi = c.min(0), c.max(0); self.lo[2], self.hi[2] = .30, .60

    def __call__(self, x):
        pin.updateGeometryPlacements(self.r.m, self.r.d, self.cm, self.cd, x)
        d = [pin.computeDistance(self.cm, self.cd, k).min_distance for k in range(len(self.cm.collisionPairs))]; k = int(np.argmin(d))
        res = self.cd.distanceResults[k]; Mb = self.cd.oMg[self.b]
        P = np.vstack([self.V[i] @ self.cd.oMg[i].rotation.T + self.cd.oMg[i].translation for i in self.grip]); pb = (P - Mb.translation) @ Mb.rotation
        ins = np.all((pb > self.lo) & (pb < self.hi), 1)
        gap = np.where(ins, -np.min(np.minimum(pb - self.lo, self.hi - pb), 1), np.linalg.norm(np.maximum(0, np.maximum(self.lo - pb, pb - self.hi)), axis=1)).min()
        return dict(mm=round(1000 * d[k], 1), part=self.names[self.cm.collisionPairs[k].second], depth_mm=round(1000 * float(gap), 1),
                    wit=[np.round(res.getNearestPoint1(), 4).tolist(), np.round(res.getNearestPoint2(), 4).tolist()])


def body_series(robot, state, step=2):
    bg = BodyGap(robot); parts = robot.split(state)
    return [bg(robot.q_full({s: parts[s][t] for s in robot.arms}, {s: parts["g" + s][t] for s in robot.arms if "g" + s in parts}))
            for t in range(0, len(state), step)]


def main():
    opt = {a.split("=", 1)[0][2:]: a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--")}
    argv = [a for a in sys.argv if not a.startswith("--")]
    run, cfg, out = Path(argv[1]).resolve(), Path(argv[2]).resolve(), Path(argv[3])
    E = int(argv[4]) if len(argv) > 4 else 8
    rej_xy = np.array([float(argv[5]), float(argv[6])]) if len(argv) > 6 else np.array([.153, .088])
    ctx = Context(cfg, opt.get("work", run / "all")); robot = ctx.robot
    ck = Checker(ctx); ck.envelope(ctx.episodes())
    rec = Recon(ctx, E, "cpu"); k = 0; o = rec.objects[k]; src_xy = np.asarray(o["table"])[:2, 3]
    policy = ctx.cfg["checks"]["swept_clearance"]; cl = Clearance(robot)
    pairs = np.flatnonzero(~skipped_pairs(cl, policy)); margins = pair_margins(cl, policy)
    meshes = []
    for g in cl.cm.geometryObjects:
        V, F = np.asarray(g.geometry.vertices()), tris(g)
        if "hand" not in g.name and "finger" not in g.name:  # the gripper keeps full detail (rail end, finger edges)
            V, F = decimate(V, F)
        meshes.append(dict(name=g.name, v=np.round(V, 4).ravel().tolist(), f=F.ravel().tolist()))
    sel = json.loads((run / "selection.json").read_text())["selection"]
    acc = max((r for r in sel if r["source"] == E and r["family"] == "object_workspace"), key=lambda r: r["shift_cm"])
    za = np.load(run / acc["group"] / f"candidates/ep{E}/{acc['key']}.npz")
    checks = json.loads((run / "all" / f"candidates/ep{E}/checks.json").read_text())
    ot = json.loads((run / "all" / f"candidates/ep{E}/generation_manifest.json").read_text())["config"]["variations"]["object_targets"]
    body = [(kk, np.asarray(ot["positions_xy_m"][int(kk.split("_target_")[1][:3])])) for kk, v in checks.items()
            if "_target_" in kk and not v["pass"] and "body_link0" in json.dumps(v.get("error", ""))]
    rk, rxy = min(body, key=lambda kv: np.linalg.norm(kv[1] - rej_xy))
    ctx.cfg["plan"]["clearance_repair"] = False  # show the unrepaired plan
    ow = ctx.cfg["variations"]["object_targets"]
    d = np.r_[rxy - src_xy, 0.]
    rp = plan_with_time_scale(rec, k, d, ck, tuple(ow.get("time_scales", (1.0,))), ow.get("approach_margin_m", .10),
                              action_bounds=bool(ctx.cfg["plan"].get("action_aware_bounds")), margin=float(ctx.cfg["plan"].get("action_bound_margin_rad", 0.)),
                              wide=bool(ow.get("wide_blend")), blend_space="cartesian")
    ctx.cfg["plan"]["clearance_repair"] = True
    marks = {key: int(v) for key, v in rp["marks"].items() if key.startswith("t_")}
    body = dict(main=body_series(robot, rec.state))
    alt = None
    if "alt" in opt:
        ar = Context(opt["alt"], opt.get("work", run / "all")).robot; ag = Clearance(ar).cm.geometryObjects
        diff = [i for i, (g, h) in enumerate(zip(cl.cm.geometryObjects, ag)) if np.asarray(g.geometry.vertices()).shape != np.asarray(h.geometry.vertices()).shape
                or not np.allclose(np.asarray(g.geometry.vertices()), np.asarray(h.geometry.vertices()))]
        alt = dict(config=str(Path(opt["alt"]).resolve()), meshes=[dict(index=i, name=ag[i].name, v=np.round(np.asarray(ag[i].geometry.vertices()), 4).ravel().tolist(),
                                                                       f=tris(ag[i]).ravel().tolist()) for i in diff])
        body["alt"] = body_series(ar, rec.state)
    # deepest over EVERY frame (the playback series above is every 2nd frame and can miss the worst one)
    deep = {k: min(f["depth_mm"] for f in body_series(rb, rec.state, step=1)) for k, rb in (("main", robot), ("alt", ar if alt else None)) if rb is not None}
    trajs = dict(
        source=dict(label=f"real demo {E}", xy=src_xy.tolist(), w=[0.0] * rec.T,
                    frames=trajectory(robot, cl, pairs, margins, rec.state, lambda t: rec.obj_pose(k, t))),
        accepted=dict(label=f"accepted: {acc['key']} ({acc['shift_cm']:.1f} cm)", xy=acc["pos"], w=np.round(za["w"], 3).tolist(),
                      frames=trajectory(robot, cl, pairs, margins, za["state"].astype(float), lambda t: za["objects"][k][t]),
                      checks={kk: checks.get(acc["key"], {}).get(kk) for kk in ("speed_ratio_to_real_max", "accel_ratio_to_real_max")}),
        rejected=dict(label=f"rejected: {rk} ({100 * np.linalg.norm(d[:2]):.1f} cm)", xy=rxy.tolist(), w=np.round(rp["w"], 3).tolist(),
                      frames=trajectory(robot, cl, pairs, margins, rp["state"], lambda t: rp["objects"][k][t]),
                      v05_error=checks[rk]["error"]))
    out.write_text(json.dumps(dict(source=E, fps=ctx.src.fps, marks=marks, object=dict(name=o["name"], dims=o["dims"]),
                                   tcp_frame={s: robot.m.frames[robot.tcp[s]].name for s in robot.arms},
                                   config=str(cfg), meshes=meshes, trajectories=trajs, body=body, body_deep=deep, alt=alt), separators=(",", ":")))
    print(out, out.stat().st_size // 1024, "KB;", "accepted", acc["key"], "rejected", rk, rxy.tolist(),
          "min slack mm:", {n: min(f["slack_mm"] for f in t["frames"]) for n, t in trajs.items()},
          "source deepest (all frames):", deep,
          "alt meshes:", [m["name"] for m in alt["meshes"]] if alt else None)


if __name__ == "__main__":
    main()
