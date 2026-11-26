"""Replay real OpenArm episodes in Isaac Sim (the user's IsaacLab fork, OPENARM_BI_CFG = v1_camera_isaac.usd) and
report right-arm <-> body contact from PhysX itself.

Two modes per episode:
  kinematic : every frame the joints are SET to the recorded observation.state (measured angles), one physics step,
              then PhysX's own contact pairs body_link0 <-> right links 3..fingers are read (signed separation, <0 =
              penetration). Same question as our pinocchio check, answered by Isaac's collision shapes.
  pd        : the arm is DRIVEN by the recorded action through OPENARM_BI_CFG's PD actuators with gravity, the way
              lerobot-replay drives the real arm; reports contact force and how far the body pushed the arm off the
              recorded real path.
Motor radians map to sim joints through calibration.json (all signs +1, offsets 0, so arm joints are identical).
Run (env_isaaclab): python -I r10_isaac_replay.py --demos demos.json --calib calibration.json --out out.json --headless"""
import argparse
import json

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--demos", required=True); ap.add_argument("--calib", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--episodes", default=None, help="comma list; default all")
ap.add_argument("--collision", default="usd", choices=["usd", "decomp"],
                help="usd = the asset as shipped (one convex hull per link); decomp = body + right links 3..7 re-cooked as convex decompositions (close to the real mesh)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaaclab_assets.robots.openarm import OPENARM_BI_CFG  # noqa: E402

GRIP_OPEN = 0.044  # sim finger joint at fully open (replay_real_dataset_in_sim.py / sim_bridge_common)
D = json.load(open(args.demos)); calib = json.load(open(args.calib)); names = D["names"]; fps = D["fps"]

sim = SimulationContext(SimulationCfg(dt=1 / 120, device="cuda:0"))
robot = Articulation(OPENARM_BI_CFG.replace(prim_path="/World/Robot"))  # spawns the USD now
if args.collision == "decomp":
    from pxr import PhysxSchema
    for ln in ["openarm_body_link0"] + [f"openarm_right_link{i}" for i in range(3, 8)]:
        col = sim.stage.GetPrimAtPath(f"/World/Robot/{ln}/collisions"); col.SetInstanceable(False)  # edit the shape in place
        for p in Usd.PrimRange(col):
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Set("convexDecomposition")
                d = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
                d.CreateMaxConvexHullsAttr(64); d.CreateHullVertexLimitAttr(64); d.CreateVoxelResolutionAttr(1000000); d.CreateShrinkWrapAttr(True)
sim.reset()
jn = robot.data.joint_names; bn = robot.body_names
print("bodies:", bn)

# what Isaac actually collides with: approximation + offsets of every collision prim on the body and right arm
stage = sim.stage; shapes = []
for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"), Usd.TraverseInstanceProxies()):
    s = str(p.GetPath())
    if p.HasAPI(UsdPhysics.CollisionAPI) and ("body_link0" in s or "openarm_right_" in s):
        g = lambda a: (p.GetAttribute(a).Get() if p.GetAttribute(a) else None)  # noqa: E731
        shapes.append(dict(path=s, type=p.GetTypeName(), approximation=g("physics:approximation"), enabled=g("physics:collisionEnabled"),
                           contact_offset=g("physxCollision:contactOffset"), rest_offset=g("physxCollision:restOffset")))
for r in shapes:
    print("collision:", r)

right = [b for b in bn if b.startswith("openarm_right_") and not any(k in b for k in ("link0", "link1", "link2"))]
view = SimulationManager.get_physics_sim_view().create_rigid_contact_view(
    "/World/Robot/openarm_body_link0", filter_patterns=[f"/World/Robot/{b}" for b in right], max_contact_data_count=4096)


def sim_targets(row):
    """{sim joint: value} for one recorded 16-vector (motor radians, grippers raw)."""
    v = dict(zip(names, row)); t = {}
    for side, P in (("left", "L"), ("right", "R")):
        c = calib[side]
        for j in range(1, 8):
            t[f"openarm_{side}_joint{j}"] = (v[f"{P}J{j}.pos"] - c["offset_rad"][f"joint{j}"]) / c["sign"][f"joint{j}"]
        g = c["gripper"]; f = min(1.0, max(0.0, (v[f"{P}J8.pos"] - g["closed_raw"]) / (g["open_raw"] - g["closed_raw"])))
        for n in jn:
            if n.startswith(f"openarm_{side}_finger_joint"):
                t[n] = f * GRIP_OPEN
    return torch.tensor([[t[n] for n in jn]], device=sim.device)


def contacts(dt):
    """min signed separation (m) and summed normal force (N) per right link vs body_link0, this step."""
    F, _, _, S, cnt, st = view.get_contact_data(dt=dt)
    F, S, cnt, st = F.cpu().numpy().ravel(), S.cpu().numpy().ravel(), cnt.cpu().numpy().reshape(-1), st.cpu().numpy().reshape(-1)
    out = {}
    for k, b in enumerate(right):
        if cnt[k]:
            sl = slice(st[k], st[k] + cnt[k]); out[b] = (float(S[sl].min()), float(np.abs(F[sl]).sum()))
    return out


dt = sim.get_physics_dt(); sub = round(1 / fps / dt)
ridx = [jn.index(f"openarm_right_joint{j}") for j in range(1, 8)]
res = dict(collision=args.collision, source=D["source"], usd=OPENARM_BI_CFG.spawn.usd_path, physics_dt=dt, substeps=sub, right_links=right, collision_shapes=shapes, episodes=[])
eps = D["episodes"] if not args.episodes else [e for e in D["episodes"] if e["episode"] in map(int, args.episodes.split(","))]
for ep in eps:
    row = dict(episode=ep["episode"], frames=len(ep["state"]))
    # --- kinematic: joints set to the measured state each frame
    worst = (1.0, None, None); touch = []
    for t, s in enumerate(ep["state"]):
        q = sim_targets(s); robot.write_joint_state_to_sim(q, torch.zeros_like(q)); robot.set_joint_position_target(q)
        robot.write_data_to_sim(); sim.step(render=False); robot.update(dt)
        c = contacts(dt)
        if c:
            b, (sep, _) = min(c.items(), key=lambda kv: kv[1][0])
            if sep < worst[0]:
                worst = (sep, t, b)
            if sep < 0:
                touch.append(t)
    row["kinematic"] = dict(min_separation_mm=None if worst[1] is None else round(1e3 * worst[0], 1), frame=worst[1],
                            link=None if worst[2] is None else worst[2].replace("openarm_right_", ""), penetrating_frames=len(touch),
                            first_last=[touch[0], touch[-1]] if touch else None)
    # --- pd: driven by the recorded action with gravity, from the first measured state
    q0 = sim_targets(ep["state"][0]); robot.write_joint_state_to_sim(q0, torch.zeros_like(q0)); robot.set_joint_position_target(q0)
    robot.write_data_to_sim(); sim.step(render=False); robot.update(dt)
    fmax = (0.0, None, None); dev = (0.0, None); worst = (1.0, None)
    for t, a in enumerate(ep["action"]):
        robot.set_joint_position_target(sim_targets(a))
        for _ in range(sub):
            robot.write_data_to_sim(); sim.step(render=False); robot.update(dt)
            for b, (sep, f) in contacts(dt).items():
                if f > fmax[0]:
                    fmax = (f, t, b)
                if sep < worst[0]:
                    worst = (sep, t)
        e = float((robot.data.joint_pos[0, ridx] - sim_targets(ep["state"][t])[0, ridx]).abs().max())
        if e > dev[0]:
            dev = (e, t)
    row["pd"] = dict(max_body_force_N=round(fmax[0], 2), force_frame=fmax[1], force_link=None if fmax[2] is None else fmax[2].replace("openarm_right_", ""),
                     min_separation_mm=None if worst[1] is None else round(1e3 * worst[0], 1),
                     max_right_joint_dev_from_real_deg=round(np.degrees(dev[0]), 2), dev_frame=dev[1])
    res["episodes"].append(row); print("RESULT", json.dumps(row), flush=True)

json.dump(res, open(args.out, "w"), indent=1)
import os  # noqa: E402
os._exit(0)  # app.close() hangs headless; results are already written
