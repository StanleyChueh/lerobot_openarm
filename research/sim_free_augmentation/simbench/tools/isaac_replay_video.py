"""Render real OpenArm episodes replayed in Isaac Sim (the user's IsaacLab fork, OPENARM_BI_CFG = v1_camera_isaac.usd,
self-collision on), two modes per episode, two cameras, with PhysX right-arm <-> body contact per frame.

  kinematic : joints SET to the recorded observation.state every frame (what the 3D model says the real arm did)
  pd        : joints DRIVEN by the recorded action through the PD actuators with gravity (what lerobot-replay-style
              sim replay does); the body can push the arm away, so contact shows up as force + deviation, not overlap

Collision: --collision decomp (default) re-cooks body_link0 and right links 3..7 as convex decompositions (close to the
real mesh); usd = the asset's shipped single convex hull per link. Same replay/contact logic as r10_isaac_replay.py.
Outputs per episode: OUT/ep{E}_{mode}_{cam}.npy (T,H,W,3 uint8) + OUT/ep{E}_metrics.json. Compose with isaac_replay_compose.py.
Run (env_isaaclab): python -I isaac_replay_video.py --demos demos.json --calib calibration.json --episodes 8,5,0 --out_dir OUT --headless --enable_cameras"""
import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--demos", required=True); ap.add_argument("--calib", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--episodes", required=True, help="comma list")
ap.add_argument("--collision", default="decomp", choices=["usd", "decomp"])
ap.add_argument("--bodycam_json", default=None, help="json with position_m + quat_wxyz (ROS optical) to replace the body_cam mount, e.g. the URDF-derived camera")
ap.add_argument("--width", type=int, default=480); ap.add_argument("--height", type=int, default=360)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaaclab_assets.robots.openarm import OPENARM_BI_CFG  # noqa: E402

GRIP_OPEN = 0.044
D = json.load(open(args.demos)); calib = json.load(open(args.calib)); names = D["names"]; fps = D["fps"]
OUT = Path(args.out_dir); OUT.mkdir(parents=True, exist_ok=True)

sim = SimulationContext(SimulationCfg(dt=1 / 120, device="cuda:0"))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=2500.0, color=(0.95, 0.95, 0.95)).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0, color=(0.95, 0.95, 0.95)))
robot = Articulation(OPENARM_BI_CFG.replace(prim_path="/World/Robot"))
# visual-only table (no collision): Pringles rig table top z = 0.200 m (r16_openarm_tracks/openarm_pringles/table_height.json)
_tab = sim_utils.CuboidCfg(size=(0.8, 1.1, 0.02), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.06, 0.06, 0.07), roughness=0.8))
_tab.func("/World/table", _tab, translation=(0.52, 0.0, 0.19))
# overview from the front-right; close-up on the front of the body column where the right gripper comes closest (z 0.33-0.40 m)
VIEWS = {"overview": ((1.25, -0.95, 1.05), (0.25, 0.0, 0.45)), "closeup": ((0.42, -0.38, 0.52), (0.02, 0.0, 0.37))}
# the user's Isaac body_cam (stack_ik_abs_visuomotor_env_cfg.py): silhouette-fitted mount on body_link0 (= world here),
# ROS convention, 640x480, focal 24 / aperture 25.2956 -> fx 607.2 px (real RealSense body cam fx 607.24)
BODYCAM = dict(pos=(0.05621, -0.00305, 0.83062), rot=(0.18720, -0.68244, 0.69543, -0.12490))
if args.bodycam_json:
    _b = json.load(open(args.bodycam_json)); BODYCAM = dict(pos=tuple(_b["position_m"]), rot=tuple(_b["quat_wxyz"]), source=args.bodycam_json)
cams = {k: Camera(CameraCfg(prim_path=f"/World/cam_{k}", update_period=0, height=args.height, width=args.width, data_types=["rgb"],
                            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0 if k == "overview" else 14.0, horizontal_aperture=20.955, clipping_range=(0.01, 20.0))))
        for k in VIEWS}
cams["bodycam"] = Camera(CameraCfg(prim_path="/World/cam_bodycam", update_period=0, height=480, width=640, data_types=["rgb"],
                                   spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=25.2956, clipping_range=(0.05, 4.0))))
if args.collision == "decomp":
    from pxr import PhysxSchema
    for ln in ["openarm_body_link0"] + [f"openarm_right_link{i}" for i in range(3, 8)]:
        col = sim.stage.GetPrimAtPath(f"/World/Robot/{ln}/collisions"); col.SetInstanceable(False)
        for p in Usd.PrimRange(col):
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Set("convexDecomposition")
                d = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
                d.CreateMaxConvexHullsAttr(64); d.CreateHullVertexLimitAttr(64); d.CreateVoxelResolutionAttr(1000000); d.CreateShrinkWrapAttr(True)
sim.reset()
for k, (eye, tgt) in VIEWS.items():
    cams[k].set_world_poses_from_view(torch.tensor([eye], device=sim.device), torch.tensor([tgt], device=sim.device))
cams["bodycam"].set_world_poses(torch.tensor([BODYCAM["pos"]], device=sim.device), torch.tensor([BODYCAM["rot"]], device=sim.device), convention="ros")
jn = robot.data.joint_names; bn = robot.body_names
right = [b for b in bn if b.startswith("openarm_right_") and not any(k in b for k in ("link0", "link1", "link2"))]
view = SimulationManager.get_physics_sim_view().create_rigid_contact_view(
    "/World/Robot/openarm_body_link0", filter_patterns=[f"/World/Robot/{b}" for b in right], max_contact_data_count=4096)


def sim_targets(row):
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
    """(min signed separation m or None, summed normal force N, closest link) right arm vs body_link0, this step."""
    F, _, _, S, cnt, st = view.get_contact_data(dt=dt)
    F, S, cnt, st = F.cpu().numpy().ravel(), S.cpu().numpy().ravel(), cnt.cpu().numpy().reshape(-1), st.cpu().numpy().reshape(-1)
    sep, force, link = None, 0.0, None
    for k, b in enumerate(right):
        if cnt[k]:
            sl = slice(st[k], st[k] + cnt[k]); s = float(S[sl].min()); force += float(np.abs(F[sl]).sum())
            if sep is None or s < sep:
                sep, link = s, b.replace("openarm_right_", "")
    return sep, force, link


def grab(frames, dt):
    for k, c in cams.items():
        c.update(dt, force_recompute=True); frames[k].append(c.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8))


dt = sim.get_physics_dt(); sub = round(1 / fps / dt); ridx = [jn.index(f"openarm_right_joint{j}") for j in range(1, 8)]
for _ in range(20):  # warm up the renderer
    sim.step(render=True)
for ep in [e for e in D["episodes"] if e["episode"] in map(int, args.episodes.split(","))]:
    E = ep["episode"]; M = dict(episode=E, collision=args.collision, usd=OPENARM_BI_CFG.spawn.usd_path, fps=fps, views={**VIEWS, "bodycam": BODYCAM}, kinematic=[], pd=[])
    frames = {k: [] for k in cams}
    for t, s in enumerate(ep["state"]):
        q = sim_targets(s); robot.write_joint_state_to_sim(q, torch.zeros_like(q)); robot.set_joint_position_target(q)
        robot.write_data_to_sim(); sim.step(render=True); robot.update(dt); sep, f, link = contacts(dt); grab(frames, dt)
        M["kinematic"].append(dict(sep_mm=None if sep is None else round(1e3 * sep, 1), link=link))
    for k, v in frames.items():
        np.save(OUT / f"ep{E}_kinematic_{k}.npy", np.stack(v))
    frames = {k: [] for k in cams}
    q0 = sim_targets(ep["state"][0]); robot.write_joint_state_to_sim(q0, torch.zeros_like(q0)); robot.set_joint_position_target(q0)
    robot.write_data_to_sim(); sim.step(render=False); robot.update(dt)
    for t, a in enumerate(ep["action"]):
        robot.set_joint_position_target(sim_targets(a)); best, fmax, flink = None, 0.0, None
        for i in range(sub):
            robot.write_data_to_sim(); sim.step(render=(i == sub - 1)); robot.update(dt); sep, f, link = contacts(dt)
            if sep is not None and (best is None or sep < best):
                best = sep
            if f > fmax:
                fmax, flink = f, link
        grab(frames, dt)
        dev = float((robot.data.joint_pos[0, ridx] - sim_targets(ep["state"][t])[0, ridx]).abs().max())
        M["pd"].append(dict(sep_mm=None if best is None else round(1e3 * best, 1), force_N=round(fmax, 2), link=flink, dev_deg=round(float(np.degrees(dev)), 2)))
    for k, v in frames.items():
        np.save(OUT / f"ep{E}_pd_{k}.npy", np.stack(v))
    json.dump(M, open(OUT / f"ep{E}_metrics.json", "w"))
    kin = [r["sep_mm"] for r in M["kinematic"] if r["sep_mm"] is not None]; pd = M["pd"]
    print("RESULT", E, "kinematic min sep", min(kin) if kin else None, "penetrating", sum(x < 0 for x in kin),
          "| pd max force", max(r["force_N"] for r in pd), "max dev deg", max(r["dev_deg"] for r in pd), flush=True)
import os  # noqa: E402
os._exit(0)
