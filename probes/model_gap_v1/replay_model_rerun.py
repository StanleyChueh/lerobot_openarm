"""Replay one episode of a real OpenArm dataset on a URDF model, next to the real body camera, as a Rerun recording.
Joint values are the MEASURED ones (observation.state) mapped through calibration.json, as the driver does.
Usage (from the repo root, in a clean env so ROS's Python does not leak in):
  env -i HOME=$HOME PATH=/usr/bin:/bin .venv/bin/python probes/model_gap_v1/replay_model_rerun.py \
    --urdf <official_v1.urdf> --package-dir /home/csl/Stanley_ws --episode 8 --out demo8.rrd
Open with: .venv/bin/rerun demo8.rrd"""
import argparse, glob, json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np, pandas as pd, pinocchio as pin, rerun as rr
from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_bridge_common import load_calibration, motor_action_to_sim_joints

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True); ap.add_argument("--package-dir", required=True)
ap.add_argument("--repo", default="ethanCSL/openarm_pringles_lerobot_real_10_v00"); ap.add_argument("--revision", default="cebdee98")
ap.add_argument("--episode", type=int, default=8); ap.add_argument("--camera", default="body_cam")
ap.add_argument("--calibration", default=str(Path(__file__).resolve().parents[2] / "calibration.json"))
ap.add_argument("--out", required=True)
a = ap.parse_args()

root = snapshot_download(a.repo, repo_type="dataset", revision=a.revision, allow_patterns=["meta/*", "data/*"])
info = json.load(open(f"{root}/meta/info.json")); fps = info["fps"]; names = info["features"]["observation.state"]["names"]
df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/*/*.parquet")))
ep = df[df.episode_index == a.episode].sort_values("frame_index")
assert len(ep), f"episode {a.episode} not in {a.repo}"
calib = load_calibration(a.calibration)

model = pin.buildModelFromUrdf(a.urdf); data = model.createData()
geom = pin.buildGeomFromUrdf(model, a.urdf, pin.GeometryType.VISUAL, package_dirs=[a.package_dir]); gdata = geom.createData()

rr.init(f"openarm_ep{a.episode}_model_replay"); rr.save(a.out)
rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
for g in geom.geometryObjects:  # meshes once; poses per frame below
    v = np.asarray(g.geometry.vertices()); t = np.array([[(tri := g.geometry.tri_indices(k))[0], tri[1], tri[2]] for k in range(g.geometry.num_tris)])
    hot = "right" in g.name and any(k in g.name for k in ("finger", "hand", "link7"))
    color = [230, 60, 60] if hot else [90, 140, 220] if "body" in g.name else [180, 180, 180]
    rr.log(f"world/robot/{g.name}", rr.Mesh3D(vertex_positions=v, triangle_indices=t, albedo_factor=color), static=True)

# real camera: cut this episode's segment out of the shared video file
key = f"observation.images.{a.camera}"
meta = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{root}/meta/episodes/*/*.parquet")); m = meta[meta.episode_index == a.episode].iloc[0]
vid = hf_hub_download(a.repo, info["video_path"].format(video_key=key, chunk_index=int(m[f"videos/{key}/chunk_index"]),
                      file_index=int(m[f"videos/{key}/file_index"])), repo_type="dataset", revision=a.revision)
tmp = Path(tempfile.mkdtemp())
subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(m[f"videos/{key}/from_timestamp"]), "-i", vid, "-frames:v", str(len(ep)),
                "-q:v", "3", str(tmp / "%05d.jpg")], check=True)
jpgs = sorted(tmp.glob("*.jpg"))

for i, state in enumerate(ep["observation.state"]):
    sj = motor_action_to_sim_joints(dict(zip(names, map(float, state))), calib)
    q = pin.neutral(model)
    for jn, val in sj.items():
        if model.existJointName(jn):
            q[model.joints[model.getJointId(jn)].idx_q] = val
    pin.forwardKinematics(model, data, q); pin.updateGeometryPlacements(model, data, geom, gdata)
    rr.set_time("frame", sequence=i); rr.set_time("time", duration=i / fps)
    for g, M in zip(geom.geometryObjects, gdata.oMg):
        rr.log(f"world/robot/{g.name}", rr.Transform3D(translation=M.translation, mat3x3=M.rotation))
    if i < len(jpgs):
        rr.log(f"camera/{a.camera}", rr.EncodedImage(path=jpgs[i]))
    for k, v in sj.items():
        if k.startswith("openarm_right"):
            rr.log(f"joints/{k}", rr.Scalars(v))
print(f"wrote {a.out}: {len(ep)} frames, {len(geom.geometryObjects)} meshes, {len(jpgs)} camera frames")
