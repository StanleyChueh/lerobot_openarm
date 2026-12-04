# Load each local Franka source dataset with LeRobot and check state/action against the raw RoboTwin HDF5 (episodes 0-9).
import json, sys, h5py, numpy as np
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
D = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_data")
out = {}
for t in ["move_can_pot", "place_container_plate", "place_empty_cup", "stack_blocks_three", "stack_blocks_two"]:
    root = D / "robotwin2_franka_pilot" / t; raw = D / "robotwin2_franka_raw/extracted" / t / "franka_clean_50"
    ds = LeRobotDataset(f"local/robotwin2_franka_{t}", root=root)
    hf = ds.hf_dataset.with_format("numpy"); S = np.stack(hf["observation.state"]); A = np.stack(hf["action"]); E = np.asarray(hf["episode_index"])
    lens = []
    for e in range(10):
        V = h5py.File(raw / f"data/episode{e}.hdf5", "r")["joint_action/vector"][:].astype(np.float32)
        m = E == e; assert np.array_equal(S[m], V), (t, e); assert np.array_equal(A[m], np.r_[V[1:], V[-1:]]), (t, e); lens.append(int(m.sum()))
    f = ds[0]; shapes = {k: list(v.shape) for k, v in f.items() if k.startswith("observation.images")}
    tasks = sorted(set(ds.meta.tasks.index))
    out[t] = dict(episodes=ds.num_episodes, frames=ds.num_frames, lens=lens, dim=int(S.shape[1]), shapes=shapes, tasks=tasks,
                  names=ds.meta.features["observation.state"]["names"])
    print(t, ds.num_episodes, ds.num_frames, lens, shapes, len(tasks), "tasks", flush=True)
json.dump(out, open("verify_franka.json", "w"), indent=1)
