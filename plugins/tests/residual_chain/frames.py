"""Pictures and joints of a recorded battery run, from inside its insertion, for the stand-in robot. frames.py <out>"""
import sys

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO, EPISODE, FIRST, N, STEP = "ethanCSL/eval_openarm_battery_insertion_real_async_rtc_groot_v02", 7, 400, 90, 3
data = LeRobotDataset(REPO, return_uint8=True)
items = [data[int(data.meta.episodes[EPISODE]["dataset_from_index"]) + FIRST + i * STEP] for i in range(N)]
np.save(sys.argv[1] + "/images.npy", np.stack([[item[k].permute(1, 2, 0).numpy() for k in data.meta.camera_keys] for item in items]))
np.savez(sys.argv[1] + "/start.npz", names=[k.removeprefix("observation.images.") for k in data.meta.camera_keys],
         state=np.stack([item["observation.state"] for item in items]), action=np.stack([item["action"] for item in items]))
