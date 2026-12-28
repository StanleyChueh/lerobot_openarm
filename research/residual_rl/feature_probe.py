"""image_probe.py again, with GR00T's own averaged image tokens (what the residual sees) in place of the ResNet's.

    feature_probe.py     about 10 s on the CPU; needs image_probe.py's cache and outputs/residual/battery/cache

Diagnostic, run once on 2026-12-24 after the rebuild; no pass rule. Results: IMAGE_PROBE.md, last section.
"""
from functools import partial
from multiprocessing import Pool

import image_probe as probe
import numpy as np
import torch
from state_gain import DEMO, table

from lerobot_robot_openarm_umeow.residual import hands

CACHE = probe.HERE.parents[1] / "outputs/residual/battery/cache" / (DEMO.replace("/", "--") + ".npz")
KINDS = ("mean", "joints", "images", "both", "known position", "known position, mean")

if __name__ == "__main__":
    data, cache = dict(np.load(probe.CACHE)), np.load(CACHE)
    tokens = cache["view"]
    place = {e: hands(torch.as_tensor(np.stack(x["observation.state"])))[0].numpy() * 1000 for e, x in table(DEMO).groupby("episode_index")}
    rows = []
    for ep, position in zip(data["ep"], data["joints"][:, :3]):  # the probe's frame, found by its hand position
        gap = np.linalg.norm(place[ep] - position, axis=1)
        inside = np.flatnonzero(cache["episode"] == ep)
        rows.append(inside[np.abs(cache["frame"][inside] - gap.argmin()).argmin()])
        assert gap.min() < 0.01 and abs(cache["frame"][rows[-1]] - gap.argmin()) <= 2
    data["images"] = tokens[rows].astype(np.float32)
    with Pool(2) as pool:
        jobs = {(t, k): pool.apply_async(partial(probe.job, data), kwds=dict(before=t, kind=k)) for t in probe.TIMES for k in KINDS}
        miss = {k: np.linalg.norm(v.get()[0][:, :2], axis=1) for k, v in jobs.items()}
    for t in probe.TIMES:
        joints, both = miss[t, "joints"], miss[t, "both"]
        print(f"| {t} | {len(joints)} | " + " | ".join(f"{miss[t, k].mean():.2f}" for k in KINDS[:4])
              + f" | {100 * (both.mean() / joints.mean() - 1):+.0f} % | {probe.interval(both - joints).round(2)} | {miss[t, KINDS[4]].mean():.2f} |")
