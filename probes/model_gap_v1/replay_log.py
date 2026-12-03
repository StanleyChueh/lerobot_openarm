"""lerobot-replay plus a log: same arguments, same robot behaviour, and every tick's sent action and measured joint
positions are written to outputs/model_gap_probe/ep<k>_<time>.csv (so the model can be checked at the real joints).
Usage: python research/sim_free_augmentation/simbench/probes/model_gap_v1/replay_log.py <the usual lerobot-replay arguments>"""
import csv, os, time
from pathlib import Path

import cv2
import numpy as np

from lerobot.configs import parser
from lerobot.datasets import LeRobotDataset
from lerobot.processor import make_default_robot_action_processor
from lerobot.robots import make_robot_from_config
from lerobot.scripts.lerobot_replay import ReplayConfig
from lerobot.utils.constants import ACTION
from lerobot.utils.import_utils import register_third_party_plugins


def hold_order(A: np.ndarray, extra: int) -> list[int]:
    """Frame order with the longest run of identical commands (the hold) lengthened by `extra` ticks."""
    order = list(range(len(A)))
    if extra <= 0:
        return order
    same = np.all(A[1:] == A[:-1], axis=1)
    best, start = (0, 0), None
    for k, v in enumerate(list(same) + [False]):
        if v and start is None:
            start = k
        if not v and start is not None:
            best = max(best, (k - start, start)); start = None
    assert best[0] > 0, "no hold found"
    mid = best[1] + best[0] // 2 + 1  # a frame inside the hold
    return order[:mid] + [mid] * extra + order[mid:]


@parser.wrap()
def replay(cfg: ReplayConfig):
    proc = make_default_robot_action_processor()
    robot = make_robot_from_config(cfg.robot)
    ds = LeRobotDataset(cfg.dataset.repo_id, root=cfg.dataset.root, episodes=[cfg.dataset.episode])
    actions, names = ds.select_columns(ACTION), ds.features[ACTION]["names"]
    out = Path("outputs/model_gap_probe"); out.mkdir(parents=True, exist_ok=True)
    path = out / f"ep{cfg.dataset.episode}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    robot.connect()
    rows, dt, t0 = [], 1.0 / ds.fps, time.perf_counter()
    cams, jpgs = list(getattr(cfg.robot, "cameras", None) or {}), []  # camera frames, same tick as the joint row
    try:
        A = np.array([np.asarray(actions[i][ACTION]) for i in range(ds.num_frames)])
        order = hold_order(A, round(float(os.environ.get("PROBE_EXTRA_HOLD_S", "0")) * ds.fps))
        for k, i in enumerate(order):  # k = tick (CSV row, jpg name, clock); i = dataset frame
            a = {n: float(v) for n, v in zip(names, A[i])}
            obs = robot.get_observation()
            robot.send_action(proc((a, obs)))
            rows.append([i, round(time.perf_counter() - t0, 4)] + [a[n] for n in names] + [float(obs.get(n, float("nan"))) for n in names])
            jpgs += [(k, c, cv2.imencode(".jpg", cv2.cvtColor(obs[c], cv2.COLOR_RGB2BGR))[1]) for c in cams if c in obs]
            time.sleep(max(0.0, t0 + (k + 1) * dt - time.perf_counter()))  # pace by tick, not frame, or a repeated hold would make the rest run unpaced
    finally:
        robot.disconnect()
        for i, c, b in jpgs:
            (out / path.stem / c).mkdir(parents=True, exist_ok=True); b.tofile(out / path.stem / c / f"{i:05d}.jpg")
        with open(path, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["frame", "t"] + [f"a_{n}" for n in names] + [f"s_{n}" for n in names]); w.writerows(rows)
        print(f"[probe] wrote {path} ({len(rows)} ticks)")


if __name__ == "__main__":
    register_third_party_plugins()
    replay()
