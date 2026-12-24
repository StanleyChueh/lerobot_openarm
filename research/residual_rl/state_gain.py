"""How strongly does the frozen battery GR00T follow its joint state?

One right-arm joint of the sent state is shifted by +0.03 and -0.03 rad, the images and the noise stay the same.
Gain = shift of the decoded absolute target / shift of the state. 1 = the target follows the state, 0 = it ignores it.

    state_gain.py               60 insertion-phase frames on the real model: insertion_frames.json, state_gain.npz, tables
    state_gain.py --self-check  same path with only the network faked, known gain 0.6

Fixed before the first run: "chunk step k" is row k of the chunk, counted from 0, so it is the target k ticks after the
observation. Numbers are medians over frames and both signs, per joint, then the median of the seven joints.

`predict(frame, state, seed)` is the policy server's path (its own observation helper, pre- and post-processing, whole chunk
decoded at once). `frame` holds what the robot sends besides the joints: body_cam, wrist_cam, right_wrist_cam (480x640x3
uint8 RGB) and task. `state` is the 16 joints in dataset order.
"""
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
import torch
from huggingface_hub import snapshot_download
from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot_robot_openarm_umeow.common import DEFAULT_URDF, MOTOR_KEYS
from lerobot_robot_openarm_umeow.policy_loading import load_bf16

HERE = Path(__file__).parent
CHECKPOINT = "ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02"
DEMO = "ethanCSL/openarm_insertbattery_lerobot_real_v02"
EVAL = "ethanCSL/eval_openarm_battery_insertion_real_async_rtc_groot_v02"
SKIP = {DEMO: (22, 23), EVAL: ()}  # demos without the full gripper sequence
RIGHT = np.array([MOTOR_KEYS.index(f"RJ{n}.pos") for n in range(1, 8)])  # 0, 2, ... 12
DELTA = np.array([0.03, -0.03])
ROWS = (1, 5, 10)


@cache
def dataset(repo):
    root = (snapshot_download(DEMO, repo_type="dataset", revision="v3.0", local_files_only=True) if repo == DEMO
            else Path.home() / ".cache/huggingface/lerobot" / EVAL)
    data = LeRobotDataset(repo, root=root, return_uint8=True)
    assert data.features["observation.state"]["names"] == data.features["action"]["names"] == MOTOR_KEYS
    return data


@cache
def table(repo):
    files = sorted((Path(dataset(repo).root) / "data").rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files]).sort_values("index")


@cache
def processors():
    path = snapshot_download(CHECKPOINT, local_files_only=True)
    config = PreTrainedConfig.from_pretrained(path)
    return path, config, *make_pre_post_processors(config, pretrained_path=path)


@cache
def load_model():
    """(policy, preprocess, postprocess), loaded once as the policy server does: fp32 on the CPU, bf16 on the GPU."""
    path, config, preprocess, postprocess = processors()
    policy = load_bf16(lambda c: get_policy_class(c.type).from_pretrained(path, config=c), config)
    return policy.to(config.device), preprocess, postprocess


def predict(frame: dict, state: np.ndarray, seed: int) -> np.ndarray:
    """(16 ticks, 16 joints) absolute targets."""
    policy, preprocess, postprocess = load_model()
    raw = {**dict(zip(MOTOR_KEYS, state)), **frame}
    batch = preprocess(raw_observation_to_observation(raw, dataset(DEMO).features, policy.config.image_features))
    torch.manual_seed(seed)
    return postprocess(policy.predict_action_chunk(batch))[0].cpu().numpy()


def state_shifts(frame, state, seed):
    """Unshifted targets (16, 16) and their shifts [shifted joint, sign, row, target joint] for the right arm."""
    base = predict(frame, state, seed)
    shift = np.empty((7, 2, 16, 7), np.float32)
    for j, joint in enumerate(RIGHT):
        for s, d in enumerate(DELTA):
            moved = state.copy()
            moved[joint] += d
            shift[j, s] = (predict(frame, moved, seed) - base)[:, RIGHT]
    return base, shift


def gains(shift):
    """[frame, shifted joint, sign, row, target joint]"""
    return shift / DELTA[:, None, None]


def own(x):
    """The diagonal, each joint's effect on its own target: [frame, joint, sign, row]"""
    return np.moveaxis(np.diagonal(x, axis1=1, axis2=4), -1, 1)


def hand_distance(states):
    model = pin.buildModelFromUrdf(DEFAULT_URDF)
    data, q, out = model.createData(), np.zeros(model.nq), []
    tcp = [model.getFrameId(f"openarm_{side}_hand_tcp") for side in ("right", "left")]
    for s in states:
        q[0:7], q[9:16] = s[1:14:2], s[0:14:2]
        pin.framesForwardKinematics(model, data, q)
        out.append(np.linalg.norm(data.oMf[tcp[0]].translation - data.oMf[tcp[1]].translation))
    return np.array(out)


def choose_frames(n=30):
    """n frames per dataset, even over episodes and over the insertion phase (right gripper has closed, hands < 100 mm)."""
    chosen = []
    for repo in (DEMO, EVAL):
        phase = {}
        for ep, x in table(repo).groupby("episode_index"):
            closed = np.flatnonzero(np.stack(x["action"])[:, 14] > -0.65)  # open -1.28, closed 0.06
            near = np.flatnonzero(hand_distance(np.stack(x["observation.state"])) < 0.1)
            near = near[(near >= closed[0]) & (near <= len(x) - 16)]  # a whole recorded chunk must follow
            if ep not in SKIP[repo]:
                phase[int(ep)] = near
        for k in range(n):
            ep = list(phase)[k * len(phase) // n]
            part = (k * 11 % n + 0.5) / n  # every part of the phase once, in an order unrelated to the episode number
            chosen.append({"dataset": repo, "episode": ep, "frame": int(phase[ep][int(part * len(phase[ep]))])})
    return chosen


def read_frame(where):
    """(frame, state, the 16 recorded actions that follow) of one entry of insertion_frames.json."""
    data = dataset(where["dataset"])
    i = int(data.meta.episodes[where["episode"]]["dataset_from_index"]) + where["frame"]
    item, rows = data[i], table(where["dataset"]).iloc[i:i + 16]
    assert (item["episode_index"], item["frame_index"]) == (where["episode"], where["frame"])
    frame = {k.removeprefix("observation.images."): item[k].permute(1, 2, 0).numpy() for k in data.meta.camera_keys}
    return {**frame, "task": item["task"]}, item["observation.state"].numpy(), np.stack(rows["action"])


def limits():
    """Range the network sees of each right-arm joint, and range [row, joint] its relative answer is clipped to."""
    _, _, preprocess, postprocess = processors()
    state = next(s for s in preprocess.steps if hasattr(s, "clip_outliers")).stats["observation.state"]
    motion = next(s for s in postprocess.steps if hasattr(s, "raw_stats")).raw_stats["relative_action"]["single_arm"]
    return ([np.asarray(state[k])[RIGHT] for k in ("min", "max")],
            [np.asarray(motion[k])[:16, RIGHT] for k in ("min", "max")])


class FakePolicy:
    """Replaces only the network: target = base + COUPLING x (state change it sees), answered in its normalised form."""

    coupling = 0.6 * np.eye(7)
    coupling[4, 1] = 0.2  # shifting RJ2 also moves RJ5: catches swapped axes, which equal diagonal values would not

    def __init__(self, config, base):
        self.config, self.base = config, base

    def predict_action_chunk(self, batch):
        (lo, hi), (rel_lo, rel_hi) = limits()
        seen = batch["state"][0, 0, RIGHT].double().cpu().numpy()
        change = (seen + 1) / 2 * (hi - lo) + lo - self.base[RIGHT]
        out = np.zeros((1, 16, 16))
        out[0][:, RIGHT] = 2 * (self.coupling @ change - change - rel_lo) / (rel_hi - rel_lo) - 1
        return torch.tensor(out, dtype=torch.float32)


def self_check():
    global load_model
    _, config, preprocess, postprocess = processors()
    state = np.zeros(16, np.float32)
    state[RIGHT] = np.mean(limits()[0], axis=0)  # mid-range, so nothing is clipped
    load_model = lambda: (FakePolicy(config, state), preprocess, postprocess)  # noqa: E731
    frame, _, _ = read_frame(choose_frames()[0])
    gain = gains(state_shifts(frame, state, 0)[1][None])
    print("gain per joint, median:", np.round(np.median(own(gain), axis=(0, 2, 3)), 3))
    error = max(np.abs(own(gain) - 0.6).max(), np.abs(gain[0] - FakePolicy.coupling.T[:, None, None]).max())
    assert error < 0.005, error
    print("self-check passed: 0.60 for every joint, sign and row; RJ2 to RJ5 0.20; everything else 0")


def measure():
    where = choose_frames()
    (HERE / "insertion_frames.json").write_text("[\n" + ",\n".join(map(json.dumps, where)) + "\n]\n")
    load_model()  # before the videos, to keep the memory peak down
    base, again, shift, state, recorded, shift2 = [], [], [], [], [], []
    for n, w in enumerate(where):
        frame, s, a = read_frame(w)
        b, d = state_shifts(frame, s, seed=0)
        for values, x in ((base, b), (again, predict(frame, s, 0)), (shift, d), (state, s), (recorded, a)):
            values.append(x)
        if n % 4 == 0:
            shift2.append(state_shifts(frame, s, seed=1)[1])
        print(f"{n + 1}/{len(where)}", w, flush=True)
    np.savez_compressed(HERE / "state_gain.npz", shift=shift, base=base, again=again, state=state, recorded=recorded,
                        shift_seed2=shift2, frame_seed2=np.arange(0, len(where), 4), delta=DELTA,
                        demo=[w["dataset"] == DEMO for w in where], axes="shift: frame, shifted joint, sign, row, target joint")


def report():
    z = np.load(HERE / "state_gain.npz")
    shift, base, state, demo = z["shift"], z["base"], z["state"], z["demo"]
    gain, g = gains(shift), own(gains(shift))
    (lo, hi), (rel_lo, rel_hi) = limits()

    def line(name, x, rows=ROWS):
        """Per-joint medians, then the median of the seven and the 5-95 % range of all values, per row."""
        for r in rows:
            joints = np.nanmedian(x[..., r], axis=(0, 2))
            p5, p95 = np.nanpercentile(x[..., r], (5, 95))
            print(f"| {name} | {r} | " + " | ".join(f"{v:.2f}" for v in joints) + f" | **{np.median(joints):.2f}** | {p5:.2f} to {p95:.2f} |")

    print("same frame, same seed, largest difference:", np.abs(z["again"] - base).max())
    print("| | step | RJ1 | RJ2 | RJ3 | RJ4 | RJ5 | RJ6 | RJ7 | median of joints | 5-95 % |\n" + "|---" * 11 + "|")
    line("all", g)
    for r in ROWS:
        print(f"| 5-95 % | {r} | " + " | ".join("{:.2f} to {:.2f}".format(*np.percentile(g[:, j, :, r], (5, 95))) for j in range(7)) + " | | |")
    line("demo", g[demo])
    line("eval", g[~demo])
    line("+0.03", g[:, :, :1])
    line("-0.03", g[:, :, 1:])
    odd = np.abs(g[:, :, 0] - g[:, :, 1])
    print("|gain at +0.03 minus gain at -0.03|, median and 95 %, steps 1 5 10:", [f"{np.median(odd[..., r]):.3f} {np.percentile(odd[..., r], 95):.3f}" for r in ROWS])
    line("seed 1", own(gains(z["shift_seed2"])))
    line("seed 0, same frames", g[z["frame_seed2"]])
    line("all", g, (0, 4, 9, 15))

    q, lo, hi = state[:, RIGHT, None], lo[:, None], hi[:, None]
    clipped = np.abs(np.clip(q + z["delta"], lo, hi) - np.clip(q, lo, hi) - z["delta"]) > 1e-6  # network sees less than the shift
    line("state not clipped", np.where(clipped[..., None], np.nan, g))
    print("state clipped, % of pairs per joint:", np.round(100 * clipped.mean((0, 2)), 1), "all:", round(100 * clipped.mean(), 1))

    sent = state[:, None, None, None, RIGHT] + np.einsum("s,jk->jsk", z["delta"], np.eye(7))[:, :, None]
    answer = base[:, None, None][..., RIGHT] + shift - sent  # relative, as the network gave it
    full = own((answer < rel_lo + 1e-5) | (answer > rel_hi - 1e-5))
    print("answer at its limit, % of pairs, steps 1 5 10:", [f"{100 * full[..., r].mean():.1f}" for r in ROWS])

    for r in ROWS:
        m = np.median(gain[:, :, :, r], axis=(0, 2))
        order = np.argsort(-np.abs(m - np.diag(np.diag(m))), axis=None)[:3]
        print(f"largest off-diagonal, step {r}:", ", ".join(f"RJ{j // 7 + 1} to RJ{j % 7 + 1} {m.flat[j]:+.2f}" for j in order))
    for r in (*ROWS, 15):
        want = z["recorded"][demo][:, r, RIGHT]
        print(f"demo frames, mean |error| to the recorded action, step {r}: model {np.abs(base[demo][:, r, RIGHT] - want).mean():.4f},"
              f" holding the current state {np.abs(state[demo][:, RIGHT] - want).mean():.4f} rad")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
    else:
        measure()
        report()
