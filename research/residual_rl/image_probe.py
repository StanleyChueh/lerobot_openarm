"""Do the wrist cameras show how far the right hand still is from its release place, better than the joints alone?

55 human battery-insertion demos, without 22 and 23. Target: right hand in the left-hand frame at release minus now, mm.
One ridge model per time before release, 10-fold cross-validation by episode, all choices made inside the training folds.

    image_probe.py               features (cached in CACHE), all numbers of IMAGE_PROBE.md, image_probe.png
    image_probe.py --self-check  the same models on made-up data with a known answer

Fixed before the first run: release = last tick before the right gripper command starts to open; crop centres; k, lambda and
weight grids; fold seed 0; the rule. Added after it, as context: "known position",
the controls at 1.5 s, "all joints" (k cuts only the images) and one model for all times.
"Horizontal" = left-hand x (along the battery) and y (across the slots), z = pressing direction.
"""
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the runs are parallel, and the matrices are small
import numpy as np

HERE = Path(__file__).parent
CACHE = Path("/tmp/claude-1000/s/445710211747/scratchpad/probe/features.npz")
TIMES = (2.0, 1.5, 1.0, 0.7, 0.5, 0.3)
CROP = {"right_wrist_cam": (320, 200), "wrist_cam": (290, 220)}  # centre (x, y) of the 384x384 crop, at the fingertips
KEEP, LAMBDA, WEIGHT = (5, 15, 60, 400), np.logspace(-4, 2, 13), (0, 0.3, 1, 3)  # 60 is already all of it for one time
NAMES = {"mean": "training mean", "joints": "joints only", "images": "images only", "both": "joints + images"}


def extract():
    """One row per episode and time: episode, time, target, joints, images. Also the hand motion after release."""
    import cv2
    import torch
    from state_gain import DEFAULT_URDF, DEMO, RIGHT, SKIP, dataset, pin, table
    from torchvision.models import resnet18

    model = pin.buildModelFromUrdf(DEFAULT_URDF)
    data, q = model.createData(), np.zeros(model.nq)
    tcp = [model.getFrameId(f"openarm_{side}_hand_tcp") for side in ("left", "right")]

    def right_in_left(states):
        for s in states:
            q[0:7], q[9:16] = s[1:14:2], s[0:14:2]
            pin.framesForwardKinematics(model, data, q)
            pose = data.oMf[tcp[0]].actInv(data.oMf[tcp[1]])
            yield np.r_[pose.translation * 1000, pose.rotation[:, :2].ravel()]

    rows, crops, after = [], [], []
    for ep, x in table(DEMO).groupby("episode_index"):
        if ep in SKIP[DEMO]:
            continue
        state, action = np.stack(x["observation.state"]), np.stack(x["action"])
        pose, grip, tick = np.array(list(right_in_left(state))), action[:, 14], np.arange(len(x))
        near = np.linalg.norm(pose[:, :3], axis=1) < 100
        closed = np.flatnonzero(grip > -0.2)[0]
        half_open = np.flatnonzero((grip < -0.65) & near & (tick > closed))[0]
        release = np.flatnonzero((grip > -0.02) & (tick < half_open))[-1]  # some demos open slowly, over up to 11 ticks
        again = np.flatnonzero((grip > -0.65) & (tick > release + 15))[0]  # closed again, to push
        after.append((pose[release + 12, :3] - pose[release, :3], pose[again + 45, :3] - pose[again, :3]))
        for before in TIMES:
            t = release - round(before * 30)
            if not near[t]:
                continue
            last = slice(t - 2, t + 1)
            speed = (state[t, RIGHT] - state[t - 2, RIGHT]) * 15
            gap = (action[last] - state[last])[:, RIGHT].mean(0)
            item = dataset(DEMO)[int(x["index"].iloc[t])]
            assert (item["episode_index"], item["frame_index"]) == (ep, t)
            rows.append((ep, before, pose[release, :3] - pose[t, :3], np.r_[pose[t], speed, gap]))
            for cam, (cx, cy) in CROP.items():
                image = item[f"observation.images.{cam}"].permute(1, 2, 0).numpy()[cy - 192:cy + 192, cx - 192:cx + 192]
                crops.append(cv2.resize(image, (192, 192), interpolation=cv2.INTER_AREA))
    net = resnet18()
    net.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth", weights_only=True))
    net = torch.nn.Sequential(*list(net.children())[:7], torch.nn.AdaptiveAvgPool2d(6)).eval().cuda()  # up to layer3
    mean, std = torch.tensor([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]).cuda()
    with torch.inference_mode():
        image = [net((((b.cuda() / 255) - mean) / std).permute(0, 3, 1, 2)).cpu() for b in torch.tensor(np.array(crops)).split(64)]
    ep, before, target, joints = map(np.array, zip(*rows))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, ep=ep, before=before, target=target, joints=joints, images=torch.cat(image).reshape(len(ep), -1), after=after)


def fit(blocks, y, train, test):
    """Predictions [setting, test row, 3] for every k, weight of the second block and lambda. Fitted on `train` only."""
    reduced = []
    for x, standardise, _ in blocks:
        a = x[train] - x[train].mean(0)
        b = x[test] - x[train].mean(0)
        if standardise:
            a, b = a / (x[train].std(0) + 1e-9), b / (x[train].std(0) + 1e-9)
        size = np.sqrt((a ** 2).sum() / len(a)) + 1e-9  # equal total variance, or 18432 image numbers would drown 23 joint ones
        directions = np.linalg.svd(a, full_matrices=False)[2].T
        reduced.append((a @ directions / size, b @ directions / size))
    out, middle = [], y[train].mean(0)
    for k in KEEP:
        for w in WEIGHT if len(blocks) > 1 else (1,):
            a, b = (np.hstack([part[side][:, :k if cut else None] * f for part, f, (*_, cut) in zip(reduced, (1, w), blocks)]) for side in (0, 1))
            u, s, vt = np.linalg.svd(a, full_matrices=False)
            shrink = s / (s ** 2 + len(a) * LAMBDA[:, None])
            out.append(np.einsum("tk,lk,kd->ltd", b @ vt.T, shrink, u.T @ (y[train] - middle)) + middle)
    return np.concatenate(out)


def miss(prediction, y):
    return np.linalg.norm((prediction - y)[..., :2], axis=-1)


def out_of_fold(blocks, y, fold, ep, size=None, seed=0):
    """Signed errors [row, 3] of models that never saw the row's episode, and the chosen weights of the second block.
    size: number of training demos."""
    rng, error, weights = np.random.default_rng(seed), np.empty_like(y), []
    for f in np.unique(fold):
        train, test = rng.permutation(np.flatnonzero(fold != f))[:size], np.flatnonzero(fold == f)
        if not blocks:
            error[test] = y[train].mean(0) - y[test]
            continue
        _, first, episode = np.unique(ep[train], return_index=True, return_inverse=True)
        inner = first.argsort().argsort()[episode] % 5  # by episode, in the random order of `train`
        score = np.concatenate([miss(fit(blocks, y, train[inner != i], train[inner == i]), y[train[inner == i]]) for i in range(5)], axis=1)
        best = score.mean(1).argmin()
        error[test] = fit(blocks, y, train, test)[best] - y[test]
        weights.append(WEIGHT[best // len(LAMBDA) % len(WEIGHT)])
    return error, weights


def other_episode(group, seed):
    """For every row a different row of the same group, each used once."""
    rng, partner = np.random.default_rng(seed), np.empty(len(group), int)
    for g in np.unique(group):
        order = rng.permutation(np.flatnonzero(group == g))
        partner[order] = np.roll(order, 1)
    return partner


def job(data, before, kind, split=0, size=None, seed=0, drop=(), cut_joints=True):
    """before=None: one model for all times, which is told the time."""
    keep = ((data["before"] == before) | (before is None)) & ~np.isin(data["ep"], drop)
    ep, y, x, image = (data[k][keep] for k in ("ep", "target", "joints", "images"))
    time = np.unique(data["before"][keep], return_inverse=True)[1]
    if before is None:
        x = np.c_[x, np.eye(len(TIMES))[time]]
    slot = np.digitize(ep, (20, 40))  # read off the left wrist camera: slot 1 in demos 0-19, 2 in 20-39, 3 in 40-54
    if kind in ("shuffled", "shuffled in slot"):
        image = image[other_episode(10 * time + slot * ("slot" in kind), seed)]
    if "known position" in kind:  # yardstick: how well do the images show a hand position that the joints give exactly?
        y = x[:, :3]
    # rotating the rows into their own span changes no distance, so ridge and PCA give the same answer, only faster
    u, s, _ = np.linalg.svd(image, full_matrices=False)
    joints, images, slots = (x, True, cut_joints), (u * s, False, True), (np.eye(3)[slot], False, True)
    blocks = {"mean": [], "joints": [joints], "images": [images], "joints + slot": [joints, slots],
              "known position": [images], "known position, mean": []}.get(kind, [joints, images])
    everyone = np.unique(data["ep"])
    fold = np.arange(len(everyone)) * 10 // len(everyone) if split == "in order" else np.random.default_rng(split).permutation(len(everyone)) % 10
    return out_of_fold(blocks, y, fold[np.searchsorted(everyone, ep)], ep, size, seed)


def interval(difference):
    pick = np.random.default_rng(0).integers(len(difference), size=(10000, len(difference)))
    return np.percentile(difference[pick].mean(1), (2.5, 97.5))


def self_check():
    rng = np.random.default_rng(0)
    y, x, noise = rng.normal(0, 5, (53, 3)), rng.normal(size=(53, 23)), rng.normal(size=(53, 500))
    fold, seen = rng.permutation(53) % 10, y @ rng.normal(size=(3, 500)) + noise
    error = {name: np.linalg.norm(out_of_fold(blocks, y, fold, np.arange(53))[0][:, :2], axis=1).mean() for name, blocks in {
        "mean": [], "noise": [(noise, False, True)], "joints": [(x, True, True)], "both": [(x, True, True), (seen, False, True)],
        "shuffled": [(x, True, True), (seen[other_episode(0 * fold, 0)], False, True)]}.items()}
    print(error)
    assert error["both"] < 0.2 * error["joints"] and min(error["noise"], error["shuffled"]) > 0.9 * error["mean"]
    print("self-check passed: finds what the images show, finds nothing in noise or in swapped images")


def draw(table, demos, decide):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    for t in decide:
        ax.axvline(t, color="#cfcfcf", lw=1, ls="--")
        ax.text(t, 24, "pass rule", ha="center", va="bottom", color="#666666", fontsize=9, bbox=dict(fc="white", ec="none"))
    for (kind, name), color, up in zip(NAMES.items(), ("#8a8a8a", "#f47230", "#00b894", "#257de0"), (0, -1.3, 0.3, 0.1)):
        ax.plot(TIMES, table[kind], "-o", color=color, lw=2, ms=6)
        ax.annotate(name, (TIMES[0], table[kind][0]), (2.09, table[kind][0] + up), ha="right", va="center", color="#191919",
                    arrowprops=dict(arrowstyle="-", color=color, lw=1.5, shrinkA=1, shrinkB=4))
    ax.set(xlim=(2.5, 0.2), ylim=(0, 25.5), xlabel="time before release (s)", ylabel="mean horizontal error (mm)",
           title="In the last second, this probe gets nothing from the images that the joints do not give")
    ax.set_xticks(TIMES, [f"{t}\n{n} demos" if t >= 1 else f"{t}\n{n}" for t, n in zip(TIMES, demos)])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(HERE / "image_probe.png")


def main():
    if not CACHE.exists():
        extract()
    data = dict(np.load(CACHE))
    back, push = data["after"].mean(0)
    print("hand motion x y z, mm: 0.4 s after release", back.round(1), "| first 1.5 s of the push", push.round(1),
          "| z is the largest in", (np.abs(data["after"]).argmax(2) == 2).sum(0), "of", len(data["after"]))
    decide, context = (1.0, 0.5), (1.5, 1.0, 0.5)
    todo = {(t, k): dict(before=t, kind=k) for t in TIMES for k in NAMES}
    for t in context:
        todo |= {(t, k): dict(before=t, kind=k) for k in ("joints + slot", "known position", "known position, mean")}
        todo |= {(t, kind, i): dict(before=t, kind=kind, seed=i) for kind in ("shuffled", "shuffled in slot") for i in range(20)}
        todo |= {(t, k, "split", i): dict(before=t, kind=k, split=i) for k in ("joints", "both") for i in range(1, 21)}
        todo |= {(t, k, "in order"): dict(before=t, kind=k, split="in order") for k in ("joints", "both")}
        todo |= {(t, k, "no 36"): dict(before=t, kind=k, drop=(36,)) for k in ("joints", "both")}
        todo |= {(t, k, "size", n, i): dict(before=t, kind=k, size=n, seed=i) for k in NAMES for n in (10, 20, 30, 47) for i in range(5)}
        todo |= {(t, k, "all joints"): dict(before=t, kind=k, cut_joints=False) for k in ("joints", "both")}
    todo |= {(None, k): dict(before=None, kind=k) for k in ("joints", "both")}
    todo |= {(None, kind, i): dict(before=None, kind=kind, seed=i) for kind in ("shuffled", "shuffled in slot") for i in range(5)}
    with Pool(12) as pool:
        waiting = {k: pool.apply_async(partial(job, data), kwds=v) for k, v in todo.items()}
        done = {k: v.get() for k, v in waiting.items()}
    error = {k: e for k, (e, _) in done.items()}
    flat = {k: np.linalg.norm(e[:, :2], axis=1) for k, e in error.items()}

    print("\n| s before release | demos | target sd x, y, z | " + " | ".join(NAMES.values()) + " |\n" + "|---" * 7 + "|")
    for t in TIMES:
        y = data["target"][data["before"] == t]
        cells = [f"{e.mean():.2f} ({np.median(e):.1f}, {np.percentile(e, 95):.1f}); {np.linalg.norm(error[t, k], axis=1).mean():.2f}"
                 for k, e in ((k, flat[t, k]) for k in NAMES)]
        print(f"| {t} | {len(y)} | {', '.join(f'{v:.1f}' for v in y.std(0))} | " + " | ".join(cells) + " |")
    print("horizontal mean (median, 95 %); 3-D mean, all mm\n")

    passed = []
    for t in TIMES:
        b, d = flat[t, "joints"], flat[t, "both"]
        low, high = interval(d - b)
        ok = d.mean() <= 0.8 * b.mean() and high < 0
        passed += [ok] if t in decide else []
        print(f"{t} s: joints {b.mean():.2f}, joints + images {d.mean():.2f}, change {100 * (d.mean() / b.mean() - 1):+.0f} %, "
              f"paired difference {(d - b).mean():+.2f} mm, 95 % {low:+.2f} to {high:+.2f}" + (f"  rule met: {ok}" if t in decide else ""))
    print("RULE:", "PASS" if all(passed) else "FAIL")

    for t in context:
        b, d = flat[t, "joints"].mean(), flat[t, "both"].mean()
        print(f"\n{t} s, mean horizontal error, mm. joints {b:.2f}, joints + images {d:.2f}, joints + slot number {flat[t, 'joints + slot'].mean():.2f}")
        for kind in ("shuffled", "shuffled in slot"):
            v = [flat[t, kind, i].mean() for i in range(20)]
            print(f"  joints + images of another demo{' with the same slot' * ('slot' in kind)}: {np.mean(v):.2f} ({min(v):.2f} to {max(v):.2f}, 20 swaps)")
        print(f"  known hand position from images only: {flat[t, 'known position'].mean():.2f}, from the training mean {flat[t, 'known position, mean'].mean():.2f}")
        ratio = [flat[t, "both", "split", i].mean() / flat[t, "joints", "split", i].mean() - 1 for i in range(1, 21)]
        print(f"  20 other fold splits, change by images: {100 * np.mean(ratio):+.0f} % ({100 * min(ratio):+.0f} to {100 * max(ratio):+.0f})")
        print("  folds that gave the images weight 0:", done[t, "both"][1].count(0), "of 10")
        for name in ("in order", "no 36", "all joints"):
            b, d = flat[t, "joints", name], flat[t, "both", name]
            print(f"  {name}: joints {b.mean():.2f}, joints + images {d.mean():.2f}, difference {(d - b).mean():+.2f}, 95 % {interval(d - b).round(2)}")
        print("  axis x, y, z mean |error|: joints", np.abs(error[t, "joints"]).mean(0).round(2), "joints + images", np.abs(error[t, "both"]).mean(0).round(2))
        for k in NAMES:
            print(f"  training demos 10, 20, 30, 47: {NAMES[k]}", [round(float(np.mean([flat[t, k, 'size', n, i].mean() for i in range(5)])), 2) for n in (10, 20, 30, 47)])
    print("\none model for all times, mean horizontal error, mm")
    for t in TIMES:
        at = data["before"] == t
        b, d = flat[None, "joints"][at], flat[None, "both"][at]
        swap = [np.mean([flat[None, kind, i][at].mean() for i in range(5)]).round(2) for kind in ("shuffled", "shuffled in slot")]
        print(f"  {t} s: joints {b.mean():.2f}, joints + images {d.mean():.2f}, change {100 * (d.mean() / b.mean() - 1):+.0f} %, "
              f"difference {(d - b).mean():+.2f}, 95 % {interval(d - b).round(2)}; images of another demo {swap[0]}, with the same slot {swap[1]}")
    draw({k: [flat[t, k].mean() for t in TIMES] for k in NAMES}, [len(flat[t, "mean"]) for t in TIMES], decide)


if __name__ == "__main__":
    self_check() if "--self-check" in sys.argv else main()
