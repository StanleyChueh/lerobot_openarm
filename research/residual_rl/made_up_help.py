"""What does the real trainer make of a person's help? The robot's 20 recorded runs, with help added by hand. No robot.

    made_up_help.py carry place|picture|late SEED [VARIANT [RUNS]]  how much of it is given in runs the correction never saw? About 1 min
    made_up_help.py growth none|sided SEED                     three rounds: does the correction grow by itself? About 2 min

Uses outputs/residual/battery: the warm-up and the cached demonstrations and runs. 2 GB of GPU memory.

CARRY. In every run the hand needs up to 5 mm of correction. The person helps from the first moment it is over 2.5 mm, for 45 ticks, and
the run ends there: it is right now. What the need follows:
  place    once within 2 cm of where the demonstrations end, the hand is sideways of that place
  picture  a number that is in the pictures (a random direction in the first 8 of the 64), 5 mm to one side or the other
  late     the same, but only from the middle of the run on (added later: the picture runs end so early that a round has few samples)
Trained on RUNS (10) of the 20 runs, one round; measured on the others: the share of the needed correction that is given in the 45 ticks in which the
person would have helped, and its size before that where less than 1 mm is needed. VARIANT changes how the help is copied: plain;
noiseA: noise of A spreads on the pictures and joints; noplan / halfplan: GR00T's plan is hidden always / every second time; or a + b.
(A first version, in which the need went on after the help and nobody helped there, was stopped after two of its runs.)
RULE for changing the trainer, written before the first run, seeds 0 and 1: the variant with the largest average share is taken if it
beats plain by at least 10 points and its size where nothing is needed is at most 0.3 mm above plain's, and then holds on new seeds.
RESULT (2026-12-24), share given in new runs, picture 0, picture 1, place 0, place 1:
  plain           19  30  44  56 %   average 37     (on the runs it learned from: 29  36  89  89 %)
  noise0.5        21  33  64  61 %           45
  noplan           7  14  30  16 %           17
  noise0.5+noplan  9  16  42  22 %           22
  noise1+halfplan 19  30  78  61 %           47     9.75 points above plain: the rule asks for 10, so nothing was changed
The picture runs end early and hold only about 270 samples in all, the place runs 1,300 to 1,600: with that little, even the runs it
learned from get only a third.

MORE RUNS, plain, seeds 0 to 3, average share given in new runs (in the runs it learned from):
             5 runs      10 runs     15 runs
  place    32 % (74)   49 % (90)   56 % (93)    3 to 5, 6 or 7, 10 or 11 of them needed help
  picture   6 % (13)   20 % (32)   31 % (48)    all needed help, but few samples: 140, 270, 400
  late                 10 % (92)                all needed help, 1,250 to 1,320 samples: it learns the runs by heart
SECOND LOOK at copying. RULE, written before its first run: late and place, seeds 0 to 3, 10 runs. The variant with the largest average
share is taken if it beats plain by at least 10 points on average, is not more than 5 points below it in either kind and at most 0.3 mm
larger where nothing is needed, and then holds on new seeds. RESULT, late / place: plain 10 / 49, noise0.5 14 / 61 (8 points better on
average, 0.32 mm larger in late), the picture numbers in their own size 8 / 50, only the first 16 of them 7 / 49, own size with noise
10 / 61. Rule not met, nothing was changed. (The two kinds of picture numbers needed a warm-up of their own; that code was not kept.)
THE BRAKE, with a person who reacts 1 s late: also leave out the 2 s before the help (2211.08416 gives them the weight zero). RULE, written
before its first run, for place and "seen" (the pictures say which way, the hands' places when), seeds 0 to 3, 10 runs: 10 points better
on average. RESULT, INCONCLUSIVE: place 12 and 12 %, seen -1 and -1 %. Only 2 to 4 of the 10 runs got any help before they ended, some of
it for 2 rows or where nothing was needed any more. Nothing was changed. (That code was not kept.)
So all the numbers above are a best case: their person reacts at once. With the late one, plain gives 0, 10, 23, 15 % in place instead of
44, 56, 60, 37 %, though not a fair comparison, because there was so much less help to learn from.

GROWTH. none: nobody helps, labels at random; sided: the person steps in once per run and brings the hand 3 mm to the side that the
hand's place asks for. RESULT: none 0.5 to 0.7 mm per chunk in the trained runs, 0.3 mm in runs never trained on (1.8 mm before the brake
was put in the paper's units); sided 2.9 of 3 mm in the trained runs, -0.4 to +0.6 mm in runs never trained on.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from lerobot_robot_openarm_umeow import residual as r
from lerobot_robot_openarm_umeow import residual_train as t

WHAT, KIND, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3])
VARIANT, TRAINED = sys.argv[4] if len(sys.argv) > 4 else "plain", int(sys.argv[5]) if len(sys.argv) > 5 else 10
DIR = Path(__file__).parents[2] / "outputs/residual/battery"
DEMO = DIR / "cache/ethanCSL--openarm_insertbattery_lerobot_real_v02.npz"
RUNS = DIR / "cache/ethanCSL--eval_openarm_battery_insertion_real_async_rtc_groot_v02.npz"
HELP = 45  # ticks

rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
actor, _ = t.new_actor(DEMO)
actor.cuda()
learner = t.Learner(actor, len(actor.x_mean))
learner.load_state_dict(torch.load(DIR / "learner.pt", map_location="cuda", weights_only=True))
demos = t.Replay(t.load_episodes(DEMO, actor), learner.s.gamma)
c = dict(np.load(RUNS))
episodes = rng.permutation(np.unique(c["episode"])).tolist()
told, _, reach = r.geometry(torch.as_tensor(c["state"]), torch.as_tensor(c["sent"]))
place, reach = told[:, :3].numpy(), reach.numpy()
rows = c["frame"][:, None] + r.DELAY + np.arange(r.H)
keep = np.ones(len(place), bool)
labels = {e: {"success": True, "held": []} for e in episodes}


def help_from(e, start, move):
    """The person drives from this tick on: GR00T's plan plus `move` (m, per cached frame, along the left hand's axes)."""
    k = np.flatnonzero(c["episode"] == e)
    labels[e]["held"] = [[start, start + HELP]]
    new = c["base"][k].copy()
    new[:, :, r.RIGHT] += np.einsum("nij,nj->ni", reach[k], np.concatenate([move[k], 0 * move[k]], 1))[:, None]
    held = (rows[k] >= start) & (rows[k] <= start + HELP)
    c["actions"][k] = np.where(held[..., None], new, c["actions"][k])


def load(which):
    k = np.isin(c["episode"], which) & keep
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "runs.npz"
        np.savez(path, **{n: v[k] if len(v) == len(k) and n != "task" else v for n, v in c.items() if np.ndim(v)},
                 **{n: v for n, v in c.items() if not np.ndim(v)})
        return t.load_episodes(path, actor, {e: labels[e] for e in which})


def moves(loaded):
    """(cached frames, rows, 6): what the correction answers."""
    with torch.no_grad():
        return torch.cat([actor.moves(*(torch.as_tensor(e[n], dtype=torch.float32, device="cuda") for n in ("x", "state", "base"))).cpu()
                          for e in loaded])


def carry():
    if KIND == "place":
        g = np.load(DEMO)
        last = np.r_[np.flatnonzero(np.diff(g["episode"])), len(g["episode"]) - 1]
        ends, before = (r.hands(torch.as_tensor(g["state"][k]))[0].numpy() for k in (last, np.maximum(last - 15, 0)))
        goal = np.median(ends, 0)
        way = np.median(before, 0) - goal  # the hand still has to travel along the approach: only sideways counts
        way /= np.linalg.norm(way)
        need = goal - place
        need = (need - (need @ way)[:, None] * way) * ((place - goal) @ way < 0.02)[:, None]
    else:
        seen = (torch.as_tensor(c["view"]).float().cuda() - actor.view_mean) @ actor.view_basis / actor.x_std[:r.VIEW]
        seen = seen.cpu().numpy()[:, :8]
        clue = (seen / seen.std(0)) @ np.random.default_rng(100 + SEED).standard_normal(8)
        clue /= np.linalg.norm(np.random.default_rng(100 + SEED).standard_normal(8))
        need = np.tanh(1.5 * (clue - np.median(clue)))[:, None] * np.array([0, 0.005, 0])
        if KIND == "late":
            first = np.array([c["frame"][c["episode"] == e][0] for e in c["episode"]])
            need = need * (c["frame"] > (first + c["end"]) / 2)[:, None]
    size = np.linalg.norm(need, axis=1)
    need = need * np.minimum(1, 0.005 / np.maximum(size, 1e-9))[:, None]
    size, window = np.linalg.norm(need, axis=1), np.zeros(len(place), bool)
    for e in episodes:
        k = np.flatnonzero(c["episode"] == e)
        if not (size[k] > 0.0025).any():
            continue
        start = int(c["frame"][k][size[k] > 0.0025][0]) + r.DELAY
        help_from(e, start, need)
        stop = min(start + HELP, int(c["end"][k][0]))
        keep[k], c["end"][k] = c["frame"][k] <= stop, stop
        window[k] = (c["frame"][k] >= start - r.DELAY) & (c["frame"][k] <= stop - r.DELAY)
    noise = float(VARIANT.split("noise")[1].split("+")[0]) if "noise" in VARIANT else 0.0
    shown = 0.0 if "noplan" in VARIANT else 0.5 if "halfplan" in VARIANT else 1.0
    plain = t.miss

    def copying(actor, b, given=None):
        if given is None:
            plan = actor.encode_actions(b["base"], b["state"]) * (torch.rand(len(b["x"]), 1, device=b["x"].device) < shown)
            raw = actor.net(torch.cat([b["x"] + noise * torch.randn_like(b["x"]), plan], 1)).view(-1, *actor.shape)
            given = actor.ramp * r.ball(raw, actor.limit, soft=True)
        return plain(actor, b, given)

    t.miss = plain if VARIANT == "plain" else copying
    trained, new = load(episodes[:TRAINED]), load(episodes[TRAINED:])
    samples = sum(len(e["x"]) for e in trained)
    t.learn(learner, demos, t.Replay(trained, learner.s.gamma), round(t.ITERATIONS_PER_SAMPLE * samples), True, log=lambda *_: None)

    def share(loaded):
        k = np.concatenate([np.flatnonzero((c["episode"] == e["episode"]) & keep) for e in loaded])
        given = moves(loaded)[:, 2:5, :3].mean(1).numpy()  # the rows that are executed in any case
        wanted, idle = window[k] & (size[k] > 0.0025), (size[k] < 0.001) & ~window[k]
        return (f"{((given * need[k]).sum(1) / np.maximum(size[k], 1e-9) ** 2)[wanted].mean():.0%} of the needed correction,"
                f" {1e3 * np.linalg.norm(given[idle], axis=1).mean():.2f} mm where none is needed")

    print(f"{KIND} {SEED} {VARIANT} {TRAINED} runs, {samples} samples | runs it learned from: {share(trained)} | NEW runs: {share(new)}")


def growth():
    middle = np.median(place[:, 1])
    side = np.where(place[:, 1] > middle, 1, -1)[:, None] * np.array([0, 0.003, 0])
    for n, e in enumerate(episodes):
        labels[e]["success"] = n % 3 == 0
        if KIND == "sided":
            f = c["frame"][c["episode"] == e]
            start = int(f[0] + (f[-1] - f[0]) * rng.uniform(0.3, 0.7))
            labels[e]["success"] = bool(rng.random() < 0.7)
            help_from(e, start, side)
    new, robot = load(episodes[18:]), []

    def sizes(loaded):
        given = moves(loaded)[:, 2:, :3] * 1e3
        held, teach, target = (torch.cat([torch.as_tensor(e[n])[:, 2:] for e in loaded]) for n in ("held", "teach", "target"))
        free = given[~held]
        text = f"{free.norm(dim=-1).mean():.2f} mm where nobody helped (steady part {free.mean(0).norm():.2f})"
        if teach.any():
            way = target[..., :3][teach]
            text += f", {(given[teach] * way / way.norm(dim=-1, keepdim=True)).sum(-1).mean():+.2f} of 3 mm the person's way where helped"
        return text

    for n in range(3):
        this = load(episodes[6 * n:6 * n + 6])
        robot += this
        samples = sum(len(e["x"]) for e in this) * 10 / 6  # as many iterations as after a round of 10 runs
        t.learn(learner, demos, t.Replay(robot, learner.s.gamma), round(t.ITERATIONS_PER_SAMPLE * samples), True, log=lambda *_: None)
        print(f"{KIND} {SEED} round {n + 1} | runs it learned from: {sizes(this)} | runs never trained on: {sizes(new)}", flush=True)


{"carry": carry, "growth": growth}[WHAT]()
