"""Does our rebuild of RRL-AC learn at all? A made-up one-axis insertion, the real learner code.

    toy_rrlac.py SEED [--shuffle | --coin | --random] [--offset] [--hard [--help | --takeover [--needed] [--copying=W]]]
                      [--episodes=N] [--ratio=R] [--budget=B]
                                                                     4 to 10 min on the GPU, four at once
        --shuffle  random success labels for the robot episodes (must NOT improve)
        --coin     coin flips (40 % success) as labels for the robot episodes
        --random   random labels for the demonstrations too (must NOT improve), 60 episodes
        --hard     the frozen policy is right about 5 % of the time: it aims 8 +- 3 mrad beside the slot, on a random side,
                   and robot episodes look different from demonstrations; 60 episodes
        --help     in half of the training episodes a person corrects, within the residual's own limits
        --takeover in every training episode a person drives the hand for a while (see the end); W: weight of copying them
        --needed   the person steps in only where the hand is more than 5 mrad beside where the person sees the slot
        --offset   in robot episodes the features show the slot 5 mrad beside where it is: being like the demonstrations misses

A frozen "VLA" pushes a battery forward for 120 ticks and steers it sideways to where it believes the slot is, which is
wrong by a random amount (sd 6 mrad) in every episode. It plans from the measured joint and takes back only about 17 % of
a sideways error per chunk, so a steady correction adds up to 6 times its size, as with GR00T. The features show the true
error. Success = within 3 mrad at the end. Timing, limits, noise, replay and settings are the robot's (residual.py,
residual_train.py): chunks replanned every 6 ticks, rows 3 on executed, actions relative to the measured joint, rounds of 10
episodes, 1.16 iterations per sample. 50 perfect demonstrations. What it cannot show: whether GR00T's features show the
error on the real robot.

Rule, fixed before the first run: after 120 episodes, success on 2,000 fresh episodes is at least 20 points above the
frozen policy's in each of 3 seeds, and less than 10 points above it with shuffled labels.
Changed before any learning: slots +-10 instead of +-20 mrad and steering 0.97 instead of 0.98 per row, because the
perfect demonstrations did not all arrive in time.

--hard was added on 2026-12-24, before its first run: the battery policy seats about 1 of 20, and the paper never started
below 21 %. GR00T's image features tell the battery demonstrations from the robot runs in 100 % of held-out episodes, shifted
by about 0.4 of their spread, so the toy's do too. Same bar after 60 episodes, 20 points above the frozen policy in each of
3 seeds. Reading fixed in advance: if --hard misses the bar and --hard --help reaches it, corrections by a person come before
robot rounds with labels only.
--random was added after --shuffle had improved at its first checkpoint: the demonstrations' labels stay right there, and
"be like the demonstrations" is enough to improve. Rule: less than 10 points above the frozen policy.

FIRST VERSION, 770 iterations per episode as in the paper, seeds 0 to 2: FAILED. 70 to 87 % after 10 episodes, then down to
0, 5 and 0 % after 120 (frozen 38 to 40 %). An episode has 60 samples here and 668 in the paper, so that was 12.8 iterations
per sample instead of 1.16. The critics fitted their own episodes exactly and then disagreed more and more about the actor's
actions (from 1 to 60 times as much as about the recorded ones), and the actor followed the disagreement. Seeds 1 and 2 again
with only this number changed: 100 % from 90 episodes on, and 1.2 to 2.4 times.
SECOND VERSION, 1.16 per sample, written before its test: the same rules on new seeds, 3 to 5 (--shuffle and --random: 3).
--hard and --hard --help had not run before: seeds 0 to 2.
RESULTS: toy_results/ (success after 0, 10, 20 .. episodes), summary: README.md, chart: toy_chart.py.
Passed: seeds 3 to 5, --hard, --hard --help, --random (at its end; up to 23 points above in between). FAILED: --shuffle, so the
passes do not show that the learner uses the robot's own labels: here the demonstrations alone are enough.

--offset, written before its first run, asks exactly that. Robot episodes also look different from demonstrations, as in --hard.
Rule: the same bar after 120 episodes, seeds 8 to 10, and with --shuffle (seed 8) less than 10 points above the frozen policy.
Both hold: it learns from the robot's labels. The bar is missed: expect no more on the robot than the demonstrations can teach.
RESULT: the bar passed (100 % for all three, steady), the control FAILED (69 % at the end, 31 points above, after swinging between
5 and 70 %). Shuffling inside each round of 10 keeps how many succeeded, so rounds that went well still got mostly good labels.
--coin, written before its first run, removes that: --offset --coin, seeds 8 to 10, less than 10 points above the frozen policy
after 120 episodes in each.
RESULT: passed, 8, 9 and 3 % at the end, below the frozen policy's 38 to 40 %. So the learner does use the robot's labels, and wrong
labels make it worse than no training.

--hard --offset, without and with --help, seeds 11 to 13, written before the first run: a 5 % start and demonstrations that mislead,
the bad case for the battery. Same bar after 60 episodes. Only --help reaches it: corrections by a person first, now also because of
the simulation. Both reach it: that advice rests only on the paper's higher starting points and on what GR00T's features show.
RESULT: both reach it. Labels only 100, 100, 95 %, with help 98, 100, 70 % after 60 episodes; after 20: 61, 47, 96 % and 100, 98,
80 %. Help is faster here, not necessary.

THIRD VERSION, written before its first run (2026-12-24, evening): the trainer as built for the robot. The person now TAKES OVER,
as with the Quest: at a random tick between 30 and 60 the command stops following the policy and moves to where the person sees the
slot (to about 2 mrad), at most 3 mrad per tick, for 30 ticks, then the policy drives again. The learner copies those rows
(weight 1), gives the stretch before no credit, and leaves them out of its brake. Success is always measured without help.
Rule for --hard --offset --takeover, seeds 14 to 16, 5 % start and demonstrations that mislead: after 60 episodes at least 20 points
above the frozen policy in each seed, AND after 20 episodes on average at least as good as the old help (93 %).
Beside it, without a pass mark: the same with --copying=0, to see what the copying is worth.
RESULT: FAILED. After 60 episodes 93, 88, 100 % (that half passed), after 20 episodes 64, 100, 100 %, on average 88 instead of 93 %.
Without copying 99, 100, 99 % after 20 and 97, 100, 57 % after 60: the copying shows no clear advantage here.
FOURTH VERSION, written before its first run: half the exploration noise (0.05 of the limit), because on the robot 0.7 mm per chunk
adds up. The same rule, new seeds 17 to 19. Beside it --copying=0: the copying stays in the trainer unless the average of the
results after 20 and 60 episodes is more than 5 points lower with it.
RESULT: passed. After 20 episodes 98, 100, 100 %, after 60 68, 100, 100 %. But seed 17 fell from 100 % (30 episodes) to 68 %.
FIFTH TEST, written before its first run: is that because the person here steps in during every episode, also where it goes well, and
what came before then counts as failed? --needed, else the same, seeds 23 to 25. The same rule, and no seed may end more than
10 points below its best round.
RESULT of both: --needed passed, 98, 99, 100 % after 20 episodes, 100, 100, 100 % after 60, at the end no seed below its best. So on
the robot: step in only where it goes wrong. Without copying (fourth version's seeds) 100, 16, 88 % after 20 and 81, 89, 89 % after
60, on average 77 against 94 % with it: the copying stays.
SIXTH TEST, written before its first run. The brake measured a correction against the joints' range, where one at its limit is only
0.033 (0.037 on the robot), so the paper's budget of 0.01 allowed a third of the limit on average; in the paper it is 0.01 of 0.3,
3 %. On the robot's own recorded runs that let a round without any help grow a steady 1.8 mm per chunk in one direction. Now a
correction at its limit counts 0.3, as in the paper. --hard --offset --takeover --needed, seeds 26 to 28, the fifth test's rule.
If it fails: --budget=0.03, then 0.09 (about as before), each on three new seeds; the smallest that passes is taken.
Beside it, without a pass mark: --hard --offset, labels only, seeds 26 to 28.
RESULT: 0.01 FAILED: after 20 episodes 65, 69, 90 %, on average 75 instead of 93 %; after 60 92, 92, 94 %. 0.03 passed, seeds 29 to
31: 99, 89, 99 % after 20, 100, 100, 100 % after 60. So 0.03 is in the trainer. On the robot the length of the hand's move counts (here
there is one direction), so 0.03 is 0.7 mm on average. Labels only, no pass mark: with 0.01 91 % after 60 (seed 26); with 0.03 3, 6,
18 % after 20 and 87, 73, 69 % after 60 (seeds 29 to 31, run afterwards), 78 % (seed 27). So here the person's help is what makes it
fast: 96 against 9 % on average after 20 episodes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lerobot_robot_openarm_umeow.residual import DELAY, H, Actor
from lerobot_robot_openarm_umeow.residual_train import (
    ITERATIONS_PER_SAMPLE, STRIDE, Learner, Replay, Settings, learn, predictability)

TICKS, REPLAN, X, LIMIT_RAD = 120, 6, 32, 0.02
SEED = int(sys.argv[1])
SHUFFLE, COIN, RANDOM, HARD, HELP, OFFSET, TAKEOVER, NEEDED = (
    f"--{o}" in sys.argv for o in ("shuffle", "coin", "random", "hard", "help", "offset", "takeover", "needed"))
OPTIONS = dict(a[2:].split("=") for a in sys.argv if "=" in a)
EPISODES = int(OPTIONS.get("episodes", 60 if HARD or RANDOM else 120))
RATIO = float(OPTIONS.get("ratio", ITERATIONS_PER_SAMPLE))  # iterations per new sample
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
view = np.random.default_rng(99).standard_normal((3, X))  # how the scene shows up in the features
another_day = 0.4 * np.random.default_rng(98).standard_normal(X) if HARD or OFFSET else 0


standard = None  # the demonstrations' mean and spread, once they are there


def features(state, slot, demo):
    shown = slot + (0.005 if OFFSET and not demo else 0)
    scene = np.stack([state[:, 0] / 0.2, state[:, 1] / 0.02, (shown - state[:, 1]) / 0.006], 1)
    x = scene @ view + (0 if demo else another_day) + 0.1 * rng.standard_normal((len(state), X))
    return x if standard is None else np.clip((x - standard[0]) / standard[1], -5, 5)


def plan(state, believed):
    """Rows DELAY.. of the frozen policy's chunk: (n, H, 2) absolute targets."""
    j = np.arange(DELAY, DELAY + H) + 1
    forward = state[:, :1] + 0.004 * j
    sideways = state[:, 1:] + (believed - state[:, 1])[:, None] * (1 - 0.97**j)
    return np.stack([forward, sideways], 2) + 0.0005 * rng.standard_normal((len(state), 1, 2))


@torch.no_grad()
def run(n, actor=None, noise=0.0, wrong=0.006, helped=0, takeover=False):
    slot, state = rng.uniform(-0.01, 0.01, n), np.zeros((n, 2))
    miss = wrong * rng.standard_normal(n)
    if HARD and wrong:
        miss = rng.choice([-1, 1], n) * (0.008 + miss / 2)
    believed = slot + miss
    states, commands = np.zeros((TICKS, n, 2)), np.zeros((TICKS + DELAY + H, n, 2))
    xs, bases, held = [], [], np.zeros((TICKS + DELAY + H, n), bool)
    starts = rng.integers(30, 60, n) if takeover else np.full(n, TICKS)
    seen = slot + 0.002 * rng.standard_normal(n)
    for t in range(TICKS):
        states[t] = state
        if t % STRIDE == 0:
            xs.append(features(state, slot, demo=not wrong))
            bases.append(plan(state, believed))
        if t % REPLAN == 0:
            rows = bases[-1]
            if actor is not None:
                cuda = [torch.as_tensor(v, dtype=torch.float32, device="cuda") for v in (xs[-1], state, rows)]
                rows = actor(*cuda, torch.ones(n, 1, 1, device="cuda"), noise * torch.randn(n, 1, 1, device="cuda")).cpu().numpy()
                aim = slot[:helped] + 0.002 * rng.standard_normal(helped)  # a person sees the slot to about 2 mrad
                nudge = np.clip(aim - bases[-1][:helped, -1, 1], -LIMIT_RAD, LIMIT_RAD)[:, None]
                rows[:helped, :, 1] = bases[-1][:helped, :, 1] + nudge * actor.ramp.cpu().numpy()[:, 0]
            commands[t + DELAY:t + DELAY + H] = rows.transpose(1, 0, 2)
        if NEEDED:  # not yet: the person waits for the first tick at which it looks wrong
            starts = np.where((starts == t) & (np.abs(state[:, 1] - seen) < 0.005), t + 1, starts)
        held[t] = (starts <= t) & (t < starts + 30)
        if held[t].any():  # the person moves sideways from the last command; the policy still pushes
            k, before = held[t], commands[t - 1, :, 1]
            commands[t, k, 1] = (before + np.clip(seen - before, -0.003, 0.003))[k]
        state = state + 0.5 * (commands[t] - state)  # the arm follows with a lag
    success = np.abs(state[:, 1] - slot) < 0.003
    if n > 50:  # an evaluation: nothing to learn from
        return success, None
    xs, bases, ticks = np.stack(xs), np.stack(bases), np.arange(0, TICKS, STRIDE)
    out = []
    for e in range(n):
        executed, who = (np.stack([v[i + DELAY:i + DELAY + H, e] for i in ticks]) for v in (commands, held))
        move = torch.ones(len(ticks), 1, 1)
        change = torch.as_tensor(executed - bases[:, e], dtype=torch.float32)
        target = scaled.target(move, change)[0].numpy() if takeover else np.zeros((len(ticks), H, 1))
        out.append({"x": xs[:, e], "state": states[ticks, e], "base": bases[:, e], "actions": executed, "reach": move.numpy(),
                    "held": who, "teach": who, "target": target, "end": TICKS - 1, "success": bool(success[e])})
    return success, out


demos = [e for e in run(50, wrong=0.0)[1] if e["success"]]  # nobody keeps a failed demonstration; 1 in 1000 fails
assert len(demos) >= 48
if RANDOM:
    for e in demos:
        e["success"] = bool(rng.random() < 0.4)
actor = Actor(X, joints=2, corrected=[1], moves=1)
x, state, actions = (torch.as_tensor(np.concatenate([e[k] for e in demos]), dtype=torch.float32)
                     for k in ("x", "state", "actions"))
standard = x.mean(0).numpy(), x.std(0).numpy()
for e in demos:
    e["x"] = np.clip((e["x"] - standard[0]) / standard[1], -5, 5)
actor.middle.fill_(0), actor.scale.copy_((actions - state[:, None]).flatten(0, 1).std(0).clamp_min(0.005))
actor.low.fill_(-9), actor.high.fill_(9), actor.limit.fill_(LIMIT_RAD)
scaled = Actor(X, joints=2, corrected=[1], moves=1)  # its limits, on the CPU
scaled.limit.fill_(LIMIT_RAD)
learner = Learner(actor, X, joints=2, settings=Settings(**{k: float(OPTIONS[k]) for k in ("copying", "budget") if k in OPTIONS}))
demo_replay = Replay(demos, learner.s.gamma)
learn(learner, demo_replay, None, 15000 // 3, train_actor=False, log=lambda *_: None)
curve, robot = [float(run(2000)[0].mean())], []
name = "_".join(["shuffled"] * SHUFFLE + ["coin"] * COIN + ["random"] * RANDOM + ["offset"] * OFFSET + ["hard"] * HARD
                + ["help"] * HELP + ["takeover"] * TAKEOVER + ["needed"] * NEEDED + ["seed", str(SEED)] + [k + v for k, v in OPTIONS.items()])
print(f"{name}: frozen policy {curve[0]:.3f}", flush=True)
for episodes in range(10, EPISODES + 1, 10):
    new = run(10, learner.actor, 0.05, helped=5 * HELP, takeover=TAKEOVER)[1]
    if SHUFFLE or RANDOM:
        for e, label in zip(new, rng.permutation([e["success"] for e in new])):
            e["success"] = bool(label)
    if COIN:
        for e in new:
            e["success"] = bool(rng.random() < 0.4)
    robot += new
    iterations = round(RATIO * sum(len(e["x"]) for e in new))
    info = learn(learner, demo_replay, Replay(robot, learner.s.gamma), iterations, True, log=lambda *_: None)
    curve.append(float(run(2000, learner.actor)[0].mean()))
    print(f"  {episodes} episodes: {curve[-1]:.3f}  ({sum(e['success'] for e in new)} of 10 new ones labelled successful,"
          f" correction {learner.displacement:.4f}, beta {learner.beta:.2f}, critics disagree"
          f" {info['spread_policy'] / info['spread']:.1f} times as much as on the data"
          + (f", helped {sum(e['held'].any() for e in new)}, distance to the person {info.get('copying', 0):.2f}" if TAKEOVER else "")
          + ")", flush=True)
if TAKEOVER:
    print("  the person's corrections in episodes left out: {:.0%} closer than their average ({:.0%} without the features)".format(
        *predictability(robot, learner.actor)), flush=True)
(Path(__file__).parent / "toy_results" / f"{name}.json").write_text(json.dumps(curve) + "\n")  # success after 0, 10, 20 .. episodes
