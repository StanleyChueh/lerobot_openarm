"""Train the residual of residual.py on labelled robot episodes (RRL-AC, arXiv 2612.01035, rebuilt from the paper).

residual_run.py calls this after every round. By hand:

    # once: GR00T's features of the demonstrations, and the critics' warmup. The correction stays zero.
    python -m lerobot_robot_openarm_umeow.residual_train --dir=outputs/residual/battery \
        --policy=<GR00T repo or path> --demos=<dataset repo>
    # after each round of episodes recorded by robot_client.py --residual=explore:
    python -m lerobot_robot_openarm_umeow.residual_train --dir=outputs/residual/battery --add=<dataset> [--root=<folder>]

How each episode ended (1, 2 or 3 pressed at the robot) and which frames a person drove come from the dataset's
meta/openarm_eval.json; an episode without a label is left out. --success=0,3,7 labels a dataset that has none. Stop the
policy server first: this loads GR00T too, for the features. Then it learns, and writes actor.pt for --residual.

Only the insertion phase is learned (from the right gripper closed and the hands < 100 mm apart, to the last such
frame): reward 1 at its end if the episode succeeded, else 0.

What a person's help teaches (RRL-AC has none; from arXiv 2609.30023, 2609.22840, 2612.05206, whose results without the
first point were far worse):
  - the correction is pulled towards what the person did instead of GR00T's plan, cut to the correction's own limits;
  - what came before the first help counts as failed, what came after gets the episode's label;
  - rows a person drove are left out of the brake that keeps corrections small.

As in the paper: Algorithm 1, the networks and Table S3, 15,000 warmup iterations on demonstrations only, then
70 % robot / 30 % demonstration samples, 1.16 iterations per new robot sample (154,816 / 133,502). Do not count per
episode, ours are much shorter: 12.8 per sample first helped, then ruined the correction in a simulated insertion
(research/residual_rl/toy_rrlac.py). Not as in the paper:
  - in rounds, not while the robot runs (one GPU holds either the server or this);
  - the robot replaces a chunk after 3-8 of its 10 corrected rows (paper: all 10), and the correction is eased in over
    the first 6 rows;
  - the correction is a move of the hand seen from the other hand, at most 15 mm / 6 deg per chunk (paper: joints, 0.3 of
    their half range, up to 25 cm at this hand); exploration noise 0.35 mm / 0.14 deg, since it adds up here;
  - the brake allows 10 % of that limit on average, 1.5 mm (paper: 3 %, which learned too slowly in the simulation);
  - actions relative to the measured joints, scaled by the demonstrations' spread, since GR00T N1.7 plans that way;
  - of GR00T's features only the averaged image/language tokens, reduced to 64 numbers on the demonstrations, plus the hand's
    place and how far the commands are ahead of the hands, from the joints (paper: tokens and state token, all of them).
The paper gives no discount (0.995 per tick here) and a batch of 512 only for its speed measurements.
"""
import argparse
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .residual import (
    BOX_MARGIN, CLOSED, DELAY, H, MAX_DEG, MAX_MM, NEAR, RIGHT_GRIPPER, VIEW, Actor, Features, geometry, hands)

STRIDE = 2  # frames between cached observations; divides H, so the next decision's observation is cached too
NOISE = 0.35 / MAX_MM  # of the correction's limit, in each of its six directions: 0.35 mm, 0.14 deg
ITERATIONS_PER_SAMPLE = 1.16
DISAGREE = 4  # critics' spread, corrected / recorded actions; simulated: 5 to 60 after far too much training. Misses wrong labels
PREDICTABLE, JUDGED = 0.2, 20  # a person's corrections in episodes not trained on: this much closer than always giving the
# average one, judged from 20 helped episodes on. For something the recorded pictures do show: 25 to 42 % with 10, 55 to 62 % with 20


@dataclass
class Settings:  # Table S3, RRL-AC column, unless noted above
    batch: int = 512
    gamma: float = 0.995
    critics: int = 6
    subset: int = 2
    actor_lr: float = 1e-5
    critic_lr: float = 1e-4
    actor_every: int = 3
    polyak: float = 0.005
    conservative: float = 0.005
    margin: float = 0.1
    prior: float = 0.5
    pessimism: float = 3.0
    beta: float = 3.0
    beta_min: float = 0.25
    beta_max: float = 100.0
    bound: float = 0.3  # what a correction at its limit counts for the brake: the paper's c
    budget: float = 0.03  # allowed on average: 1.5 mm. The paper's 0.01 learned too slowly in simulation (toy_rrlac.py)
    budget_ema: float = 0.02
    budget_cap: float = 5.0
    budget_gain: float = 0.5
    atoms: int = 221
    v_min: float = -0.05
    v_max: float = 1.05
    online_share: float = 0.7
    copying: float = 1.0  # weight of the distance to a person's correction, in units of the limit, next to Q in 0..1
    copied: int = 256  # samples with a person's correction per actor step


class Ensemble(nn.Module):
    """`n` independent 4 x 512 networks run together: (B, inputs) -> (n, B, outputs)."""

    def __init__(self, n: int, inputs: int, outputs: int = 1, width: int = 512, depth: int = 4):
        super().__init__()
        sizes = [inputs] + [width] * depth + [outputs]
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        self.gains, self.shifts = nn.ParameterList(), nn.ParameterList()  # LayerNorm's, per network
        for a, b in zip(sizes, sizes[1:]):
            r = 1 / math.sqrt(a)  # nn.Linear's own initialization
            self.weights.append(nn.Parameter(torch.empty(n, a, b).uniform_(-r, r)))
            self.biases.append(nn.Parameter(torch.empty(n, 1, b).uniform_(-r, r)))
        for _ in range(depth):
            self.gains.append(nn.Parameter(torch.ones(n, 1, width)))
            self.shifts.append(nn.Parameter(torch.zeros(n, 1, width)))

    def forward(self, x):
        x = x.expand(len(self.weights[0]), *x.shape)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.gains):
                x = F.relu(F.layer_norm(x, x.shape[-1:]) * self.gains[i] + self.shifts[i])
        return x


class Learner:
    """Algorithm 1. Batches are Replay's: x (already Actor.encode_x'd), state, base, actions (absolute, (B, h, joints)),
    reach, reward, discount, next_x, and of a person's corrections held, teach and target."""

    def __init__(self, actor: Actor, x_dim: int, joints: int = 16, settings: Settings | None = None, device="cuda"):
        s = self.s = settings or Settings()
        inputs = x_dim + actor.shape[0] * joints
        self.actor = actor.to(device)
        self.q, self.q_target = (Ensemble(s.critics, inputs).to(device) for _ in range(2))
        self.priors = Ensemble(s.critics, inputs).to(device).requires_grad_(False)
        self.v, self.v_target = (Ensemble(1, x_dim, s.atoms).to(device) for _ in range(2))
        self.q_target.load_state_dict(self.q.state_dict())
        self.v_target.load_state_dict(self.v.state_dict())
        for target in (self.q_target, self.v_target):
            target.requires_grad_(False)
        self.atoms = torch.linspace(s.v_min, s.v_max, s.atoms, device=device)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=s.actor_lr)
        self.critic_opt = torch.optim.AdamW([*self.q.parameters(), *self.v.parameters()], lr=s.critic_lr)
        self.beta, self.displacement, self.iteration = s.beta, 0.0, 0

    def state_dict(self):
        return {"modules": {k: getattr(self, k).state_dict() for k in
                            ("actor", "q", "q_target", "priors", "v", "v_target", "actor_opt", "critic_opt")},
                "numbers": {k: getattr(self, k) for k in ("beta", "displacement", "iteration")}}

    def load_state_dict(self, saved):
        for k, v in saved["modules"].items():
            getattr(self, k).load_state_dict(v)
        for k, v in saved["numbers"].items():
            setattr(self, k, v)

    def _inputs(self, x, state, actions):
        return torch.cat([x, self.actor.encode_actions(actions, state)], 1)

    def _q(self, net, inputs):
        return (net(inputs) + self.s.prior * self.priors(inputs))[..., 0]  # (critics, B)

    def value(self, x, net=None):
        """The entropy-adaptive quantile of the value distribution (S1-S3)."""
        p = (net or self.v_target)(x)[0].softmax(-1)
        entropy = -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(self.s.atoms)
        quantile = (0.7 - 0.3 * entropy).clamp(0.5, 0.95)
        first = (p.cumsum(-1) < quantile[:, None]).sum(-1).clamp(max=self.s.atoms - 1)
        return self.atoms[first]

    def update(self, b: dict, train_actor: bool, helped: dict | None = None) -> dict:
        s = self.s
        data = self._inputs(b["x"], b["state"], b["actions"])
        with torch.no_grad():
            pair = torch.randperm(s.critics)[: s.subset]
            q_data = self._q(self.q_target, data)[pair].min(0).values.clamp(s.v_min, s.v_max)
            place = (q_data - s.v_min) / (s.v_max - s.v_min) * (s.atoms - 1)
            below = place.floor().long().clamp(max=s.atoms - 2)
            share = (place - below)[:, None]
            two_hot = torch.zeros(len(place), s.atoms, device=place.device)
            two_hot.scatter_(1, below[:, None], 1 - share).scatter_(1, below[:, None] + 1, share)
            y = b["reward"] + b["discount"] * self.value(b["next_x"])
        log_p = self.v(b["x"])[0].log_softmax(-1)
        value_loss = -(two_hot * log_p).sum(-1).mean()
        q = self._q(self.q, data)
        critic_loss = td = ((q - y) ** 2).mean()

        self.iteration += 1
        train_actor = train_actor and self.iteration % s.actor_every == 0
        if train_actor:
            moves = self.actor.moves(b["x"], b["state"], b["base"])
            corrected = self.actor.carried_out(moves, b["base"], b["reach"])
            policy = self._inputs(b["x"], b["state"], corrected)
            gap = self._q(self.q, policy.detach()) - q + s.margin
            critic_loss = td + s.conservative * gap.clamp(min=0).mean()
            q_policy = self._q(self.q_target, policy)
            own = 1 - b["held"]
            size = s.bound * ((moves / self.actor.limit).square().sum(-1) + 1e-12).sqrt()
            displacement = (size * own).sum() / own.sum().clamp_min(1)
            actor_loss = -(q_policy.mean(0) - s.pessimism * q_policy.std(0)).mean() + self.beta * displacement
            if helped is not None:
                copying = miss(self.actor, helped)
                actor_loss = actor_loss + s.copying * copying
        self.critic_opt.zero_grad(set_to_none=True)
        (critic_loss + value_loss).backward()
        self.critic_opt.step()
        info = {"td": td, "value_loss": value_loss, "q_data": q.mean()}
        if train_actor:
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
            seen = min(displacement.item(), s.budget_cap * s.budget)
            self.displacement += s.budget_ema * (seen - self.displacement)
            self.beta = min(max(self.beta + s.budget_gain * (self.displacement - s.budget), s.beta_min), s.beta_max)
            info |= {"q_policy": q_policy.mean(), "displacement": displacement, "beta": self.beta,
                     "spread": q.detach().std(0).mean(), "spread_policy": q_policy.detach().std(0).mean()}
            if helped is not None:
                info["copying"] = copying
        with torch.no_grad():
            for net, target in ((self.q, self.q_target), (self.v, self.v_target)):
                torch._foreach_lerp_(list(target.parameters()), list(net.parameters()), s.polyak)
        return info


def miss(actor: Actor, b: dict, moves: torch.Tensor | None = None) -> torch.Tensor:
    """Mean squared distance between the correction and a person's, over the rows the person drove, in units of the limit."""
    moves = actor.moves(b["x"], b["state"], b["base"]) if moves is None else moves
    return (((moves - b["target"]) / actor.limit).square().sum(-1) * b["teach"]).sum() / b["teach"].sum()


class Replay:
    """Transitions of one kind (demonstrations or robot), kept on the GPU."""

    def __init__(self, episodes: list[dict], gamma: float, device="cuda", h: int = H, stride: int = STRIDE):
        """Each episode: x, state, base, actions, reach, held, teach, target of its cached frames (every `stride`-th tick),
        the tick of the phase's last frame counted from the first cached one, and whether it succeeded."""
        parts = []
        for e in episodes:
            helped, total = e["held"].any(1), len(e["x"])
            # Where a person had to step in, GR00T had not managed: no credit for the stretch before, the label for the rest.
            cut = int(helped.argmax()) if helped.any() else 0
            for first, stop, end, success in ((0, cut, cut * stride, False),
                                              (cut, total, e["end"] - cut * stride, e["success"])):
                n = stop - first
                if n == 0:
                    continue
                left = np.maximum(end - np.arange(n) * stride, 0)  # ticks until the stretch ends
                last = left <= h  # it ends within this chunk: nothing to bootstrap from
                following = np.minimum(np.arange(n) + h // stride, n - 1)
                assert last[np.arange(n) + h // stride > n - 1].all()
                part = {k: e[k][first:stop] for k in ("x", "state", "base", "actions", "reach", "held", "teach", "target")}
                parts.append(part | {
                    "next_x": part["x"][following], "discount": np.where(last, 0.0, gamma**h),
                    "reward": np.where(last, gamma**left * float(success), 0.0)})
        self.data = {k: torch.as_tensor(np.concatenate([p[k] for p in parts]), dtype=torch.float32, device=device)
                     for k in (parts[0] if parts else ())}
        self.helped = self.data["teach"].any(1).nonzero()[:, 0] if parts else []

    def __len__(self):
        return len(self.data["reward"]) if self.data else 0

    def sample(self, n: int, among=None) -> dict:
        i = torch.randint(len(self) if among is None else len(among), (n,), device=self.data["reward"].device)
        i = i if among is None else among[i]
        return {k: v[i] for k, v in self.data.items()}


def learn(learner: Learner, demos: Replay, robot: Replay | None, iterations: int, train_actor: bool, log=print) -> dict:
    n, t0, info = learner.s.batch, time.perf_counter(), {}
    online = round(n * learner.s.online_share) if robot is not None and len(robot) else 0
    for i in range(1, iterations + 1):
        batch = demos.sample(n - online)
        if online:
            more = robot.sample(online)
            batch = {k: torch.cat([batch[k], more[k]]) for k in batch}
        helped = robot.sample(learner.s.copied, robot.helped) if online and train_actor and len(robot.helped) else None
        info |= learner.update(batch, train_actor, helped)
        if i % 2000 == 0 or i == iterations:
            log(f"  {i}/{iterations} ({i / (time.perf_counter() - t0):.0f}/s) "
                + ", ".join(f"{k} {float(v):.4f}" for k, v in info.items()))
    return {k: float(v) for k, v in info.items()}


def predictability(episodes: list[dict], actor: Actor, steps: int = 400) -> tuple[float, float] | None:
    """Can the pictures and joints tell which correction a person will make? Learned on 4 of 5 parts of the helped episodes,
    tested on the fifth: how much closer (1 = exact, 0 = no better) than always giving the average correction; the same
    without the pictures. None with fewer than 5 helped episodes."""
    device = actor.limit.device
    data = [{k: torch.as_tensor(e[k][rows], dtype=torch.float32, device=device) for k in ("x", "state", "base", "teach", "target")}
            for e in episodes if (rows := e["teach"].any(1)).any()]
    if len(data) < 5:
        return None
    order, wrong = torch.randperm(len(data)).tolist(), torch.zeros(3)
    for fold in range(5):
        test, train = ({k: torch.cat([data[i][k] for i in part]) for k in data[0]}
                       for part in (order[fold::5], [i for i in order if i not in order[fold::5]]))
        average = (train["target"] * train["teach"][..., None]).sum(0) / train["teach"].sum(0)[:, None].clamp_min(1)
        rows = float(test["teach"].sum())
        wrong[0] += rows * float(miss(actor, test, average))
        for blind in (0, 1):
            seen = torch.ones(train["x"].shape[1], device=device)
            seen[:VIEW * blind] = 0
            net = Actor(len(actor.x_mean), len(actor.scale), actor.corrected, actor.shape[1], actor.shape[0],
                        view=len(actor.view_mean)).to(device)
            net.load_state_dict(dict(actor.named_buffers()), strict=False)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
            for _ in range(steps):
                i = torch.randint(len(train["x"]), (256,), device=device)
                loss = miss(net, {k: v[i] for k, v in train.items()} | {"x": train["x"][i] * seen})
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                wrong[1 + blind] += rows * float(miss(net, test | {"x": test["x"] * seen}))
    return tuple((1 - wrong[1:] / wrong[0]).tolist())


# --- from recorded datasets to episodes ---------------------------------------------------------------------------


def insertion_phase(states: np.ndarray, actions: np.ndarray) -> tuple[int, int] | None:
    """First and last frame with the right gripper closed (once) and the hands within NEAR."""
    closed = np.flatnonzero(actions[:, RIGHT_GRIPPER] > CLOSED)
    near = np.flatnonzero(hands(torch.as_tensor(states))[1].numpy() < NEAR)
    near = near[near >= closed[0]] if len(closed) else near[:0]
    return (int(near[0]), int(near[-1])) if len(near) and near[-1] - near[0] >= H else None


class Gr00t:
    """The frozen policy as the policy server runs it: one observation in, features and the decoded chunk out."""

    def __init__(self, path: str):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors

        from .policy_loading import load_bf16

        config = PreTrainedConfig.from_pretrained(path)
        self.policy = load_bf16(lambda c: get_policy_class(c.type).from_pretrained(path, config=c), config)
        self.policy.to(config.device)
        self.preprocess, self.postprocess = make_pre_post_processors(config, pretrained_path=path)
        self.features = Features(self.policy)

    def __call__(self, raw: dict, dataset_features: dict) -> tuple[np.ndarray, np.ndarray]:
        from lerobot.async_inference.helpers import raw_observation_to_observation

        batch = self.preprocess(raw_observation_to_observation(raw, dataset_features, self.policy.config.image_features))
        chunk = self.postprocess(self.policy.predict_action_chunk(batch))[0].float().cpu().numpy()
        return self.features.take()[0].cpu().numpy(), chunk


def cache_dataset(repo: str, policy_path: str, out: Path, root: str | None = None) -> None:
    """GR00T's features and plan for every STRIDE-th insertion frame of a dataset, one .npz per dataset."""
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .common import MOTOR_KEYS

    data = LeRobotDataset(repo, root=root, return_uint8=True)
    if not data.features["observation.state"]["names"] == data.features["action"]["names"] == MOTOR_KEYS:
        raise SystemExit(f"{repo}: its joints are not this robot's {MOTOR_KEYS}")
    table = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "observation.state", "action"])
                       for f in sorted((Path(data.root) / "data").rglob("*.parquet"))]).sort_values("index")
    model, rows, skipped, t0 = Gr00t(policy_path), [], [], time.perf_counter()
    for episode, t in table.groupby("episode_index"):
        states, actions, first = np.stack(t["observation.state"]), np.stack(t["action"]), int(t["index"].iloc[0])
        phase = insertion_phase(states, actions)
        if phase is None:
            skipped.append(int(episode))
            continue
        for i in range(max(phase[0], 1), phase[1] + 1, STRIDE):
            item = data[first + i]
            raw = {k.removeprefix("observation.images."): item[k].permute(1, 2, 0).numpy() for k in data.meta.camera_keys}
            raw |= {**dict(zip(MOTOR_KEYS, states[i])), "task": item["task"]}
            torch.manual_seed(first + i)
            view, chunk = model(raw, data.features)
            # The robot executes chunk rows DELAY.. of a decision at tick i; past the episode, its last target.
            executed = actions[np.minimum(i + DELAY + np.arange(H), len(actions) - 1)]
            rows.append((int(episode), i, phase[1], view, states[i], actions[i - 1], chunk[DELAY:DELAY + H], executed))
        print(f"  {repo} episode {episode}: {len(rows)} frames, {time.perf_counter() - t0:.0f} s", flush=True)
    names = ("episode", "frame", "end", "view", "state", "sent", "base", "actions")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.npz")
    np.savez(partial, **{k: np.array(v) for k, v in zip(names, zip(*rows) if rows else [[]] * len(names))},
             skipped=np.array(skipped, int), task=data[0]["task"])
    partial.rename(out)  # an interrupted run leaves no half-written cache behind
    if skipped:
        print(f"  {repo}: no insertion phase in episodes {skipped}; not used", flush=True)


def outcomes(repo: str, root: str | None, cache: Path, success: str | None) -> dict[int, dict]:
    """How each episode of a robot dataset ended, and the frames a person drove; None where nobody said it."""
    from lerobot.utils.constants import HF_LEROBOT_HOME

    from .eval_recording import EVAL_JSON

    if success is not None:
        c = np.load(cache)
        known, good = {*c["episode"].tolist(), *c["skipped"].tolist()}, {int(v) for v in success.split(",") if v.strip()}
        if good - known:
            raise SystemExit(f"--success names episodes {sorted(good - known)}, which {repo} does not have")
        return {e: {"success": e in good, "held": []} for e in sorted(known)}
    path = (Path(root) if root else HF_LEROBOT_HOME / repo) / EVAL_JSON
    if not path.exists():
        raise SystemExit(f"{path} is missing: nobody labelled these episodes. --success=0,3,7 names the successful ones.")
    return {e["episode_index"]: {"success": e["success"], "held": e.get("held", [])}
            for e in json.loads(path.read_text())["episodes"]}


def load_episodes(path: Path, actor: Actor, labels: dict[int, dict] | None = None) -> list[dict]:
    """The cached episodes as the learner needs them. labels: outcomes(); None = demonstrations, all succeeded."""
    c = np.load(path)
    c = {k: c[k] for k in ("episode", "frame", "end", "view", "state", "sent", "base", "actions")}
    if not len(c["episode"]):  # a round in which the hands never came together
        return []
    state, base, actions = (torch.as_tensor(c[k], dtype=torch.float32) for k in ("state", "base", "actions"))
    told, move, reach = geometry(state, torch.as_tensor(c["sent"]))
    device = actor.limit.device
    with torch.no_grad():
        c["x"] = actor.encode_x(torch.as_tensor(c.pop("view")).to(device), told.to(device)).cpu().numpy()
        target, size = actor.target(move.float().to(device), (actions - base).to(device))
    c |= {"reach": reach.float().numpy(), "target": target.cpu().numpy(), "size": size.cpu().numpy()}
    near = (hands(state)[1] <= NEAR).numpy()  # the server corrects nothing further apart
    rows, out = c["frame"][:, None] + DELAY + np.arange(H), []
    for e in np.unique(c["episode"]).tolist():
        label = {"success": True, "held": []} if labels is None else labels.get(e, {"success": None})
        if label["success"] is None:
            continue
        k = c["episode"] == e
        held = np.zeros((k.sum(), H), bool)
        for first, last in label["held"]:
            held |= (rows[k] >= first) & (rows[k] <= last)
        late = bool(label["held"]) and label["held"][0][0] > rows[k].max()  # helped only after the hands parted: GR00T's try had failed
        out.append({n: c[n][k] for n in ("x", "state", "base", "actions", "reach", "target", "size")}
                   | {"held": held, "teach": held & near[k, None], "episode": e, "success": bool(label["success"]) and not late,
                      "end": int(c["end"][k][0] - c["frame"][k][0])})
    return out


def new_actor(demos: Path) -> tuple[Actor, torch.Tensor]:
    """An actor scaled to the demonstrations' cache, and the space the right hand used in them."""
    c = np.load(demos)
    view, state, actions = (torch.as_tensor(c[k], dtype=torch.float32) for k in ("view", "state", "actions"))
    told = geometry(state, torch.as_tensor(c["sent"]))[0].float()
    actor = Actor(VIEW + told.shape[1], view=view.shape[1])
    actor.view_mean.copy_(view.mean(0))
    actor.view_basis.copy_(torch.linalg.svd(view - view.mean(0), full_matrices=False).Vh[:VIEW].T)
    x = torch.cat([(view - actor.view_mean) @ actor.view_basis, told], 1)
    actor.x_mean.copy_(x.mean(0))
    actor.x_std.copy_(x.std(0).clamp_min(1e-3))  # 1 mm, 1 mrad
    relative = (actions - state[:, None]).flatten(0, 1)
    actor.middle.copy_(relative.mean(0))
    actor.scale.copy_(relative.std(0).clamp_min(0.005))
    low, high = actions.flatten(0, 1).min(0).values, actions.flatten(0, 1).max(0).values
    actor.low.copy_(low - 0.05 * (high - low))
    actor.high.copy_(high + 0.05 * (high - low))
    actor.limit.copy_(torch.tensor([MAX_MM / 1e3] * 3 + [math.radians(MAX_DEG)] * 3))
    place = hands(state)[0]
    return actor, torch.stack([place.min(0).values - BOX_MARGIN, place.max(0).values + BOX_MARGIN])


def save_actor(directory: Path, actor: Actor, box: torch.Tensor, about: str, policy: str) -> None:
    partial = directory / "actor.partial.pt"
    torch.save({"actor": actor.state_dict(), "x_dim": len(actor.x_mean), "view": len(actor.view_mean), "box": box,
                "noise": NOISE, "about": about, "policy": policy}, partial)
    partial.rename(directory / "actor.pt")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--policy", help="the frozen GR00T (first run)")
    p.add_argument("--demos", help="its training dataset (first run)")
    p.add_argument("--add", help="a dataset of recorded robot episodes, not added before")
    p.add_argument("--success", help="its successful episodes, e.g. 0,3,7 ('' if none), if it was recorded without labels")
    p.add_argument("--root", help="folder of the new dataset (--add, else --demos), if it is not in the lerobot cache")
    p.add_argument("--iterations", type=int, help=f"default {ITERATIONS_PER_SAMPLE} per added sample")
    a = p.parse_args()
    if a.success is not None and not a.add:
        p.error("--success needs --add")
    a.dir.mkdir(parents=True, exist_ok=True)
    learner_file, saved = a.dir / "learner.pt", None  # everything needed to go on, in one file
    if learner_file.exists():
        saved = torch.load(learner_file, map_location="cuda", weights_only=True)
        run = saved["run"]
        if (a.policy or run["policy"]) != run["policy"] or (a.demos or run["demos"]) != run["demos"]:
            p.error(f"{a.dir} was started with {run['policy']} and {run['demos']}; use another --dir")
    elif a.policy and a.demos:
        run = {"policy": a.policy, "demos": a.demos, "robot": []}
    else:
        p.error("the first run needs --policy and --demos")
    if a.add and a.add in [r["dataset"] for r in run["robot"]]:
        p.error(f"{a.add} was added before; record each round under a new name")

    def cached(repo, root=None):
        path = a.dir / "cache" / (repo.replace("/", "--") + ".npz")
        if not path.exists():
            cache_dataset(repo, run["policy"], path, root)
            torch.cuda.empty_cache()
        return path

    demos = cached(run["demos"], None if a.add else a.root)
    if not len(np.load(demos)["episode"]):
        raise SystemExit(f"[residual] nothing to correct in {run['demos']}: the correction works while the right gripper holds something"
                         f" and the hands are less than {NEAR * 1e3:.0f} mm apart, as in the battery insertion. That never happens there.")
    run["task"] = str(np.load(demos)["task"])
    if a.add:
        path = cached(a.add, a.root)
        labels = outcomes(a.add, a.root, path, a.success)
        run["robot"].append({"dataset": a.add, "labels": labels})

    torch.manual_seed(0)
    actor, box = new_actor(demos)
    actor.cuda()
    learner = Learner(actor, len(actor.x_mean))
    demo_replay = Replay(load_episodes(demos, actor), learner.s.gamma)
    if saved:
        learner.load_state_dict(saved)
    else:
        print(f"warmup: critics only, {len(demo_replay)} samples of the demonstrations", flush=True)
        learn(learner, demo_replay, None, 15000, train_actor=False)
    if a.add:
        rounds = [load_episodes(cached(r["dataset"]), actor, r["labels"]) for r in run["robot"]]
        robot, new = sum(rounds, []), rounds[-1]
        unlabelled = [e for e, label in labels.items() if label["success"] is None]
        away = sorted(set(labels) - set(unlabelled) - {e["episode"] for e in new})
        helped = [e for e in new if e["held"].any()]
        print(f"new: {len(new)} episodes, {sum(e['success'] for e in new)} successful; a person helped in {len(helped)}"
              + (f"; not used: {unlabelled} have no label" if unlabelled else "")
              + (f"; not used: in {away} the hands never came together" if away else ""), flush=True)
        if helped:
            # Rows 2 to 4: usually executed before the next chunk arrives.
            size = np.concatenate([e["size"][:, 2:5].max(-1)[e["teach"][:, 2:5]] for e in helped])
            if len(size):
                print(f"the person's corrections: median {np.median(size) * MAX_MM:.1f} mm (or the same share of {MAX_DEG:g} deg),"
                      f" {np.mean(size > 1):.0%} larger than the limit of {MAX_MM:g} mm", flush=True)
        if new:
            robot_replay = Replay(robot, learner.s.gamma)
            iterations = a.iterations or round(ITERATIONS_PER_SAMPLE * sum(len(e["x"]) for e in new))
            info = learn(learner, demo_replay, robot_replay, iterations, train_actor=True)
            if info["spread_policy"] > DISAGREE * info["spread"]:
                print(f"WARNING: the critics disagree about the new correction {info['spread_policy'] / info['spread']:.0f} times"
                      " as much as about what the robot did. In simulation that came with corrections that got worse. Better go"
                      " back to the round before: copy its actor_*_episodes.pt over actor.pt.", flush=True)
        if skill := predictability(robot, learner.actor):
            count = sum(e["teach"].any() for e in robot)
            print(f"can it see which correction is needed? In {count} helped episodes, each tested without training on it, it comes"
                  f" {skill[0]:.0%} closer to the person's correction than always giving the average one ({skill[1]:.0%} without the"
                  f" pictures). Needed: {PREDICTABLE:.0%} with {JUDGED} helped episodes or more.", flush=True)
            if skill[0] < PREDICTABLE and count >= JUDGED:
                print("STOP: it cannot tell your corrections from what it sees. More rounds are unlikely to help; the inputs must"
                      " change (a closer camera, a force signal).", flush=True)
    episodes = len(robot) if a.add else 0
    save_actor(a.dir, learner.actor, box, f"{episodes} robot episodes, {learner.iteration} iterations", run["policy"])
    shutil.copy(a.dir / "actor.pt", a.dir / f"actor_{episodes:03d}_episodes.pt")  # a later round can be worse
    # Last: if this run stops anywhere before, the round is not in learner.pt and can simply be added again.
    torch.save(learner.state_dict() | {"run": run}, learner_file.with_suffix(".partial.pt"))
    learner_file.with_suffix(".partial.pt").rename(learner_file)
    print(f"wrote {a.dir / 'actor.pt'}"
          + ("" if a.add else " (zero correction: the robot does exactly what GR00T plans)"), flush=True)


if __name__ == "__main__":
    main()
