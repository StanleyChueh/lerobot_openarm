"""A small learned correction on top of a frozen GR00T (residual RL), as the policy server runs it.

    python -m lerobot_robot_openarm_umeow.policy_server ... --residual=outputs/residual/battery

The whole loop (server, robot runs, training) is one command: residual_run.py. Training: residual_train.py.

After RRL-AC (arXiv 2612.01035; no public code, rebuilt from the paper). A small network sees GR00T's image/language tokens
averaged, the right hand's place in the left hand's frame, how far each hand's last command is ahead of the hand (the only
force signal in this robot's recordings), and the chunk GR00T planned. It answers with a small move of the right hand for each
of the chunk rows DELAY .. DELAY+H-1, the rows this robot executes (rows 0-2 are past when a chunk arrives): millimetres and
degrees along the left hand's axes, because the left hand holds the charger, turned into the right arm's 7 joints. It is eased
in over the first RAMP rows, so a new chunk does not start with a jump; the rows before get the first row's correction, the
rows after the last one's. Nothing is added
  - before the right gripper has closed, or while the hands are more than NEAR apart (99 % of the pressing in the battery
    demonstrations happens closer);
  - beyond MAX_MM / MAX_DEG at the hand per chunk;
  - that aims the hand more than LEAD ahead of where it really is, or than GR00T does where GR00T aims further;
  - that takes the hand out of the space the demonstrations used (+10 mm), relative to the other hand.
GR00T's actions are relative to the measured joints, so a correction the arm carries out stays: it is a step, not an
offset. The next chunk decides again from what the cameras show then. So MAX_MM bounds one step, not the episode: a
steady correction moves a free hand up to about 70 mm/s, until it reaches the edge of that space. A blocked hand is not
pushed harder and harder, because every chunk starts from where the hand really is.
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from torch import nn

from .common import DEFAULT_URDF, MOTOR_KEYS

DELAY, H, RAMP = 3, 10, 6  # battery runs: 3 rows dropped per chunk (p5-p95: 2-5), a new chunk every 0.08-0.25 s
RIGHT = [MOTOR_KEYS.index(f"RJ{n}.pos") for n in range(1, 8)]
LEFT = [MOTOR_KEYS.index(f"LJ{n}.pos") for n in range(1, 8)]
GRIPPERS = [MOTOR_KEYS.index("RJ8.pos"), MOTOR_KEYS.index("LJ8.pos")]
RIGHT_GRIPPER, CLOSED = GRIPPERS[0], -0.65  # rad, commanded: open -1.28, closed 0.06
NEAR = 0.10  # m between the hands
# Until 2026-12-28 7 mm eased in over 3 rows: 96 % of what a person did in the first 10 runs was larger (median 19 mm). 15 mm over 6
# rows starts as fast (2.5 against 2.3 mm per row). LEAD: as far as a person's takeover (takeover.py), 95 % of the demos stay below 35 mm.
MAX_MM, MAX_DEG, LEAD, BOX_MARGIN = 15.0, 6.0, 0.030, 0.010
VIEW = 64  # numbers kept of GR00T's 2048 averaged tokens: 32 to 128 read the hand's place equally well, 512 worse


class Hand:
    """Forward kinematics of one hand's TCP from the URDF, (..., 7) joints -> (..., 4, 4). Not pinocchio: with ROS
    sourced, its import fails in this environment."""

    def __init__(self, side: str, urdf: str = DEFAULT_URDF):
        parent = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().iter("joint")
                  if j.find("child") is not None}
        link, chain = f"openarm_{side}_hand_tcp", []
        while link in parent:
            chain.append(parent[link])
            link = chain[-1].find("parent").get("link")
        self.steps, limits = [], []  # (fixed transform, axis or None)
        for j in reversed(chain):
            origin = j.find("origin")
            xyz, rpy = ([float(v) for v in (origin.get(k) if origin is not None and origin.get(k) else "0 0 0").split()]
                        for k in ("xyz", "rpy"))
            fixed = torch.eye(4, dtype=torch.float64)
            for axis, angle in zip(torch.eye(3, dtype=torch.float64), rpy):  # R = Rz Ry Rx
                fixed[:3, :3] = _rotation(axis, torch.tensor(angle, dtype=torch.float64)) @ fixed[:3, :3]
            fixed[:3, 3] = torch.tensor(xyz, dtype=torch.float64)
            kind = j.get("type")
            if kind not in ("fixed", "revolute", "continuous"):
                raise ValueError(f"{j.get('name')}: a {kind} joint between the base and the {side} hand")
            self.steps.append((fixed, None if kind == "fixed" else torch.tensor(
                [float(v) for v in j.find("axis").get("xyz").split()], dtype=torch.float64)))
            if kind == "revolute":
                limits.append([float(j.find("limit").get(k)) for k in ("lower", "upper")])
        if sum(axis is not None for _, axis in self.steps) != 7:
            raise ValueError(f"expected 7 joints between the base and the {side} hand")
        self.limits = torch.tensor(limits, dtype=torch.float64)  # (7, 2)

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        return self.jacobian(q)[0]

    def jacobian(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(the pose, how it moves: (..., 6, 7), m and rad along the base's axes per rad of each joint)."""
        q = q.double().cpu()
        pose, axes, places = torch.eye(4, dtype=torch.float64).expand(*q.shape[:-1], 4, 4), [], []
        for fixed, axis in self.steps:
            pose = pose @ fixed
            if axis is not None:
                axes.append(pose[..., :3, :3] @ (axis / axis.norm()))
                places.append(pose[..., :3, 3])
                turn = torch.eye(4, dtype=torch.float64).repeat(*q.shape[:-1], 1, 1)
                turn[..., :3, :3] = _rotation(axis, q[..., len(axes) - 1])
                pose = pose @ turn
        axes = torch.stack(axes, -1)
        arm = pose[..., :3, 3:] - torch.stack(places, -1)
        return pose, torch.cat([torch.linalg.cross(axes, arm, dim=-2), axes], -2)


def _rotation(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y, z = (axis / axis.norm()).tolist()
    k = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=torch.float64)
    angle = angle[..., None, None]
    return torch.eye(3, dtype=torch.float64) + angle.sin() * k + (1 - angle.cos()) * k @ k


RIGHT_HAND, LEFT_HAND = Hand("right"), Hand("left")


def solve(jacobian: torch.Tensor) -> torch.Tensor:
    """(..., 7, 6): the smallest joint change that makes a move of the hand (damped near singular poses)."""
    square = jacobian @ jacobian.transpose(-1, -2) + 1e-4 * torch.eye(6, dtype=torch.float64)
    return jacobian.transpose(-1, -2) @ torch.linalg.inv(square)


def hands(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(right hand position in the left hand's frame, distance between the hands), in m, of (..., 16) joints."""
    left, right = LEFT_HAND(state[..., LEFT]), RIGHT_HAND(state[..., RIGHT])
    offset = right[..., :3, 3] - left[..., :3, 3]
    return (left[..., :3, :3].transpose(-1, -2) @ offset[..., None])[..., 0], offset.norm(dim=-1)


def geometry(state: torch.Tensor, sent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Of (B, 16) measured joints and the command that stood when they were read, seen from the left hand (m, rad):
    what the joints tell the networks (B, 23): the right hand's place and turn, how far each hand's command is ahead of
    it, the grippers; `move` (B, 6, 7), how the right arm's joints move the right hand; and `reach` (B, 7, 6), back."""
    state, sent = state.double().cpu(), sent.double().cpu()
    (left, left_moves), (right, right_moves) = LEFT_HAND.jacobian(state[:, LEFT]), RIGHT_HAND.jacobian(state[:, RIGHT])
    view = left[:, :3, :3].transpose(1, 2)
    view = torch.cat([torch.cat([view, 0 * view], 2), torch.cat([0 * view, view], 2)], 1)  # places and turns alike
    move, ahead = view @ right_moves, (sent - state)[..., None]
    told = [hands(state)[0], (view[:, :3, :3] @ right[:, :3, :2]).flatten(1), (move @ ahead[:, RIGHT])[..., 0],
            (view @ left_moves @ ahead[:, LEFT])[..., 0], state[:, GRIPPERS]]
    return torch.cat(told, 1), move, solve(move)


def ball(v: torch.Tensor, limit: torch.Tensor, soft: bool = False) -> torch.Tensor:
    """`v` (..., moves) with its shift and its turn (each 3 numbers) no longer than the limit, direction kept.
    soft: a smooth version for the network's raw output, which counts in units of the limit."""
    out = []
    for part, bound in zip(v.split(3, -1), limit.split(3)):
        length = (part.square().sum(-1, keepdim=True) + 1e-12).sqrt()
        out.append(part * (bound[0] * length.tanh() / length if soft else (bound[0] / length).clamp(max=1)))
    return torch.cat(out, -1)


class Actor(nn.Module):
    """RRL-AC's residual network, 3 x 512 with LayerNorm, and the constants its input and output are scaled with
    (set from the demonstrations by residual_train.py). Starts at exactly zero correction."""

    def __init__(self, x_dim: int, joints: int = 16, corrected: list[int] = RIGHT, moves: int = 6, h: int = H,
                 width: int = 512, view: int = 2048):
        super().__init__()
        self.shape, self.corrected = (h, moves), list(corrected)
        layers, n = [], x_dim + h * joints
        for _ in range(3):
            layers += [nn.Linear(n, width), nn.LayerNorm(width), nn.ReLU()]
            n = width
        self.net = nn.Sequential(*layers, nn.Linear(width, h * moves))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        for name, size in (("x_mean", x_dim), ("x_std", x_dim), ("scale", joints), ("middle", joints),
                           ("low", joints), ("high", joints), ("limit", moves),
                           ("view_mean", view), ("view_basis", (view, VIEW))):
            self.register_buffer(name, torch.ones(size))
        self.register_buffer("ramp", ((torch.arange(h) + 1) / RAMP).clamp(max=1)[:, None])

    def encode_x(self, view, told):
        """What the networks see of (B, 2048) averaged tokens and geometry()'s (B, 23) numbers, standardized."""
        x = torch.cat([(view.float() - self.view_mean) @ self.view_basis, told.float()], 1)
        return ((x - self.x_mean) / self.x_std).clamp(-5, 5)

    def encode_actions(self, actions, state):
        """Absolute targets (B, h, joints) as the networks see them: relative to the measured joints, flat."""
        return ((actions - state[:, None] - self.middle) / self.scale).flatten(1)

    def target(self, move, change):
        """The correction this actor can give that comes closest to a wanted joint change (B, h, joints), as moves of the
        hand; and by how many times the limit the wanted one is larger (B, h, shift and turn)."""
        wanted = change[..., self.corrected].to(move) @ move.transpose(1, 2)
        size = torch.stack([v.norm(dim=-1) / b[0] for v, b in zip(wanted.split(3, -1), self.limit.split(3))], -1)
        return self.ramp * ball(wanted / self.ramp, self.limit), size

    def moves(self, x, state, base, noise=0.0):
        """The correction as moves of the hand (B, h, moves), eased in; `noise` is in units of the limit."""
        raw = self.net(torch.cat([x, self.encode_actions(base, state)], 1)).view(-1, *self.shape)
        return self.ramp * (ball(raw, self.limit, soft=True) + noise * self.limit)

    def forward(self, x, state, base, reach, noise=0.0):
        """Corrected absolute targets (B, h, joints); reach: (B, corrected joints, moves), joints per move."""
        return self.carried_out(self.moves(x, state, base, noise), base, reach)

    def carried_out(self, moves, base, reach):
        change = torch.zeros_like(base)
        change[..., self.corrected] = moves @ reach.transpose(1, 2)
        # The demonstrations' joint range (+5 %) bounds the correction; a base target beyond it is left alone.
        return torch.maximum(torch.minimum(base + change, base.maximum(self.high)), base.minimum(self.low))


class Features:
    """GR00T's own view of an observation, caught while it predicts: its image/language tokens averaged."""

    def __init__(self, policy):
        head = getattr(getattr(policy, "_groot_model", None), "action_head", None)
        if head is None:
            raise ValueError("--residual reads GR00T N1.7's features; this policy has none")
        self._seen = {}
        head.vl_self_attention.register_forward_hook(lambda _m, _i, out: self._seen.__setitem__("tokens", out))

    def take(self) -> torch.Tensor:
        """(B, 2048) of the last prediction. One observation at a time: no padding tokens to leave out."""
        return self._seen.pop("tokens").float().mean(1)


class Gate:
    """The insertion: from the moment the right gripper has closed, whenever the hands are within NEAR."""

    def __init__(self):
        self.holding = False

    def __call__(self, gripper: float, state: torch.Tensor) -> bool:
        self.holding |= gripper > CLOSED
        return self.holding and float(hands(state)[1]) <= NEAR


class Residual:
    """The trained correction, applied to decoded chunks."""

    def __init__(self, path: str, policy, device: str):
        path = Path(path).expanduser()
        saved = torch.load(path / "actor.pt" if path.is_dir() else path, map_location=device, weights_only=True)
        self.actor = Actor(saved["x_dim"], view=saved["view"]).to(device).eval()
        self.actor.load_state_dict(saved["actor"])
        self.box, self.about, self.trained_on = saved["box"].double().cpu(), saved["about"], saved["policy"]
        self.noise = saved["noise"]
        self.features = Features(policy)
        self.reset()

    def reset(self) -> None:
        self.gate = Gate()  # a new episode

    @torch.no_grad()
    def __call__(self, chunk: torch.Tensor, state: torch.Tensor, sent: torch.Tensor, mode: str = "on"):
        """(1, T, 16) absolute targets, the (16,) measured joints and the command that stood when they were read ->
        corrected targets, and what was done. mode: "on", "explore" (with the noise it learns from) or "off"."""
        view = self.features.take()
        if view.shape[1] != len(self.actor.view_mean):  # checked on every chunk: it shows before the arm is near anything
            raise ValueError(f"this residual was trained on another GR00T: {len(self.actor.view_mean)} features, not {view.shape[1]}")
        if chunk.shape[1] < DELAY + H:
            raise ValueError(f"--residual needs chunks of at least {DELAY + H} actions, got {chunk.shape[1]}")
        device = view.device
        told, _, reach = geometry(state[None], sent[None])
        base = chunk[:, DELAY:DELAY + H].float().to(device)
        # One noise for the whole chunk, as in the paper.
        noise = self.noise * torch.randn(1, 1, self.actor.shape[1], device=device) if mode == "explore" else 0.0
        x = self.actor.encode_x(view, told.to(device))
        change = (self.actor(x, state.float().to(device)[None], base, reach.float().to(device), noise) - base)[0].double().cpu()
        planned = chunk[0, DELAY:DELAY + H].double().cpu()
        change, note = limit_change(planned, change, state.double().cpu(), self.box)
        # Decided last: an error above shows on the first chunk.
        if not self.gate(float(chunk[0, DELAY, RIGHT_GRIPPER]), state) or mode == "off":
            return chunk, "off"
        rows = change[(torch.arange(chunk.shape[1]) - DELAY).clamp(0, H - 1)]
        return chunk + rows.to(chunk)[None], note


def limit_change(base: torch.Tensor, change: torch.Tensor, state: torch.Tensor, box: torch.Tensor):
    """Scale the (H, 16) correction of a chunk to MAX_MM / MAX_DEG at the hand and to LEAD ahead of it; drop it if it leads out
    of the box."""
    if not torch.isfinite(change).all():
        return torch.zeros_like(change), "dropped: not a number"
    before = RIGHT_HAND(base[:, RIGHT])

    def moved(change):
        after = RIGHT_HAND((base + change)[:, RIGHT])
        turn = before[:, :3, :3].transpose(1, 2) @ after[:, :3, :3]
        cos = ((turn.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1)
        return (float((after[:, :3, 3] - before[:, :3, 3]).norm(dim=1).max()) * 1e3,
                math.degrees(float(cos.acos().max())))

    mm, deg = moved(change)
    share = min(1.0, MAX_MM / max(mm, 1e-9), MAX_DEG / max(deg, 1e-9))
    if share < 1:
        change = change * share
        mm, deg = moved(change)

    here = RIGHT_HAND(state[RIGHT])[:3, 3]
    ahead = before[:, :3, 3] - here
    furthest = ahead.norm(dim=1).clamp(min=LEAD)

    def too_far(change):
        return (RIGHT_HAND((base + change)[:, RIGHT])[:, :3, 3] - here).norm(dim=1) > furthest + 1e-4

    if too_far(change).any():
        less, more = 0.0, 1.0  # the largest share that stays inside, by halving: none of it always does
        for _ in range(12):
            half = (less + more) / 2
            less, more = (less, half) if too_far(change * half).any() else (half, more)
        change, share = change * less, share * less
        mm, deg = moved(change)

    def outside(actions):  # where the hand would be, seen from the other hand as it is now
        both = state.repeat(len(actions), 1)
        both[:, RIGHT] = actions[:, RIGHT]
        p = hands(both)[0]
        return ((box[0] - p).clamp(min=0) + (p - box[1]).clamp(min=0)).sum(1)

    if (outside(base + change) > outside(base) + 1e-6).any():
        return torch.zeros_like(change), f"dropped: {mm:.1f} mm would leave the demonstrated space"
    return change, f"{mm:.1f} mm {deg:.1f} deg" + (" (scaled down)" if share < 1 else "")
