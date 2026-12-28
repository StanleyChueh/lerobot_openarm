"""The residual on top of GR00T: geometry, limits, zero start, the learner's targets, copying a person's corrections, the
server hook. Fake policy, no robot. The comparison with pinocchio needs an environment without ROS:

    env -i HOME=$HOME PATH=$PATH .venv/bin/python plugins/tests/test_residual.py
"""
import json
import logging
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lerobot_robot_openarm_umeow import policy_server
from lerobot_robot_openarm_umeow import residual as r
from lerobot_robot_openarm_umeow import residual_run
from lerobot_robot_openarm_umeow import residual_train as t

FAILS = []
torch.manual_seed(0)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


# --- geometry
try:
    import pinocchio as pin
except ImportError:
    print("SKIP  kinematics against pinocchio (it does not import here)")
else:
    model = pin.buildModelFromUrdf(r.DEFAULT_URDF)
    data, worst = model.createData(), 0.0
    for q in torch.rand(50, 7) * 2 - 1:
        for side, hand, first in (("left", r.LEFT_HAND, 0), ("right", r.RIGHT_HAND, 9)):
            full = np.zeros(model.nq)
            full[first:first + 7] = q
            pin.framesForwardKinematics(model, data, full)
            frame = model.getFrameId(f"openarm_{side}_hand_tcp")
            want, (pose, jacobian) = data.oMf[frame].homogeneous, hand.jacobian(q)
            moves = pin.computeFrameJacobian(model, data, full, frame, pin.LOCAL_WORLD_ALIGNED)[:, first:first + 7]
            worst = max(worst, float(np.abs(pose.numpy() - want).max()), float(np.abs(jacobian.numpy() - moves).max()))
    check("hand poses and how joints move them equal pinocchio's", worst < 1e-6, f"largest difference {worst:.1e}")

# --- a trained-looking checkpoint near a real insertion pose
near = torch.zeros(16)
near[r.RIGHT] = torch.tensor([0.10, 0.10, -0.60, 1.60, 0.0, 0.0, 0.0])
near[r.LEFT] = torch.tensor([-0.10, -0.10, 0.60, 1.60, 0.0, 0.0, 0.0])
position = r.hands(near)[0]
wide = torch.stack([position - 1, position + 1]).double()
base = near.repeat(r.H, 1).double()


def shift(rad):
    change = torch.zeros(r.H, 16, dtype=torch.float64)
    change[:, r.RIGHT] = rad
    return change


def hand_mm(change):
    return float((r.RIGHT_HAND((base + change)[:, r.RIGHT]) - r.RIGHT_HAND(base[:, r.RIGHT]))[:, :3, 3].norm(dim=1).max()) * 1e3


small, _ = r.limit_change(base, shift(0.001), near.double(), wide)
check("a small correction passes unchanged", torch.equal(small, shift(0.001)))
big, note = r.limit_change(base, shift(0.05), near.double(), wide)
check("a large one is scaled to the limit", hand_mm(shift(0.05)) > 20 and hand_mm(big) < r.MAX_MM * 1.03, note)
here = r.RIGHT_HAND(near[r.RIGHT].double())[:3, 3]
def lead(change, plan):
    return float((r.RIGHT_HAND((plan + change)[:, r.RIGHT])[:, :3, 3] - here).norm(dim=1).max()) * 1e3
ahead25 = base + shift(0.05) * (0.025 / (hand_mm(shift(0.05)) / 1e3))  # GR00T aims 25 mm ahead of the hand already
capped, note = r.limit_change(ahead25, shift(0.05), near.double(), wide)
check("it never aims further than 30 mm ahead of the hand", 24 < lead(0 * capped, ahead25) < 26 and 29 < lead(capped, ahead25) < 30.2, note)
back, _ = r.limit_change(ahead25, shift(-0.012), near.double(), wide)
check("easing GR00T's push is not cut by that", torch.equal(back, shift(-0.012)))
beyond40 = base + shift(0.05) * (0.040 / (hand_mm(shift(0.05)) / 1e3))
check("where GR00T aims further itself, nothing is added in that direction", lead(r.limit_change(beyond40, shift(0.02), near.double(), wide)[0], beyond40)
      <= lead(0 * base, beyond40) + 0.2)
nan, _ = r.limit_change(base, shift(float("nan")), near.double(), wide)
check("not-a-number is dropped", bool((nan == 0).all()))
tight = torch.stack([position, position]).double()
out, note = r.limit_change(base, shift(0.005), near.double(), tight)
check("leaving the demonstrated space is dropped", bool((out == 0).all()), note)

# --- what the joints tell, seen from the left hand
sent = near.clone()
sent[r.RIGHT[3]] += 0.02
told, move, reach = r.geometry(near[None], sent[None])
left = r.LEFT_HAND(near[r.LEFT])[:3, :3].T
ahead = left @ (r.RIGHT_HAND(sent[r.RIGHT]) - r.RIGHT_HAND(near[r.RIGHT]))[:3, 3]
check("the hand's place and how far its command is ahead of it", torch.allclose(told[0, :3], r.hands(near)[0])
      and torch.allclose(told[0, 9:12], ahead, atol=2e-4) and bool((told[0, 15:21] == 0).all()), f"{(told[0, 9:12] * 1e3).numpy().round(1)} mm")
check("moves turn into joints and back", torch.allclose(move @ reach, torch.eye(6, dtype=torch.float64)[None], atol=0.05))

# --- actor
actor = r.Actor(x_dim=8)
MM, DEG = 7e-3, np.radians(6)
actor.limit.copy_(torch.tensor([MM] * 3 + [DEG] * 3)), actor.low.fill_(-3), actor.high.fill_(3)
x, state = torch.randn(5, 8), near + torch.randn(5, 16) * 0.05
plan = state[:, None] + torch.randn(5, r.H, 16) * 0.05
_, moves5, reach5 = (v.float() for v in r.geometry(state, state))
check("a new actor corrects nothing", torch.equal(actor(x, state, plan, reach5), plan))
beyond = actor.high * 2 + 0 * plan
check("a base target beyond the joint range is left alone", torch.equal(actor(x, state, beyond, reach5), beyond))
nn.init.normal_(actor.net[-1].weight, std=5)
change = actor(x, state, plan, reach5) - plan
others = [i for i in range(16) if i not in r.RIGHT]
size = actor.moves(x, state, plan)[..., :3].norm(dim=-1)
check("only the right arm changes, by at most the limit, eased in", bool((change[..., others] == 0).all())
      and float(size[:, r.RAMP - 1:].min()) > 0.9 * MM and float(size.max()) <= MM * 1.0001 and float(size[:, 0].max()) <= MM / r.RAMP * 1.0001)
change = torch.zeros(5, r.H, 16)
change[..., r.RIGHT] = torch.full((5, r.H, 6), 1e-3) @ reach5.transpose(1, 2)  # a wanted move of 1 mm and 1 mrad each way
target, size = actor.target(moves5, change)
check("a small correction by a person is asked for as it was", torch.allclose(target[:, 2:], torch.tensor(1e-3), atol=1e-4))
target, size = actor.target(moves5, change * 100)
check("a large one is cut to the limit, in its direction", torch.allclose(target[:, r.RAMP - 1:, :3].norm(dim=-1), torch.tensor(MM), atol=1e-6)
      and float(size[..., 0].min()) > 20, f"{float(size[..., 0].mean()):.0f} times the limit")


# --- the server hook, on a fake GR00T
class FakeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.vl_self_attention = nn.Identity()


class FakePolicy:
    def __init__(self, device):
        self.device = device
        self.config = types.SimpleNamespace(use_relative_actions=True)
        self._groot_model = types.SimpleNamespace(action_head=FakeHead())

    def predict_action_chunk(self, observation, **_):
        self._groot_model.action_head.vl_self_attention(torch.ones(1, 9, 5, device=self.device))
        return near.repeat(1, 16, 1) + torch.arange(16)[None, :, None] * 1e-3


def server(directory, device):
    policy = FakePolicy(device)
    return types.SimpleNamespace(
        _openarm_residual=r.Residual(directory, policy, device), _openarm_rtc_ready=True, _openarm_obs_timestep=0,
        _openarm_prev=None, _openarm_postprocessor=lambda c: c, _openarm_latencies=[], device=device, policy=policy,
        config=types.SimpleNamespace(environment_dt=1 / 30), actions_per_chunk=16, logger=logging.getLogger("test"),
        _openarm_raw_observation=dict(zip(r.MOTOR_KEYS, near.tolist())), _openarm_told={"mode": "on", "sent": None})


def trained(zero=False):
    made = r.Actor(r.VIEW + 23, view=5)  # as many inputs as the real one, for a policy with 5 features
    made.load_state_dict({k: v for k, v in actor.state_dict().items() if k in ("limit", "low", "high", "ramp")}, strict=False)
    if not zero:
        nn.init.normal_(made.net[-1].weight, std=5)
    return made


r.NEAR = t.NEAR = float(r.hands(near)[1]) + 0.01  # the made-up pose counts as "hands together"
for device in ["cpu"] + ["cuda"] * torch.cuda.is_available():  # the real server runs on the GPU
    print(f"server on {device}")
    with tempfile.TemporaryDirectory() as d:
        t.save_actor(Path(d), trained().to(device), wide.to(device), "test", "some/policy")
        s = server(d, device)
        plain = s.policy.predict_action_chunk({})
        check("off while the right gripper is open", torch.equal(
            policy_server._with_residual(s, torch.where(torch.arange(16) == r.RIGHT_GRIPPER, -1.2, plain)),
            torch.where(torch.arange(16) == r.RIGHT_GRIPPER, -1.2, plain)))
        got = policy_server._rtc_chunk(s, {})  # gripper command 0: closed
        moved = (got - plain)[0]
        check("the correction reaches the chunk that is sent", float(moved[:, r.RIGHT].abs().max()) > 1e-4
              and bool((moved[:, others] == 0).all()))
        check("rows before and after the corrected ones continue it", torch.allclose(moved[0], moved[r.DELAY], atol=1e-6)
              and torch.allclose(moved[15], moved[r.DELAY + r.H - 1], atol=1e-6))
        check("the next chunk continues the corrected one", torch.equal(s._openarm_prev["processed"], got[0]))
        s._openarm_told = {"mode": "off", "sent": None}
        check("switched off for this episode, GR00T's chunk is sent", torch.equal(policy_server._with_residual(
            s, s.policy.predict_action_chunk({})), plain))
        s._openarm_told = {"mode": "explore", "sent": near.tolist()}
        two = [policy_server._with_residual(s, s.policy.predict_action_chunk({})) for _ in range(2)]
        check("exploring, it differs a little each time", 0 < float((two[0] - two[1]).abs().max()) < 0.03,
              f"{float((two[0] - two[1]).abs().max()):.4f} rad")
        s._openarm_told = None
        try:
            policy_server._with_residual(s, s.policy.predict_action_chunk({}))
            check("a client that does not say its last command is refused", False)
        except ValueError as e:
            check("a client that does not say its last command is refused", "--num_episodes" in str(e))
        t.save_actor(Path(d), trained(zero=True), wide, "zero", "some/policy")
        s = server(d, device)
        check("an untrained residual sends exactly GR00T's chunk", torch.equal(policy_server._rtc_chunk(s, {}), plain))

# --- loading it with the policy: only for the model it was trained on
import pickle  # noqa: E402

import lerobot.async_inference.policy_server as lerobot_server  # noqa: E402


def load_policy(self, request, context):  # stands in for lerobot's: no GR00T here
    self.policy = FakePolicy("cpu")


lerobot_server.PolicyServer.SendPolicyInstructions = load_policy
policy_server._patch(lerobot_server)
with tempfile.TemporaryDirectory() as d:
    t.save_actor(Path(d), trained(zero=True), wide, "zero", "some/policy")
    policy_server._RESIDUAL.update(path=d)
    results = []
    for name in ("some/policy", "another/policy"):
        s = types.SimpleNamespace(running=True, device="cpu", logger=logging.getLogger("test"))
        request = types.SimpleNamespace(data=pickle.dumps(types.SimpleNamespace(pretrained_name_or_path=name)))
        try:
            lerobot_server.PolicyServer.SendPolicyInstructions(s, request, None)
        except ValueError as e:
            results.append(str(e))
        results.append(s._openarm_residual)
    policy_server._RESIDUAL.update(path=None)
    check("it loads with its own policy, with the exploration noise", results[0] is not None and results[0].noise == t.NOISE)
    check("it refuses another policy", results[1].endswith("trained on some/policy, not on another/policy") and results[2] is None,
          results[1])

# --- replay and learner
n = 30  # 30 cached frames, 2 ticks apart; the phase ends at tick 59
nobody = np.zeros((n, r.H), bool)
episode = {"x": np.random.randn(n, 8), "state": np.zeros((n, 16)), "base": np.zeros((n, r.H, 16)),
           "actions": np.zeros((n, r.H, 16)), "reach": reach5[:1].numpy().repeat(n, 0), "held": nobody, "teach": nobody,
           "target": np.zeros((n, r.H, 6)), "end": 59, "success": True}
data = {k: v.numpy() for k, v in t.Replay([episode], gamma=0.9, device="cpu").data.items()}
check("the reward arrives in the last chunk, discounted to its tick",
      np.allclose(data["reward"][[-1, -5, -6, -7]], [0.9**1, 0.9**9, 0, 0]) and data["discount"][-5] == 0, str(data["reward"][-6:].round(2)))
check("other chunks look one chunk ahead", np.allclose(data["next_x"][3], episode["x"][8], atol=1e-6)
      and np.isclose(data["discount"][3], 0.9**10))
failed = t.Replay([{**episode, "success": False}], 0.9, "cpu").data
check("a failed episode gives no reward", float(failed["reward"].sum()) == 0)

# A person drove ticks 30 to 45: rows of cached frame i are ticks 2i + 3 .. 2i + 12, so frames 9 to 21 hold some of them.
rows = 2 * np.arange(n)[:, None] + 3 + np.arange(r.H)
helped = {**episode, "held": (rows >= 30) & (rows <= 45)}
helped |= {"teach": helped["held"], "target": np.full((n, r.H, 6), [MM / 2, 0, 0, 0, 0, 0])}
replay = t.Replay([helped], 0.9, "cpu")
data = {k: v.numpy() for k, v in replay.data.items()}
check("what came before the first help counts as failed, the rest gets the label", bool((data["reward"][:9] == 0).all())
      and bool((data["discount"][4:9] == 0).all()) and np.isclose(data["discount"][3], 0.9**10)
      and np.allclose(data["next_x"][3], episode["x"][8], atol=1e-6) and np.isclose(data["reward"][-1], 0.9))
check("the frames with corrections are found", replay.helped.tolist() == list(range(9, 22)), str(replay.helped.tolist()))

# Faster than the paper's rates, which need thousands of iterations: the test is about the targets. Long enough to settle.
fast = "cuda" if torch.cuda.is_available() else "cpu"
learner = t.Learner(r.Actor(8), 8, settings=t.Settings(batch=64, critic_lr=1e-3, polyak=0.05), device=fast)
before = [p.clone() for p in learner.actor.parameters()]
t.learn(learner, t.Replay([episode], 0.995, fast), None, 800, train_actor=False, log=lambda *_: None)
check("warmup leaves the actor alone", all(torch.equal(a, b) for a, b in zip(before, learner.actor.parameters())))
value = learner.value(torch.as_tensor(episode["x"], dtype=torch.float32, device=fast)).cpu().numpy()
early = np.mean(0.995 ** (59 - 2 * np.arange(5)))  # the reward comes at tick 59
check("the critic learns when the reward comes", value[-5:].mean() > 0.85 and abs(value[:5].mean() - early) < 0.03,
      f"value near the end {value[-5:].mean():.2f}, at the start {value[:5].mean():.2f}, wanted {early:.2f}")

# The actor's step, on its own: only every third iteration, on the pessimistic target critics, priors never trained.
priors = [p.clone() for p in learner.priors.parameters()]
start, changed = learner.iteration, []
batch = t.Replay([episode], 0.995, fast).sample(64)
for _ in range(6):
    before = [p.clone() for p in learner.actor.parameters()]
    learner.update(batch, train_actor=True)
    changed.append(any(not torch.equal(a, b) for a, b in zip(before, learner.actor.parameters())))
check("the actor learns every third iteration", changed == [(start + i + 1) % 3 == 0 for i in range(6)], str(changed))
check("the priors stay fixed", all(torch.equal(a, b) for a, b in zip(priors, learner.priors.parameters())))
# Copying: with the brake at rest, the correction becomes what the person did, in the rows the person drove.
theirs = t.Replay([helped], 0.9, fast)
teacher = t.Learner(r.Actor(8), 8, settings=t.Settings(batch=64, copied=64, actor_lr=1e-3), device=fast)
teacher.actor.load_state_dict({k: v for k, v in actor.state_dict().items() if not k.startswith("net")}, strict=False)
before = float(t.miss(teacher.actor, theirs.data))
t.learn(teacher, t.Replay([episode], 0.995, fast), theirs, 500, train_actor=True, log=lambda *_: None)  # settled; not yet at 300
after = float(t.miss(teacher.actor, theirs.data))
check("a person's corrections are copied", np.isclose(before, 0.25, atol=1e-3) and after < 0.03, f"{before:.2f} -> {after:.3f} of the limit, squared")
nn.init.normal_(teacher.actor.net[-1].weight, std=5)
batch = {k: v[:64] for k, v in theirs.data.items()} | {"held": torch.ones(n, r.H, device=fast)}
teacher.iteration = 2
check("rows a person drove do not feed the brake", float(teacher.update(batch, True)["displacement"]) == 0)

# Can corrections be told from the inputs? Made-up episodes whose correction follows a picture number, a joint number, or nothing.
def made_up(kind, episodes=25):
    out = []
    for _ in range(episodes):
        inputs = np.random.randn(n, r.VIEW + 23)
        cause = {"picture": inputs[:, 0], "joint": inputs[:, -1], "nothing": np.full(n, np.random.randn())}[kind]
        out.append({**helped, "x": inputs, "target": np.tanh(cause)[:, None, None] * np.array([MM, 0, 0, 0, 0, 0])
                    * actor.ramp.numpy()})
    return out


judge = trained(zero=True).to(fast)
results = {kind: t.predictability(made_up(kind), judge, steps=250) for kind in ("picture", "joint", "nothing")}
check("it notices whether pictures or joints tell the correction", results["picture"][0] > 0.4 > 0.2 > results["picture"][1]
      and results["joint"][1] > 0.4 and results["nothing"][0] < 0.2 and t.predictability(made_up("joint", 4), judge) is None,
      ", ".join(f"{k} {a:.2f}, without pictures {b:.2f}" for k, (a, b) in results.items()))
nn.init.normal_(learner.actor.net[-1].weight, std=5)  # every correction at its limit, shift and turn
learner.actor.limit.copy_(actor.limit)
beta = learner.beta
one = learner.update(t.Replay([episode], 0.995, fast).sample(64), True) | learner.update(t.Replay([episode], 0.995, fast).sample(64), True) \
    | learner.update(t.Replay([episode], 0.995, fast).sample(64), True)  # the actor's turn comes every third time
share = float(actor.ramp.mean())
check("the brake counts a move at the limit as the paper's 0.3", abs(float(one["displacement"]) - 0.3 * 2**0.5 * share) < 0.02,
      f"{float(one['displacement']):.3f} for shift and turn, eased in")
t.learn(learner, t.Replay([episode], 0.995, fast), None, 240, train_actor=True, log=lambda *_: None)
check("corrections above the budget are held back harder", learner.beta > beta, f"beta {beta:.2f} -> {learner.beta:.2f}")
again = t.Learner(r.Actor(8), 8, settings=t.Settings(batch=64), device=fast)
again.load_state_dict(learner.state_dict())
check("a saved learner continues where it stopped", again.iteration == learner.iteration
      and all(torch.equal(a, b) for a, b in zip(again.q.parameters(), learner.q.parameters())))

# --- from what was recorded at the robot to what is learned
with tempfile.TemporaryDirectory() as d:
    d, frames = Path(d), np.arange(100, 100 + 2 * n, 2)
    cache = {"episode": np.repeat([0, 1, 2], n), "frame": np.tile(frames, 3), "end": np.full(3 * n, 159),
             "view": np.random.randn(3 * n, 2048), "state": np.tile(near.numpy(), (3 * n, 1)), "sent": np.tile(near.numpy(), (3 * n, 1)),
             "base": np.tile(near.numpy(), (3 * n, r.H, 1)), "actions": np.tile(near.numpy(), (3 * n, r.H, 1))}
    towards = r.geometry(near[None], near[None])[2][0] @ torch.tensor([0, 0, 0.02, 0, 0, 0], dtype=torch.float64)
    ticks = cache["frame"][:, None] + 3 + np.arange(r.H)  # the person pushed 2 cm along the left hand's z in frames 130 to 145
    pushed = (ticks >= 130) & (ticks <= 145) & (cache["episode"] == 1)[:, None]
    cache["actions"][..., r.RIGHT] += pushed[..., None] * towards.numpy()
    np.savez(d / "cache.npz", **cache, skipped=np.array([3]), task="t")
    (d / "meta").mkdir()
    (d / "meta/openarm_eval.json").write_text(json.dumps({"episodes": [
        {"episode_index": 0, "success": False}, {"episode_index": 1, "success": True, "held": [[130, 145]]},
        {"episode_index": 2, "success": None}, {"episode_index": 3, "success": False}]}))
    labels = t.outcomes("local/x", str(d), d / "cache.npz", None)
    fitted, box = t.new_actor(d / "cache.npz")
    got = t.load_episodes(d / "cache.npz", fitted, labels)
    check("labels and helped frames come from the robot's file; an episode without a label is left out",
          [(e["episode"], e["success"], int(e["held"].sum())) for e in got] == [(0, False, 0), (1, True, int(pushed.sum()))])
    e = got[1]
    want = np.where(e["held"][..., None], [0, 0, r.MAX_MM / 1e3, 0, 0, 0], 0) * fitted.ramp.numpy()
    check("the person's push comes out as the target: right rows, size and direction", np.abs(e["target"] - want).max() < 2e-4
          and abs(float(np.median(e["size"][..., 0][e["held"]])) - 20 / r.MAX_MM) < 0.1, f"off by at most {np.abs(e['target'] - want).max() * 1e3:.2f} mm")
    last = int(cache["frame"][cache["episode"] == 1].max()) + r.DELAY + r.H - 1  # the last frame that anything is learned from
    def flat_after_help(first):
        run = next(e for e in t.load_episodes(d / "cache.npz", fitted, {1: {"success": True, "held": [[first, first + 20]]}}))
        return not run["held"].any(), t.Replay([run], 0.9, "cpu").data["reward"].max().item() > 0
    check("flat only because a person helped after the hands had parted: GR00T's try before it failed", flat_after_help(last + 1) == (True, False))
    check("help that ended before the insertion began leaves its result alone",
          flat_after_help(int(cache["frame"][cache["episode"] == 1].min()) - 40) == (True, True))
    check("labels by hand for a dataset without them", t.outcomes("local/x", None, d / "cache.npz", "1,3")[3]["success"]
          and not t.outcomes("local/x", None, d / "cache.npz", "")[1]["success"])

# --- choosing the GR00T: each has its own correction, a new one is prepared from its own training dataset
with tempfile.TemporaryDirectory() as d:
    d, prepared = Path(d), []

    def prepare(directory, policy, demos):  # stands in for residual_train.py
        prepared.append((directory.name, policy, demos))
        directory.mkdir(exist_ok=True)
        torch.save({"run": {"policy": policy.partition("=")[2], "demos": demos.partition("=")[2], "robot": []}}, directory / "learner.pt")
        return True

    def model(name, **config):
        (d / name).mkdir()
        (d / name / "config.json").write_text(json.dumps(config))
        return str(d / name)

    def refused(*asked):
        try:
            residual_run.saved_run(*asked)
        except SystemExit as e:
            return str(e)
        return ""

    original, residual_run.learn = residual_run.learn, prepare
    one, two = (model(name, type="groot", use_relative_actions=True) for name in ("one", "two"))
    (d / "one/train_config.json").write_text(json.dumps({"dataset": {"repo_id": "me/demos"}}))
    first = residual_run.saved_run(d / "a", one)
    residual_run.saved_run(d / "a", one)
    residual_run.saved_run(d / "a")
    check("a new GR00T is prepared once, from the dataset it was trained on",
          first["policy"] == one and prepared == [("a", f"--policy={one}", "--demos=me/demos")], str(prepared))
    check("another GR00T cannot use its correction", "belongs to" in refused(d / "a", two) and len(prepared) == 1)
    check("a GR00T that does not name its dataset asks for it", "--demos" in refused(d / "b", two)
          and residual_run.saved_run(d / "b", two, "me/other")["demos"] == "me/other")
    check("only GR00T with relative actions, and a new folder needs a model",
          "relative actions" in refused(d / "c", model("pi", type="pi05")) and "--policy" in refused(d / "c") and len(prepared) == 2)
    kept, moved = ("cache/me--demos.npz", "warmup.log"), ("cache/local--eval_round01.npz", "rounds/eval_round01/x", "actor.pt", "actor_002_episodes.pt")
    for name in kept + moved:
        (d / "a" / name).parent.mkdir(parents=True, exist_ok=True)
        (d / "a" / name).write_text(name)
    old = residual_run.set_aside(d / "a")
    check("starting over moves all that came from the robot away and deletes nothing", all((d / "a" / n).exists() for n in kept)
          and not any((d / "a" / n).exists() for n in (*moved, "learner.pt")) and all((old / n).read_text() == n for n in moved)
          and (old / "learner.pt").exists())
    check("then the same GR00T is prepared anew", residual_run.saved_run(d / "a", one, "me/demos")["robot"] == [] and len(prepared) == 3)
    residual_run.learn = original

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
raise SystemExit(bool(FAILS))
