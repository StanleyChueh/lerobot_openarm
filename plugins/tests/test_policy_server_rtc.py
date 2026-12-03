"""policy_server.py --rtc_mode=trained: the delay is capped by the checkpoint and the queue, and a GR00T pipeline
re-encodes the unexecuted tail through its pack step. Fake server and policy, no GPU, no robot.

    env -u PYTHONPATH python plugins/tests/test_policy_server_rtc.py
"""
import logging
import sys
import types

import torch

from lerobot_robot_openarm_umeow import policy_server

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


class FakePolicy:
    def __init__(self, max_delay):
        self.config = types.SimpleNamespace(rtc_training_max_delay=max_delay, use_relative_actions=True)
        self.calls = []

    def predict_action_chunk(self, observation, inference_delay, prev_chunk_left_over):
        self.calls.append((inference_delay, prev_chunk_left_over))
        return torch.zeros(1, 16, 3)


class FakeEncoder:
    def __init__(self):
        self.seen = None

    def encode_rtc_prefix(self, prev_actions_absolute, relative_step=None):
        self.seen = prev_actions_absolute
        return prev_actions_absolute * 10  # marks the re-encoded tail


def fake_server(max_delay, latency_s, tail_rows):
    chunk = torch.arange(16 * 3, dtype=torch.float32).view(16, 3)
    return types.SimpleNamespace(
        _openarm_rtc_ready=True,
        _openarm_obs_timestep=16 - tail_rows,  # row t_obs (already sent) onward: the new chunk's rows 0..
        _openarm_prev={"start": 0, "original": chunk, "processed": chunk + 0.5},
        _openarm_prefix_encoder=FakeEncoder(),
        _openarm_relative=None,
        _openarm_latencies=[latency_s],
        _openarm_postprocessor=lambda c: c,
        device="cpu",
        config=types.SimpleNamespace(environment_dt=1 / 30),
        policy=FakePolicy(max_delay),
        actions_per_chunk=16,
        logger=logging.getLogger("test"),
    )


policy_server._RTC.update(enabled=True, mode="trained", execution_horizon=8)

# 0.3 s at 30 fps = 9 steps, but the checkpoint learned at most 6.
server = fake_server(max_delay=6, latency_s=0.3, tail_rows=10)
policy_server._rtc_chunk(server, observation={})
delay, prefix = server.policy.calls[-1]
check("delay capped by rtc_training_max_delay", delay == 6, f"delay={delay}")
check("pack step re-encodes the absolute unexecuted tail",
      torch.equal(server._openarm_prefix_encoder.seen, torch.arange(16 * 3, dtype=torch.float32).view(16, 3)[-10:] + 0.5))
check("prefix is the re-encoded tail, trimmed to the horizon",
      prefix.shape == (8, 3) and torch.equal(prefix, server._openarm_prefix_encoder.seen[:8] * 10))

# The new chunk's row j is timestep t_obs + j: it must be held to the old row of that same timestep.
check("prefix row 0 is the old row for timestep t_obs", torch.equal(
    server._openarm_prefix_encoder.seen[0], torch.arange(16 * 3, dtype=torch.float32).view(16, 3)[16 - 10] + 0.5))

# 0.05 s = 2 steps run during inference, plus row 0 already sent: 3 rows are committed.
server = fake_server(max_delay=6, latency_s=0.05, tail_rows=10)
policy_server._rtc_chunk(server, observation={})
check("delay counts the already-sent row 0", server.policy.calls[-1][0] == 3, f"delay={server.policy.calls[-1][0]}")

# Only 3 actions left in the queue: the prefix cannot be longer than what will still be executed.
server = fake_server(max_delay=6, latency_s=0.3, tail_rows=3)
policy_server._rtc_chunk(server, observation={})
check("delay capped by the remaining tail", server.policy.calls[-1][0] == 3, f"delay={server.policy.calls[-1][0]}")

sys.exit(1 if FAILS else 0)
