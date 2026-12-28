"""The real battery GR00T with --residual on recorded observations, before any robot run. No robot, no CAN.

    server_check.py [DIR]

A zero correction is identical to GR00T alone, live features and plans equal the stored ones, the limits hold with a wild network,
size of the exploration noise, time, memory. DIR is the residual (default outputs/residual/battery; its demos and recorded runs must
be cached). About 90 s; needs 20 GB of free RAM (run in a 12 GB unit) and 7 GB of GPU memory. The server as a program of its own,
with the real robot client: plugins/tests/residual_chain.
"""
import logging
import sys
import time
from pathlib import Path

import numpy as np
import state_gain as g
import torch

from lerobot_robot_openarm_umeow import policy_server
from lerobot_robot_openarm_umeow import residual as r

ROOT = Path(__file__).parents[2]
DIR = Path((sys.argv[1:] or [ROOT / "outputs/residual/battery"])[0])


def recorded(n):
    """n frames of the demos and n of the recorded runs: observation, index (the seed of its stored plan), the stored features
    and plan, the command that stood when it was read."""
    out = []
    for repo in (g.DEMO, g.EVAL):
        cache, data = np.load(DIR / "cache" / (repo.replace("/", "--") + ".npz")), g.dataset(repo)
        for k in np.linspace(0, len(cache["episode"]) - 1, n).round().astype(int):
            episode, frame = int(cache["episode"][k]), int(cache["frame"][k])
            index = int(data.meta.episodes[episode]["dataset_from_index"]) + frame
            item = data[index]
            assert (int(item["episode_index"]), int(item["frame_index"])) == (episode, frame)
            raw = {key.removeprefix("observation.images."): item[key].permute(1, 2, 0).numpy() for key in data.meta.camera_keys}
            raw |= {"task": item["task"], **dict(zip(r.MOTOR_KEYS, item["observation.state"].tolist()))}
            out.append((raw, index, cache["view"][k], cache["base"][k], cache["sent"][k].tolist()))
    return out


def largest_shift(a, b):
    """mm between the right-hand positions of two chunks."""
    a, b = (r.RIGHT_HAND(v.double()[:, r.RIGHT])[:, :3, 3] for v in (a, b))
    return float((a - b).norm(dim=1).max()) * 1e3


def main():
    import lerobot.async_inference.policy_server as lerobot_server
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.helpers import TimedObservation

    policy_server._RTC.update(enabled=True)
    policy_server._patch(lerobot_server)
    server = lerobot_server.PolicyServer(PolicyServerConfig(host="127.0.0.1", port=8099, fps=30))
    server.logger.setLevel(logging.WARNING)
    server.policy, server.preprocessor, server.postprocessor = g.load_model()
    server.device, server.actions_per_chunk, server.policy_type = "cuda", 16, "groot"
    server.lerobot_features = g.dataset(g.DEMO).features
    frames, ms = recorded(14), []

    def run(mode="on"):
        chunks = []
        for raw, seed, _, _, sent in frames:
            server._reset_server()
            server.shutdown_event.clear()
            torch.manual_seed(seed)
            observation = TimedObservation(timestamp=0.0, timestep=5, observation=raw)
            observation._openarm = {"mode": mode, "held": False, "sent": sent}
            start = time.perf_counter()
            actions = server._predict_action_chunk(observation)
            chunks.append(torch.stack([a.get_action() for a in actions]).cpu())
            ms.append(1e3 * (time.perf_counter() - start))
        return chunks

    alone, again = run(), run()
    before = np.median(ms[len(frames):])  # the first pass compiles and warms up
    print("the same seed twice gives the same chunk:", all(map(torch.equal, alone, again)))
    server._openarm_residual = residual = r.Residual(DIR, server.policy, "cuda")
    notes, seen, call, take = [], [], r.Residual.__call__, r.Features.take
    r.Residual.__call__ = lambda self, *a: (out := call(self, *a), notes.append(out[1]))[0]
    r.Features.take = lambda self: (x := take(self), seen.append(x[0].cpu().numpy()))[0]
    print(f"residual: {residual.about}")
    torch.nn.init.zeros_(residual.actor.net[-1].weight), torch.nn.init.zeros_(residual.actor.net[-1].bias)
    zero = run()
    on = [n != "off" for n in notes]
    print(f"zero correction identical to GR00T alone: {all(map(torch.equal, alone, zero))} (on in {sum(on)} of {len(on)})")
    print("live features equal the stored ones, largest difference:", max(np.abs(a - f[2]).max() for a, f in zip(seen, frames)))
    print("live plans equal the stored ones, largest difference in rad:",
          max(np.abs(a.numpy()[r.DELAY:r.DELAY + r.H] - f[3]).max() for a, f in zip(alone, frames)))
    noise = [largest_shift(a, b) for a, b, o in zip(alone, run("explore"), on) if o]
    print(f"exploration noise alone: median {np.median(noise):.2f} mm at the hand, largest {max(noise):.2f}")
    torch.manual_seed(0), torch.nn.init.normal_(residual.actor.net[-1].weight, std=2)
    print("switched off, a wild network changes nothing:", all(map(torch.equal, alone, run("off"))))
    notes.clear(), ms.clear()
    wild, others = run(), [i for i in range(16) if i not in r.RIGHT]
    print(f"wild network: largest shift {max(map(largest_shift, alone, wild)):.2f} mm; dropped in {sum('dropped' in n for n in notes)};"
          f" the 9 other joints change by {max(float((a - b)[:, others].abs().max()) for a, b in zip(alone, wild))}")
    print(f"{before:.0f} ms per chunk for GR00T alone, {np.median(ms):.0f} with the residual; peak GPU memory {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
