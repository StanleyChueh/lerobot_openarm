"""Does the correction pile up from chunk to chunk? The real GR00T with RTC, one recorded observation of the insertion held still.

    pileup_check.py [DIR]          about a minute; needs 20 GB of free RAM (run in a 12 GB unit) and 7 GB of GPU memory

RTC pulls each new chunk to the rest of the one before, which had the correction in it, and the correction is added again. The hand is
blocked (the measured joints never change) and the network always answers with its largest shift (7 mm then, 15 mm since 2026-12-28) in one direction. Printed: how
far the rows the robot executes are from GR00T alone in that direction, mm.

RESULT (2026-12-24, 3 moments x 2 directions, 40 chunks): it does not pile up. From the first chunk to the last the same 2.3 mm in the
first row, 5.5 mm on average, 7.0 mm at most. lerobot switches RTC's pull off for GR00T with relative actions, so nothing carries over.
"""
import logging
import sys

import numpy as np
import torch
import server_check as s

from lerobot_robot_openarm_umeow import policy_server
from lerobot_robot_openarm_umeow import residual as r

EVERY = 5  # ticks between chunks


def main():
    import lerobot.async_inference.policy_server as lerobot_server
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.helpers import TimedObservation

    policy_server._RTC.update(enabled=True, execution_horizon=8, max_guidance_weight=10.0, prefix_attention_schedule="EXP")
    policy_server._patch(lerobot_server)
    server = lerobot_server.PolicyServer(PolicyServerConfig(host="127.0.0.1", port=8099, fps=30))
    server.logger.setLevel(logging.WARNING)
    server.policy, server.preprocessor, server.postprocessor = s.g.load_model()
    server.device, server.actions_per_chunk, server.policy_type = "cuda", 16, "groot"
    server.lerobot_features = s.g.dataset(s.g.DEMO).features
    server._openarm_residual = residual = r.Residual(s.DIR, server.policy, "cuda")
    residual.box = torch.tensor([[-9.0] * 3, [9.0] * 3], dtype=torch.float64)  # the edge of the demonstrated space would hide it
    actor = residual.actor
    torch.nn.init.zeros_(actor.net[-1].weight)
    frames = [f for f in s.recorded(6) if float(r.hands(torch.tensor([f[0][k] for k in r.MOTOR_KEYS]))[1]) < 0.08][:4]

    def chunks(frame, direction, count=40):
        raw, seed, _, _, sent = frame
        with torch.no_grad():
            actor.net[-1].bias.copy_((5.0 * torch.tensor([*direction, 0, 0, 0.0])).repeat(r.H))
        server._reset_server()
        server.shutdown_event.clear()
        out = []
        for i in range(count):
            torch.manual_seed(seed + i)
            server._openarm_latencies = [0.11] * 3  # as in the recorded runs
            observation = TimedObservation(timestamp=0.0, timestep=EVERY * i, observation=raw)
            observation._openarm = {"mode": "on" if any(direction) else "off", "held": False, "sent": sent}
            chunk = torch.stack([a.get_action() for a in server._predict_action_chunk(observation)]).double().cpu()
            out.append(r.RIGHT_HAND(chunk[r.DELAY:r.DELAY + EVERY, r.RIGHT])[:, :3, 3])  # the rows executed before the next one comes
        state = torch.tensor([raw[k] for k in r.MOTOR_KEYS])
        return torch.stack(out), r.LEFT_HAND(state[r.LEFT])[:3, :3]

    np.set_printoptions(precision=1, suppress=True, linewidth=170)
    for n, frame in enumerate(frames):
        for direction in ((0, 0, 1), (0, 1, 0)):
            (alone, left), (with_it, _) = chunks(frame, (0, 0, 0)), chunks(frame, direction)
            ahead = ((with_it - alone) @ left)[..., direction.index(1)].numpy() * 1e3
            print(f"frame {n}, direction {direction}: first row, chunks 1 2 3 5 10 20 40: {ahead[[0, 1, 2, 4, 9, 19, 39], 0]}"
                  f" | average of the {EVERY} rows: {ahead.mean(1)[[0, 1, 2, 4, 9, 19, 39]]} | largest {ahead.max():.1f}", flush=True)


if __name__ == "__main__":
    main()
