"""A stand-in for the arms: the joints follow the command with a lag and stay behind it by the recorded run's standing offset
(gravity, friction; GR00T has learned to command that much ahead), the cameras replay the recorded battery run."""
import atexit
import os
import socket
import time
from unittest import mock

import numpy as np

assert not [n for _, n in socket.if_nameindex() if n.startswith("can")], "the robot's bus is visible: not a rehearsal"
import lerobot_robot_openarm_umeow  # noqa: E402, F401  (adds the repo root to sys.path)
import robots.umeow_openarm_follower.openarm_follower as fol  # noqa: E402
from lerobot_robot_openarm_umeow.common import MOTOR_KEYS  # noqa: E402

OUT = os.environ["REHEARSAL_OUT"]
IMAGES, START = np.load(OUT + "/images.npy", mmap_mode="r"), np.load(OUT + "/start.npz")
fol.oa.OpenArm = mock.MagicMock()
GRIPPERS = np.array([k.endswith("J8.pos") for k in MOTOR_KEYS])
home = START["state"][0].astype(float)
behind = np.median(START["action"] - START["state"], axis=0)
arm = {"q": home.copy(), "ticks": 0}
log = []


def observe(self):
    out = dict(zip(MOTOR_KEYS, arm["q"].tolist()))
    if self.cameras:
        out |= {name: np.array(image) for name, image in zip(START["names"].tolist(), IMAGES[min(arm["ticks"] // 3, len(IMAGES) - 1)])}
    time.sleep(0.008)
    return out


def send(self, action, vel):
    told = np.array([float(action[k]) for k in MOTOR_KEYS])
    log.append([time.perf_counter(), *told])
    arm["q"] += np.where(GRIPPERS, 0.0, 0.5) * (told - behind - arm["q"])  # the fingers hold the battery and the charger: they stay
    arm["ticks"] += 1
    if np.abs(told - home)[~GRIPPERS].max() < 0.005:  # sent back to the start: the next episode begins as the first
        arm.update(q=home.copy(), ticks=0)
    return action


fol.OpenArmFollower.connect = lambda self, calibrate=False: setattr(self, "_is_connected", True)
fol.OpenArmFollower.disconnect = lambda self: setattr(self, "_is_connected", False)
fol.OpenArmFollower.get_observation = observe
fol.OpenArmFollower.send_action = send
atexit.register(lambda: np.save(f"{OUT}/sent_{int(time.time())}.npy", np.array(log)))
