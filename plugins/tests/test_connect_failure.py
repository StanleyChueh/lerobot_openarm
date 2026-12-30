"""A robot start that fails must leave nothing open. No hardware, no CAN traffic (the CAN library is mocked).

    env -u PYTHONPATH LD_LIBRARY_PATH=/usr/local/cuda/lib64 python plugins/tests/test_connect_failure.py
"""

import sys
from unittest import mock

import lerobot_robot_openarm_umeow  # noqa: F401  (adds the repo root to sys.path)
import robots.umeow_openarm_follower.openarm_follower as fol
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot_robot_openarm_umeow import OpenArmUmeow, OpenArmUmeowConfig
from lerobot_robot_openarm_umeow import openarm_umeow as wrapper

fol.oa.OpenArm = mock.MagicMock()
Follower = fol.OpenArmFollower
Follower._ENABLE_SETTLE_S = 0.0
Follower._tx_packets = lambda self, port: 0
FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def start(links=None, silent=(), second_camera=None):
    """Try to connect; returns the error, the two cameras, the CAN taps, the disable calls and the panel mock."""
    robot = OpenArmUmeow(OpenArmUmeowConfig(start_pose="none", return_to_rest=False))
    cams = [mock.MagicMock(), mock.MagicMock()]
    cams[1].connect.side_effect = second_camera
    robot.cameras = {"a": cams[0], "b": cams[1]}
    taps, error = [], None
    with mock.patch.object(Follower, "_check_can_links", side_effect=links), \
            mock.patch.object(Follower, "_silent_channels", return_value=list(silent)), \
            mock.patch.object(Follower, "_disable_arms", return_value=[]) as disable, \
            mock.patch.object(Follower, "_report_disable_failures"), \
            mock.patch.object(fol, "CanFeedbackMonitor", side_effect=lambda *a, **k: taps.append(mock.MagicMock()) or taps[-1]), \
            mock.patch.object(wrapper, "BOARD") as board:
        try:
            robot.connect()
        except BaseException as e:
            error = e
    return robot, error, cams, taps, disable, board


boom = DeviceNotConnectedError("link down")
robot, error, cams, taps, disable, board = start(links=boom)
check("dead CAN link: the original error comes out", error is boom, repr(error))
check("dead CAN link: no camera was opened", not cams[0].connect.called)
check("dead CAN link: panel stopped, not connected", board.stop.called and not robot.is_connected)

boom = RuntimeError("camera b busy")
robot, error, cams, taps, disable, board = start(second_camera=boom)
check("second camera fails: the original error comes out", error is boom, repr(error))
check("second camera fails: only the first is closed", cams[0].disconnect.called and not cams[1].disconnect.called)
check("second camera fails: motors never enabled", not robot.right_arm.enable_all.called and not taps)

fol.oa.OpenArm = mock.MagicMock()
robot, error, cams, taps, disable, board = start(silent=["RJ7"])
check("silent motor: refuses to run", isinstance(error, DeviceNotConnectedError), type(error).__name__)
check("silent motor: arms disabled", disable.called)
check("silent motor: both cameras closed", all(c.disconnect.called for c in cams))
check("silent motor: both CAN taps closed", len(taps) == 2 and all(t.close.called for t in taps))
check("silent motor: panel stopped, not connected", board.stop.called and not robot.is_connected)

print(f"{len(FAILS)} failed")
sys.exit(bool(FAILS))
