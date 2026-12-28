"""In the programs that drive the arms, and only there, the follower's motor and camera layer is a stand-in. The rest is the real program."""
import sys

if {"lerobot_robot_openarm_umeow.robot_client", "lerobot_robot_openarm_umeow.takeover"} & set(sys.orig_argv):
    import fake_follower  # noqa: F401
