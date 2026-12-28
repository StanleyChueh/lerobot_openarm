"""Runs the real command in a terminal of its own, plays the Quest and the person at the keys. drive.py <plan> <residual dir> <out>"""
import json
import os
import pty
import re
import select
import socket
import subprocess
import sys
import threading
import time

plan, folder, out = sys.argv[1:]
assert [n for _, n in socket.if_nameindex()] == ["lo"], "run me in a network space of my own"
# Per run: (seconds after its start, what). Places in the headset's axes, m; the hand should move half as far.
RUNS = {
    "round": [
        [(2.0, "grip"), (2.5, "move", 1.0, (0.012, 0.0, 0.0)), (4.5, "release"), (6.0, "button", "b")],
        [(1.0, "key", "1"), (2.0, "grip"), (2.5, "move", 1.0, (0.0, 0.0, 0.016)), (2.9, "gap", 0.6), (5.0, "release"), (6.5, "button", "b")],
        [(5.0, "key", "3")]],
    "compare_stopped": [[(4.0, "key", "1")], [(4.0, "key", "2"), (4.6, "key", "3"), (7.0, "key", "q")]],
    "compare": [[(4.0, "key", "1")], [(4.0, "key", "3")]],
    "trial": [[(1.0, "grip"), (1.5, "move", 1.0, (0.012, 0.0, 0.0)), (3.5, "release"), (4.5, "key", "\x03")]],
}[plan]
robot = ["--robot.type=openarm_umeow", "--robot.right_port=can0", "--robot.left_port=can1", "--robot.start_pose=none"]
camera = "{type: opencv, index_or_path: %d, width: 640, height: 480, fps: 30}"
cameras = "--robot.cameras={body_cam: " + camera % 90 + ", wrist_cam: " + camera % 91 + ", right_wrist_cam: " + camera % 92 + "}"
what = {"round": ["--episodes=3"], "compare_stopped": ["--compare=4"], "compare": ["--compare=4"]}
module = "residual_run" if plan in what else "takeover"
command = [sys.executable, "-u", "-W", "ignore", "-m", f"lerobot_robot_openarm_umeow.{module}", *robot,
           *([f"--dir={folder}", "--policy=ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02", *what[plan], cameras, "--display_data=false", "--reset_time_s=1"] if plan in what else [])]
master, slave = pty.openpty()
# The pseudo-terminal is the program's own (start_new_session + controlling terminal), so Ctrl-C typed into it is a real Ctrl-C.
program = subprocess.Popen(command, stdin=slave, stdout=slave, stderr=slave, env=os.environ | {"OPENARM_EVAL_LOG_DIR": out + "/eval_logs"},
                           preexec_fn=lambda: (os.setsid(), __import__("fcntl").ioctl(0, __import__("termios").TIOCSCTTY, 0)))
os.close(slave)
quest = {"grip": 0.0, "place": [0.0, 0.0, 0.0], "a": 0, "b": 0, "x": 0, "gap": 0.0}


def headset():
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    while program.poll() is None:
        if (now := time.perf_counter()) > quest["gap"]:
            x, y, z = quest["place"]
            udp.sendto(json.dumps({"rc": {"x": x, "y": y, "z": z, "qx": 0, "qy": 0, "qz": 0, "qw": 1}, "rg": quest["grip"], "t": now, "rf": {
                "x": 0.1, "y": 0.2, "z": 0.3, "qx": 0, "qy": 0.0998334, "qz": 0, "qw": 0.9950042}, **{b: quest[b] for b in "abx"}}).encode(),
                ("127.0.0.1", 5006))
        time.sleep(1 / 72)


def person(number):
    begin = time.perf_counter()
    for after, kind, *how in RUNS[number] if number < len(RUNS) else [(4.0, "key", "2")]:
        time.sleep(max(0.0, begin + after - time.perf_counter()))
        if kind in ("grip", "release"):
            quest["grip"] = float(kind == "grip")
        elif kind == "gap":
            quest["gap"] = time.perf_counter() + how[0]
        elif kind == "key":
            os.write(master, how[0].encode())
        elif kind == "button":
            quest[how[0]] = 1
            threading.Timer(0.2, quest.__setitem__, (how[0], 0)).start()
        elif kind == "move":
            def move(seconds=how[0], shift=how[1], start=list(quest["place"]), t0=time.perf_counter()):
                share = 0.0
                while share < 1:
                    share = min(1.0, (time.perf_counter() - t0) / seconds)
                    quest["place"] = [a + share * b for a, b in zip(start, shift)]
                    time.sleep(0.005)
            threading.Thread(target=move, daemon=True).start()


threading.Thread(target=headset, daemon=True).start()
started, rest, began = 0, b"", time.perf_counter()
with open(f"{out}/{plan}.log", "wb") as seen:
    while True:
        if select.select([master], [], [], 0.2)[0]:
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            seen.write(data), seen.flush()
            *lines, rest = (rest + data).split(b"\n")
            for line in lines:
                if re.search(rb"episode \d+/\d+: the policy drives|the arms stand still", line):
                    threading.Thread(target=person, args=(started,), daemon=True).start()
                    started += 1
        elif program.poll() is not None:
            break
print(f"exit code {program.wait()} after {time.perf_counter() - began:.0f} s, {out}/{plan}.log")
raise SystemExit(program.returncode)
