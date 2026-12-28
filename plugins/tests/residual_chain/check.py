"""Is what was recorded and learned what the stand-in person did? With pinocchio, not our own geometry. check.py <plan> <residual dir> <out>"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
import torch

from lerobot_robot_openarm_umeow import residual as r
from lerobot_robot_openarm_umeow import residual_train as t
from lerobot_robot_openarm_umeow.common import DEFAULT_URDF
from lerobot_teleoperator_openarm_quest.quest_input import mapped_controller_poses, reference_pose

plan, folder, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
seen, fails = (out / f"{plan}.log").read_text(errors="replace"), []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    fails.extend([] if ok else [name])


model = pin.buildModelFromUrdf(DEFAULT_URDF)
data = model.createData()


def hand(joints, side):
    q = pin.neutral(model)
    for name, places in (("left", r.LEFT), ("right", r.RIGHT)):
        for n, i in enumerate(places):
            q[model.joints[model.getJointId(f"openarm_{name}_joint{n + 1}")].idx_q] = joints[i]
    pin.framesForwardKinematics(model, data, q)
    return data.oMf[model.getFrameId(f"openarm_{side}_hand_tcp")].copy()


def asked(place):
    """The hand's way for a controller moved by `place` (headset axes), mm."""
    msg = [{"rc": dict(zip(("x", "y", "z", "qx", "qy", "qz", "qw"), (*p, 0, 0, 0, 1))),
            "rf": {"x": 0.1, "y": 0.2, "z": 0.3, "qx": 0, "qy": 0.0998334, "qz": 0, "qw": 0.9950042}} for p in ((0, 0, 0), place)]
    a, b = (np.asarray(mapped_controller_poses(m, reference_pose(m))[0][:3]) for m in msg)
    return 0.5 * (b - a) * 1e3


def frames(root):
    return pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))]).sort_values("index")


sent = np.load(max(out.glob("sent_*.npy"), key=lambda f: f.stat().st_mtime))[:, 1:]
server = (folder / "server.log").read_text()

if plan == "trial":
    others = [i for i in range(16) if i not in r.RIGHT]
    ticks = int(np.argmax(np.abs(sent[:, others] - sent[0, others]).max(1) > 0))  # from here on the robot takes both arms back to rest
    moved = (hand(sent[ticks - 1], "right").translation - hand(sent[0], "right").translation) * 1e3
    check("the hand went where the controller went, half as far, and stayed there", np.abs(moved - asked((0.012, 0, 0))).max() < 0.2,
          f"{moved.round(2)} mm, wanted {asked((0.012, 0, 0)).round(2)}")
    check("nothing else moved until Ctrl-C", ticks > 4 * 28, f"{ticks} commands")
    check("Ctrl-C ended it cleanly", "Traceback" not in seen)

elif plan == "round":
    root = max((folder / "rounds").glob("eval_round*"))
    name, table, episodes = f"local/{root.name}", frames(root), json.loads((root / "meta/openarm_eval.json").read_text())["episodes"]
    check("three runs with the labels that were pressed; the 1 pressed just after the second one's start corrects the first",
          [(e["label"], e["success"]) for e in episodes] == [("flat in the slot", True), ("in the slot, not flat", False), ("never in the slot", False)]
          and "the last episode, corrected to 1" in seen, str([e["label"] for e in episodes]))
    check("the person is seen in the first two, one stretch each", [len(e["held"]) for e in episodes] == [1, 1, 0])
    check("a frame per executed action", all((table.episode_index == e["episode_index"]).sum() == e["actions"] for e in episodes))
    # The second run: no packets from 0.4 s into the 1 s move on, for 0.6 s; what the controller did in between is left out on purpose.
    for e, wanted, off in ((episodes[0], asked((0.012, 0, 0)), 0.2), (episodes[1], 0.4 * asked((0, 0, 0.016)), 0.8)):
        told, (first, last) = np.stack(table[table.episode_index == e["episode_index"]]["action"]), e["held"][0]
        moved = (hand(told[last], "right").translation - hand(told[first - 10], "right").translation) * 1e3  # standing still, before it moves
        check(f"run {e['episode_index'] + 1}: the recorded command moved the hand as the controller, half as far", np.abs(moved - wanted).max() < off,
              f"{moved.round(2)} mm, wanted {wanted.round(2)}, frames {first} to {last}")
    k, missing = 0, 0
    for a in np.stack(table["action"]):  # the left arm may differ: the robot's own speed limit cuts its jumps between two chunks
        hit = np.flatnonzero(np.abs(sent[k:k + 300, r.RIGHT] - a[r.RIGHT]).max(1) < 1e-4)
        missing, k = missing + (not len(hit)), k + (int(hit[0]) + 1 if len(hit) else 0)
    check("the right arm received every recorded command, in this order", missing <= len(table) // 100, f"{missing} of {len(table)} not")
    cache = np.load(folder / f"cache/{name.replace('/', '--')}.npz")
    actor, _ = t.new_actor(next((folder / "cache").glob("ethanCSL--openarm*.npz")))
    labels = {e["episode_index"]: {"success": e["success"], "held": e["held"]} for e in episodes}
    loaded, worst, sizes, same = t.load_episodes(folder / f"cache/{name.replace('/', '--')}.npz", actor, labels), 0.0, [], True
    for e in loaded:
        state, base, done = (cache[key][cache["episode"] == e["episode"]] for key in ("state", "base", "actions"))
        ticks = cache["frame"][cache["episode"] == e["episode"]][:, None] + r.DELAY + np.arange(r.H)
        same &= bool((e["held"] == np.any([(ticks >= a) & (ticks <= b) for a, b in labels[e["episode"]]["held"]] or [0 * ticks > 1], 0)).all())
        for n, row in np.argwhere(e["teach"]):
            alone = np.where(np.isin(np.arange(16), r.RIGHT), base[n, row], done[n, row])
            way = hand(state[n], "left").rotation.T @ (hand(done[n, row], "right").translation - hand(alone, "right").translation) * 1e3
            limit = 15.0 * min(1, (row + 1) / 6)
            worst = max(worst, np.abs(way * min(1, limit / max(np.linalg.norm(way), 1e-9)) - e["target"][n][row, :3] * 1e3).max())
            sizes.append(np.linalg.norm(way))
    check("all three runs reach the training, with exactly the held rows as the person's", len(loaded) == 3 and same)
    check("the training target is what the person did instead of GR00T's plan, seen from the left hand, cut to the limit", worst < 0.6,
          f"off by at most {worst:.2f} mm in {len(sizes)} rows; corrections of median {np.median(sizes):.1f}, largest {max(sizes):.1f} mm")
    saved = torch.load(folder / "learner.pt", weights_only=True, map_location="cpu")
    actors = [torch.load(folder / f"actor_{n:03d}_episodes.pt", weights_only=True, map_location="cpu")["actor"]["net.9.weight"] for n in (0, 3)]
    check("the round is learned: noted in learner.pt, and the correction is not zero any more", saved["run"]["robot"][-1]["dataset"] == name
          and float(actors[0].abs().max()) == 0 < float(actors[1].abs().max()), str(saved["numbers"]))
    check("the server added the correction with its noise at the insertion", len(re.findall(r"Residual @ timestep \d+: [\d.]+ mm", server)) > 20)

else:
    root = max((folder / "compare").glob("eval_after_*/"))
    episodes = json.loads((root / "meta/openarm_eval.json").read_text())["episodes"]
    if plan == "compare_stopped":
        check("stopped with q after two runs, the changed label counts, nothing is shown yet", "2 of 4 runs done" in seen
              and [e["label"] for e in episodes] == ["flat in the slot", "never in the slot"] and "with the correction" not in seen)
    else:
        modes = [e["mode"] for e in episodes]
        check("it went on to four runs, one of each kind in every pair, and nobody helped", len(modes) == 4 and not any(e["held"] for e in episodes)
              and {*modes[:2]} == {*modes[2:]} == {"on", "off"}, str(modes))
        check("then the table and the chart are there", "with the correction" in seen and root.with_suffix(".png").exists())
    ours = [line for line in seen.split("Comparison eval")[0].splitlines() if "svt" not in line.lower()]  # not the video encoder's "BRC mode"
    check("which kind it is stays hidden while it runs", not re.search(r"\b(mode|correction (on|off))\b", "\n".join(ours)))
print("all passed" if not fails else f"{len(fails)} FAILED")
raise SystemExit(bool(fails))
