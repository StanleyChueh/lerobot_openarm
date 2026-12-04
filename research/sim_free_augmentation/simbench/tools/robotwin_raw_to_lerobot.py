"""RoboTwin 2.0 raw episodes (dataset/<task>/<robot>_clean_50.zip, extracted: data/episode<i>.hdf5 + instructions/) ->
LeRobot dataset, same conventions as lerobot/robotwin_unified (the Aloha source data of S1-R12):
  observation.state[t] = joint_action/vector[t], action[t] = vector[t+1] (last frame: vector[T-1]); state[t+1] == action[t];
  vector = [left arm joints, left gripper, right arm joints, right gripper]; 30 fps (the unified dataset's label for the
  same RoboTwin recording); head_camera -> cam_high, left_camera -> cam_left_wrist, right_camera -> cam_right_wrist;
  task = the episode's first "seen" instruction. Only recorded robot data and RGB; camera parameters are not exported.
  R17 v3.6: with EEF=1 also observation.eef_pose[t] = raw endpose (MEASURED tool pose, [left xyz, quat wxyz, right xyz,
  quat wxyz], simulator world frame; joint_action is the COMMAND, which the simulated arm can lag by cm).
Usage: [EEF=1] robotwin_raw_to_lerobot.py RAW_DIR OUT_ROOT REPO_ID ROBOT_TYPE [N_EPISODES=10] [FIRST_EPISODE=0]"""
import json, sys
from pathlib import Path

import cv2, h5py, numpy as np


def main():
    raw, out, repo, rtype = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 10; e0 = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    import os; eef = os.environ.get("EEF") == "1"
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    assert not out.exists(), out
    h = h5py.File(raw / "data/episode0.hdf5", "r"); d = h["joint_action/vector"].shape[1]
    nl = h["joint_action/left_arm"].shape[1]; nr = h["joint_action/right_arm"].shape[1]; assert d == nl + nr + 2
    names = [f"left_joint{k + 1}" for k in range(nl)] + ["left_gripper"] + [f"right_joint{k + 1}" for k in range(nr)] + ["right_gripper"]
    shape = cv2.imdecode(np.frombuffer(h["observation/head_camera/rgb"][0], np.uint8), cv2.IMREAD_COLOR).shape
    cams = {"cam_high": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
    feats = {"observation.state": {"dtype": "float32", "shape": [d], "names": {"motors": names}},
             "action": {"dtype": "float32", "shape": [d], "names": {"motors": names}},
             **({"observation.eef_pose": {"dtype": "float32", "shape": [14], "names": {"pose": [f"{a}_{c}" for a in ("left", "right") for c in ("x", "y", "z", "qw", "qx", "qy", "qz")]}}} if eef else {}),
             **{f"observation.images.{k}": {"dtype": "video", "shape": list(shape), "names": ["height", "width", "channels"]} for k in cams}}
    ds = LeRobotDataset.create(repo_id=repo, fps=30, features=feats, root=out, robot_type=rtype, use_videos=True,
                               streaming_encoding=False, image_writer_threads=4, encoder_threads=2)
    for e in range(e0, e0 + n):
        h = h5py.File(raw / f"data/episode{e}.hdf5", "r"); V = h["joint_action/vector"][:].astype(np.float32)
        task = json.loads((raw / f"instructions/episode{e}.json").read_text())["seen"][0]
        imgs = {k: h[f"observation/{c}/rgb"][:] for k, c in cams.items()}
        assert np.allclose(V, np.c_[h["joint_action/left_arm"][:], h["joint_action/left_gripper"][:], h["joint_action/right_arm"][:], h["joint_action/right_gripper"][:]])
        for t in range(len(V)):
            fr = {"observation.state": V[t], "action": V[min(t + 1, len(V) - 1)], "task": task}
            if eef:
                fr["observation.eef_pose"] = np.r_[h["endpose/left_endpose"][t], h["endpose/right_endpose"][t]].astype(np.float32)
            for k in cams:
                fr[f"observation.images.{k}"] = cv2.cvtColor(cv2.imdecode(np.frombuffer(imgs[k][t], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            ds.add_frame(fr)
        ds.save_episode(); print("episode", e, len(V), "frames", flush=True)
    ds.finalize(); print(out)


if __name__ == "__main__":
    main()
