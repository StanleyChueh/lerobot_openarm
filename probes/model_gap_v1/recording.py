"""Recorded episodes for live_urdf_sync.py --replay: joints and body-camera pictures of the same moments, no robot involved.
Source: a LeRobot v3 dataset (Hub id, Hub link or local folder; only its body_cam video is fetched) or one RGB-D episode
folder (rgb/, robot_state.npz). Self-check: python recording.py <source>"""
import json, threading
from pathlib import Path

import numpy as np

CAM = "observation.images.body_cam"


class Recording:
    def __init__(self, source: str):
        self._lock, self._video = threading.Lock(), (None, [])  # (episode, its JPEGs): one episode in memory at a time
        if (Path(source) / "robot_state.npz").is_file():
            self.root, self.name = Path(source), "/".join(Path(source).parts[-2:]); z = np.load(self.root / "robot_state.npz", allow_pickle=True)
            self.keys = [str(k) for k in z["lerobot_motor_keys"]]; self.fps, self.meta = 30, None
            self.joints = [np.stack([np.interp(z["cam_host_perf_counter_s"], z["motor_host_perf_counter_s"], c) for c in z["observation_state_16d"].T], 1)]
            return
        import pandas as pd
        self.root, self.name = self._find(source); info = json.loads((self.root / "meta/info.json").read_text()); self.path = info["video_path"]
        assert CAM in info["features"], f"{self.name} has no {CAM} video"
        self.fps, self.keys = info["fps"], list(info["features"]["observation.state"]["names"])
        table = lambda d: pd.concat([pd.read_parquet(p) for p in sorted((self.root / d).rglob("*.parquet"))], ignore_index=True)
        self.meta = table("meta/episodes").sort_values("episode_index").to_dict("records"); data = table("data").sort_values("index")
        self.joints = [np.stack(data.loc[data.episode_index == m["episode_index"], "observation.state"]).astype(float) for m in self.meta]

    @staticmethod
    def _find(source: str):
        if Path(source).is_dir():
            return Path(source), "/".join(Path(source).parts[-2:])
        repo = source.removeprefix("https://huggingface.co/datasets/").strip("/")
        assert repo.count("/") == 1, f"not a folder, dataset id or dataset link: {source}"
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo, repo_type="dataset", allow_patterns=["meta/*", "data/*", f"videos/{CAM}/*"])), repo

    def _frames(self, ep: int):  # decoded pictures (BGR) of one episode of the dataset, in order
        import av
        m, k = self.meta[ep], f"videos/{CAM}/"; t0 = m[k + "from_timestamp"]
        with av.open(str(self.root / self.path.format(video_key=CAM, chunk_index=m[k + "chunk_index"], file_index=m[k + "file_index"]))) as f:
            s = f.streams.video[0]; f.seek(int(t0 / s.time_base), stream=s); left = len(self.joints[ep])
            for fr in f.decode(s):
                if fr.time < t0 - 0.5 / self.fps:  # the seek lands on the key frame before
                    continue
                yield fr.to_ndarray(format="bgr24"); left -= 1
                if not left:
                    return

    def picture(self, ep: int, i: int) -> bytes:
        import cv2
        if self.meta is None:
            return cv2.imencode(".jpg", cv2.imread(str(self.root / f"rgb/frame_{i:06d}.png")))[1].tobytes()
        with self._lock:
            if self._video[0] != ep:
                self._video = (ep, [cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for im in self._frames(ep)])
            return self._video[1][i]

    def first_pictures(self) -> list:  # one per episode, at most 10: to find how far the camera has turned since its calibration
        import cv2
        if self.meta is None:
            return [cv2.imread(str(self.root / "rgb/frame_000000.png"))]
        return [next(self._frames(e)) for e in np.unique(np.linspace(0, len(self.meta) - 1, 10).astype(int))]

    def speed(self, ep: int, i: int) -> float:  # deg/s of the fastest arm joint
        q = self.joints[ep][:, [n for n, k in enumerate(self.keys) if not k.endswith("8.pos")]]; a, b = max(i - 1, 0), min(i + 1, len(q) - 1)
        return float(np.degrees(np.abs(q[b] - q[a]).max()) * self.fps / max(b - a, 1))


class Player:
    """Which moment is shown. The page asks for changes; the main loop advances it."""

    def __init__(self, rec: Recording, frame: int | None):
        self.rec, self.ep, self.pos, self.playing, self.speed = rec, 0, float(frame or 0), frame is None, 1.0; self._t = None
        assert 0 <= self.pos < len(rec.joints[0]), f"--replay-frame must be below {len(rec.joints[0])}"

    def set(self, want: dict):
        ep = int(want.get("episode", self.ep)); assert 0 <= ep < len(self.rec.joints), "no such episode"
        pos = float(want.get("frame", 0 if ep != self.ep else self.pos)); assert 0 <= pos < len(self.rec.joints[ep]), "no such frame"
        speed = float(want.get("speed", self.speed)); assert 0 < speed <= 4, "speed must be 0 to 4"
        self.ep, self.pos, self.speed, self.playing = ep, pos, speed, bool(want.get("playing", self.playing))

    def step(self, t: float) -> dict:
        if self.playing and self._t is not None:
            self.pos = (self.pos + (t - self._t) * self.rec.fps * self.speed) % len(self.rec.joints[self.ep])
        self._t = t; ep, i = self.ep, min(int(self.pos), len(self.rec.joints[self.ep]) - 1)
        self.now = {"name": self.rec.name, "episode": ep, "episodes": len(self.rec.joints), "frame": i, "frames": len(self.rec.joints[ep]), "playing": self.playing, "speed": self.speed, "deg_s": round(self.rec.speed(ep, i), 1)}
        return {k: float(v) for k, v in zip(self.rec.keys, self.rec.joints[ep][i])}


if __name__ == "__main__":  # the seek must give the same pictures as decoding the file from its start
    import sys
    import av, cv2
    r = Recording(sys.argv[1]); p = Player(r, None); p.step(0.0); p.set({"episode": len(r.joints) - 1, "frame": 5, "playing": False}); p.step(9.0)
    assert p.now["frame"] == 5 and p.now["episode"] == len(r.joints) - 1
    for bad in ({"episode": 99999}, {"frame": -1}, {"frame": 10**9}, {"speed": 0}):
        try: p.set(bad)
        except AssertionError: continue
        raise SystemExit(f"accepted {bad}")
    if r.meta:
        n = 0; first = r.meta[0]; k = f"videos/{CAM}/"; same = [e for e, m in enumerate(r.meta) if (m[k + "chunk_index"], m[k + "file_index"]) == (first[k + "chunk_index"], first[k + "file_index"])]
        with av.open(str(r.root / r.path.format(video_key=CAM, chunk_index=first[k + "chunk_index"], file_index=first[k + "file_index"]))) as f:
            start = {round(r.meta[e][k + "from_timestamp"] * r.fps): e for e in same}; whole = {start[i]: fr.to_ndarray(format="bgr24") for i, fr in enumerate(f.decode(video=0)) if i in start}
        for e in same:
            got = list(r._frames(e)); assert len(got) == len(r.joints[e]) and (got[0] == whole[e]).all(), f"episode {e}: {len(got)} pictures for {len(r.joints[e])} joint rows, or shifted"
            n += len(got)
        assert cv2.imdecode(np.frombuffer(r.picture(0, 3), np.uint8), 1).shape == (480, 640, 3)
        print(f"OK: {r.name}: {len(same)} episodes, {n} pictures line up with their joint rows")
    else:
        print(f"OK: {r.name}")
