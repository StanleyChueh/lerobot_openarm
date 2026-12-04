"""Publish the 10-episode RoboTwin 2.0 Franka source datasets used in R13-R16 to NEW public Hub repos.
usage: push_franka_source.py cards          -> cards/<repo>.md (review first)
       PUBLISH=1 push_franka_source.py push -> 5 new repos; refuses existing repos; one commit each; tags v3.0 and verifies.
Without PUBLISH=1, `push` is a dry run. Same contract as simbench/tools/push_robotwin.py `push`."""
import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench")
DATA = WT / "artifacts/simbench_data/robotwin2_franka_pilot"; RAW = WT / "artifacts/simbench_data/robotwin2_franka_raw/dataset"
CONV = WT / "research/sim_free_augmentation/simbench/tools/robotwin_raw_to_lerobot.py"
CARDS = HERE / "cards"; CHECK = json.loads((HERE / "verify_franka.json").read_text())
UP, UPREV = "TianxingChen/RoboTwin2.0", "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
OWNER = "ethanCSL"; TYPE = dict(repo_type="dataset")
TASKS = ["move_can_pot", "place_container_plate", "place_empty_cup", "stack_blocks_three", "stack_blocks_two"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def repo(t):
    return f"{OWNER}/robotwin_franka_{t}_lerobot_source_10"


def card(t):
    c = CHECK[t]; info = json.loads((DATA / t / "meta/info.json").read_text())
    assert (c["episodes"], c["frames"]) == (info["total_episodes"], info["total_frames"]) == (10, sum(c["lens"]))
    h, w = c["shapes"]["observation.images.cam_high"][1:]
    return f"""---
license: mit
task_categories: [robotics]
tags: [LeRobot, robotwin, franka, franka-panda-dual, sim-free-augmentation, sfagen]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# RoboTwin 2.0 `{t}`, dual Franka Panda (10 source demos)

LeRobot v3.0 dataset, {c['episodes']} episodes / {c['frames']} frames at {info['fps']} fps, robot `{info['robot_type']}`
({c['dim']}-D joint state/action: 7 left joints, left gripper, 7 right joints, right gripper), head camera `cam_high`
+ 2 wrist cameras, {w}x{h} RGB (AV1).

**Source.** Episodes 0-9 of `dataset/{t}/franka_clean_50.zip` in
[`{UP}`](https://huggingface.co/datasets/{UP}) at revision `{UPREV[:12]}` (zip sha256 `{sha(RAW / t / 'franka_clean_50.zip')[:16]}`).
Episode lengths: {', '.join(map(str, c['lens']))} frames.

**Conversion** (`assets/robotwin_raw_to_lerobot.py`, sha256 `{sha(CONV)[:16]}`), same conventions as `lerobot/robotwin_unified`:
`observation.state[t]` = `joint_action/vector[t]`, `action[t]` = `vector[t+1]` (last frame repeats); head_camera -> `cam_high`,
left_camera -> `cam_left_wrist`, right_camera -> `cam_right_wrist`; task = the episode's first "seen" instruction
({len(c['tasks'])} distinct strings, see `meta/tasks.parquet`). 30 fps is the label used for RoboTwin recordings in
`lerobot/robotwin_unified`. Camera parameters are not exported. Checked: state and action of all 10 episodes are
bit-identical to the raw HDF5.

These are the Franka source demos of the sfagen (simulation-free augmentation) RoboTwin experiments; this repo
contains only original RoboTwin demos, no sfagen-generated data.

**Load** (`lerobot` >= 0.4): `LeRobotDataset("{repo(t)}", revision="v3.0")`.

**License / citation.** RoboTwin 2.0 (MIT, https://github.com/RoboTwin-Platform/RoboTwin). Please cite RoboTwin 2.0.
"""


def files(t):
    root = DATA / t
    out = {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file()}
    out["assets/robotwin_raw_to_lerobot.py"] = CONV
    return out


mode = sys.argv[1]
if mode == "cards":
    CARDS.mkdir(exist_ok=True)
    for t in TASKS:
        (CARDS / f"{repo(t).split('/')[1]}.md").write_text(card(t)); print("card", repo(t))
elif mode == "push":
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(); dry = os.environ.get("PUBLISH") != "1"; done = {}
    for t in TASKS:
        R = repo(t); fs = files(t); cp = CARDS / f"{R.split('/')[1]}.md"
        assert cp.exists(), f"write and review cards first: {cp}"
        if api.repo_exists(R, **TYPE):
            raise RuntimeError(f"{R} already exists; this tool never overwrites")
        ops = [CommitOperationAdd(path_in_repo=a, path_or_fileobj=str(p)) for a, p in fs.items()] + [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cp))]
        print(R, "| new public repo | upload", len(ops), "files", f"{sum(p.stat().st_size for p in fs.values()) / 1e6:.1f} MB", flush=True)
        if dry:
            continue
        api.create_repo(R, private=False, exist_ok=False, **TYPE)
        c = api.create_commit(R, operations=ops, commit_message=f"RoboTwin 2.0 Franka {t}: 10 source demos", **TYPE)
        api.create_tag(R, tag="v3.0", revision=c.oid, **TYPE)
        if {x.name: x.target_commit for x in api.list_repo_refs(R, **TYPE).tags}.get("v3.0") != c.oid:
            raise RuntimeError(f"{R}: v3.0 tag does not point at {c.oid}")
        remote = set(api.list_repo_files(R, revision="v3.0", **TYPE))
        missing = [a for a in list(fs) + ["README.md"] if a not in remote]
        if missing:
            raise RuntimeError(f"{R}: missing on the Hub: {missing[:5]}")
        done[R] = c.oid; print("  ok", c.oid[:10], len(remote), "files", flush=True)
        (HERE / "hub_publish_franka_source.json").write_text(json.dumps({"upstream": f"{UP}@{UPREV}", "repos": done}, indent=1))
