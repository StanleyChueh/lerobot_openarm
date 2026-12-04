"""Publish the R17-pipeline RoboTwin Franka stack_blocks_two datasets (10 source + 100 synthetic, N=100 even rule) to NEW Hub repos.
usage: push_r17_franka.py card          -> results/r17_pub/cards_franka/<repo>.md (every number read from files; review first)
       PUBLISH=1 push_r17_franka.py push -> 2 NEW dataset repos (synthetic, mixed); refuses existing repos; one commit each; tags v3.0,
                                            verifies the tag and the remote file list; writes results/r17_pub/hub_publish_franka.json.
Without PUBLISH=1, `push` is a dry run. Source demos = robotwin2_franka_pilot/stack_blocks_two = ethanCSL/robotwin_franka_stack_blocks_two_lerobot_source_10."""
import collections, json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

WT = Path(__file__).resolve().parents[4]; SB = WT / "research/sim_free_augmentation/simbench"
DATA = WT / "artifacts/simbench_data/robotwin_franka_sfagen_r17t/stack_blocks_two"; RUN = WT / "artifacts/simbench_runs/pub_r17t_franka_stack_two"
OUT = SB / "results/r17_pub"; CARDS = OUT / "cards_franka"; TYPE = dict(repo_type="dataset")
SRC = "ethanCSL/robotwin_franka_stack_blocks_two_lerobot_source_10"
REPOS = {"synthetic": "ethanCSL/robotwin_franka_stack_blocks_two_lerobot_sim_aug_10_r17",
         "mixed": "ethanCSL/robotwin_franka_stack_blocks_two_lerobot_source_and_sim_aug_10_r17"}
COMMIT = os.popen(f"git -C {WT} rev-parse HEAD").read().strip()
DIRTY = os.popen(f"git -C {WT} status --porcelain research/sim_free_augmentation/sfagen | wc -l").read().strip()


def codecs(kind):  # merged (mixed) info carries no codec fields: report its parts
    if kind == "mixed":
        return [f"source {c}" for c in codecs("source")] + [f"synthetic {c}" for c in codecs("synthetic")]
    f = json.loads((DATA / kind / "meta/info.json").read_text())["features"]
    return sorted({f"{v['info'].get('video.codec')} ({v['info'].get('video.pix_fmt')})" for v in f.values() if v["dtype"] == "video" and "info" in v})


def card(kind):
    info = json.loads((DATA / kind / "meta/info.json").read_text()); f = info["features"]
    prov = json.loads((DATA / "synthetic/meta/sfa_provenance_merged.json").read_text())["episodes"]
    pre = json.loads((RUN / "sel_n100.json").read_text()); sel = json.loads((RUN / "selection.json").read_text())
    shifts = sorted(100 * (e["shift_m"][0] ** 2 + e["shift_m"][1] ** 2) ** .5 for e in prov)
    per_src = dict(sorted(collections.Counter(e["source_real_episode"] for e in prov).items()))
    groups = dict(sorted(collections.Counter(e["group"] for e in prov).items()))
    cam = f["observation.images.cam_high"]["shape"]; dim = f["action"]["shape"][0]; mixed = kind == "mixed"
    return f"""---
license: other
license_name: robotwin-upstream
license_link: https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE
task_categories: [robotics]
tags: [LeRobot, robotwin, franka-panda, sim-free-augmentation, sfagen]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# RoboTwin 2.0 Franka `stack_blocks_two`: sfagen R17 pipeline ({'10 source demos + 100 synthetic' if mixed else '100 synthetic, no source demos'})

LeRobot v3.0 dataset, {info['total_episodes']} episodes / {info['total_frames']} frames at {info['fps']} fps, dual Franka Panda
({dim}-D joint state/action: 7 joints + gripper per arm), head camera `cam_high` + 2 wrist cameras, {cam[1]}x{cam[0]}.

Source demos: the 10 demos of [`{SRC}`](https://huggingface.co/datasets/{SRC}) (RoboTwin 2.0 `franka_clean_50`, episodes 0-9),
byte-identical. Companion of the Aloha `handover_block` `_r17` datasets made with the same pipeline.

**Pipeline (sfagen R17).** One head camera per rig solved from the demos + URDF (R16, 1.6 px vs the recorded camera);
each block is a 3D box fitted to head + wrist views (R17 v3.8; fresh Franka held-out test 97/100 boxes within 1.5 cm) with the
measured tool pose; robot texture bank in rendering; passing candidates selected before rendering; swept collision certificate
on every synthetic trajectory.

**Synthetic episodes.** No physics simulator and no simulator state: the first block to be stacked is moved, the arm
trajectory is retargeted by IK, and the head-camera image is re-rendered from the source frames. The demos use different arms
per block, so they are processed in 4 groups (L/R arm for block A, then block B): synthetic episodes per group {groups}.
{len(prov)} episodes, selected from {pre['candidates']} passing candidates by the even-spread rule (exactly 100, round by round over
3 cm cells, emptiest cell first; real demos count as occupied). Cells with episodes: {sel.get('cells_with_episodes')}. Object shift from its
source demo: median {shifts[len(shifts)//2]:.1f} cm, max {shifts[-1]:.1f} cm. Synthetic episodes per source demo: {per_src}.
{'Contains the 10 source demos as well; per-frame flag `is_synthetic` (0 = source, 1 = synthetic).' if mixed else 'Contains NO source episodes.'}
Per-episode provenance (group, source demo, shift, target): `meta/sfa_provenance_merged.json`.

**Known limits (read before training).**
- Wrist cameras are the *source* wrist frames (not re-rendered); `wrist_view_valid` marks frames where that copy is geometrically valid.
- Large moves can leave a faint ghost of the block at its old place; parts of the gripper can be missing on some frames.
- There is no move cap (targets cover RoboTwin's spawn area); the largest move, synthetic episode 28 of the synthetic-only set (28.9 cm, source demo 6), shows a visibly broken arm mid-episode. The next largest move is 16.1 cm.
- Video codecs: {', '.join(codecs(kind))}{' (source and synthetic differ; a policy could tell them apart)' if mixed and len(codecs(kind)) > 1 else ''}.
- Research data from a pipeline under development; inspect the videos before training.

**Load** (`lerobot` >= 0.4): `LeRobotDataset("{REPOS[kind]}", revision="v3.0")`.

**Provenance.** sfagen code commit `{COMMIT[:10]}` + {DIRTY} uncommitted file changes (local). Upstream data: RoboTwin 2.0
(https://github.com/RoboTwin-Platform/RoboTwin); please cite RoboTwin 2.0 when using these data.
"""


def files(kind):
    root = DATA / kind
    return {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file() and "_mixed_tmp" not in p.parts}


mode = sys.argv[1]
if mode == "card":
    CARDS.mkdir(parents=True, exist_ok=True)
    for k, r in REPOS.items():
        (CARDS / f"{r.split('/')[1]}.md").write_text(card(k)); print("card", r, len(files(k)), "files")
elif mode == "push":
    api = HfApi(); dry = os.environ.get("PUBLISH") != "1"; done = {}
    for k, r in REPOS.items():
        cp = CARDS / f"{r.split('/')[1]}.md"; assert cp.exists(), f"run `card` first: {cp}"; fs = files(k)
        exists = api.repo_exists(r, **TYPE); print(r, "| exists" if exists else "| new", "|", len(fs), "files", flush=True)
        if exists:
            raise SystemExit(f"{r} exists: refusing (this script never overwrites)")
        if dry:
            continue
        api.create_repo(r, private=False, **TYPE)
        ops = [CommitOperationAdd(path_in_repo=a, path_or_fileobj=str(p)) for a, p in fs.items()] + [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cp))]
        c = api.create_commit(r, operations=ops, commit_message="sfagen R17 pipeline: Franka stack_blocks_two, 100 synthetic (N=100 even rule)", **TYPE)
        api.create_tag(r, tag="v3.0", revision=c.oid, **TYPE)
        tags = {t.name: api.repo_info(r, revision=t.name, **TYPE).sha for t in api.list_repo_refs(r, **TYPE).tags}
        remote = set(api.list_repo_files(r, revision="v3.0", **TYPE)); miss = [a for a in fs if a not in remote]
        if tags.get("v3.0") != c.oid or miss:
            raise RuntimeError(f"{r}: tag {tags} missing {miss[:5]}")
        done[r] = c.oid; print("  ok", c.oid[:10], flush=True)
    if not dry:
        OUT.mkdir(parents=True, exist_ok=True); (OUT / "hub_publish_franka.json").write_text(json.dumps({"code_commit": COMMIT, "repos": done}, indent=1))
