"""Publish the R17-pipeline RoboTwin handover_block datasets (10 source + 100 synthetic, R04-matched N=100 rule) to NEW Hub repos.
usage: push_r17_handover.py card          -> results/r17_pub/cards/<repo>.md (every number read from files; review first)
       PUBLISH=1 push_r17_handover.py push -> 2 NEW dataset repos (synthetic, mixed); refuses existing repos; one commit each;
                                              tags v3.0, verifies the tag and the remote file list; writes results/r17_pub/hub_publish.json.
Without PUBLISH=1, `push` is a dry run. The 10 source demos are byte-identical to ethanCSL/robotwin_handover_block_lerobot_source_10."""
import collections, json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

WT = Path(__file__).resolve().parents[4]; SB = WT / "research/sim_free_augmentation/simbench"
VAR = os.environ.get("VAR", "r17")   # r17 = first push (texture bank off); r17t = same 100 episodes re-rendered with the R16 texture bank
DATA = WT / f"artifacts/simbench_data/robotwin_sfagen_{VAR}/handover_block"; RUN = WT / f"artifacts/simbench_runs/pub_{VAR}_aloha_handover_n100"
OUT = SB / "results/r17_pub"; CARDS = OUT / ("cards" if VAR == "r17" else f"cards_{VAR}"); TYPE = dict(repo_type="dataset")
SUFFIX = os.environ.get("SUFFIX", "_r17")
REPOS = {"synthetic": f"ethanCSL/robotwin_handover_block_lerobot_sim_aug_10{SUFFIX}",
         "mixed": f"ethanCSL/robotwin_handover_block_lerobot_source_and_sim_aug_10{SUFFIX}"}
COMMIT = os.popen(f"git -C {WT} rev-parse HEAD").read().strip()
DIRTY = os.popen(f"git -C {WT} status --porcelain research/sim_free_augmentation/sfagen | wc -l").read().strip()


def card(kind):
    info = json.loads((DATA / kind / "meta/info.json").read_text())
    prov = json.loads((DATA / "synthetic/meta/sfa_provenance_merged.json").read_text())["episodes"]
    sel = {**json.loads((RUN / "selection.json").read_text()), "candidates": json.loads((RUN / "sel_n100.json").read_text())["candidates"]}  # export group holds only the 100 picked; the pick was made among all passing
    shifts = sorted(100 * (e["shift_m"][0] ** 2 + e["shift_m"][1] ** 2) ** .5 for e in prov)
    per_src = dict(sorted(collections.Counter(e["source_real_episode"] for e in prov).items()))
    mixed = kind == "mixed"
    return f"""---
license: other
license_name: robotwin-upstream
license_link: https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE
task_categories: [robotics]
tags: [LeRobot, robotwin, aloha-agilex, sim-free-augmentation, sfagen]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# RoboTwin 2.0 `handover_block`: sfagen R17 pipeline ({'10 source demos + 100 synthetic' if mixed else '100 synthetic, no source demos'})

LeRobot v3.0 dataset, {info['total_episodes']} episodes / {info['total_frames']} frames at {info['fps']} fps, robot `aloha-agilex`
(14-D joint state/action, head camera `cam_high` + 2 wrist cameras, 640x480).

Same recipe and size as [`ethanCSL/robotwin_handover_block_lerobot_{'source_and_' if mixed else ''}sim_aug_10`](https://huggingface.co/datasets/ethanCSL/robotwin_handover_block_lerobot_{'source_and_' if mixed else ''}sim_aug_10)
(R04: 10 source + exactly 100 synthetic, chosen by the same even-spread rule), made with the newer pipeline, so the two can be
compared at equal size. Source demos: the first 10 `demo_clean` handover episodes of `lerobot/robotwin_unified`, byte-identical
to [`ethanCSL/robotwin_handover_block_lerobot_source_10`](https://huggingface.co/datasets/ethanCSL/robotwin_handover_block_lerobot_source_10).

**What changed since R04.** One head camera per rig solved from the demos + URDF (R16, 1.0 px vs the recorded camera);
{'robot texture bank in rendering (R16, +1.7 dB foreground PSNR in its paired benchmark); ' if VAR == 'r17t' else ''}the object is a 3D box fitted to head + wrist views (R17 v3.8) instead of a fixed proxy;
passing candidates selected before rendering; swept collision certificate on every synthetic trajectory.

**Synthetic episodes.** No physics simulator and no simulator state: the block is moved, the arm trajectory is retargeted by IK,
and the head-camera image is re-rendered from the source frames. {len(prov)} episodes (`object_workspace`), selected from
{sel['candidates']} passing candidates (all sfagen gates: speed/acceleration vs the source demos, IK, joint limits, swept collision
certificate, table, object placement; `sfagen verify` passed). Object shift from its source demo: median {shifts[len(shifts)//2]:.1f} cm,
max {shifts[-1]:.1f} cm. Synthetic episodes per source demo: {per_src}. Cells with episodes (3 cm lattice): {sel.get('cells_with_episodes')}.
{'Contains the 10 source demos as well; per-frame flag `is_synthetic` (0 = source, 1 = synthetic).' if mixed else 'Contains NO source episodes.'}
Per-episode provenance (source demo, shift, target): `meta/sfa_provenance_merged.json`.
{'**Versions.** `v3.0` = same 100 episodes as the first upload, re-rendered with the R16 texture bank; the first upload (texture bank off) is kept at tag `r17-notexture`.' if VAR == 'r17t' else ''}

**Known limits (read before training).**
- Wrist cameras are the *source* wrist frames (not re-rendered); `wrist_view_valid` marks frames where that copy is geometrically valid.
  A policy that uses wrist views may see the block at its old place outside those frames.
- Large moves can leave a faint ghost of the block at its old place, and parts of the gripper can be missing on some frames.
- Source videos are AV1 (yuv420p); synthetic videos are H.264 (yuv444p). A policy could tell them apart from codec artifacts.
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
        cp = CARDS / f"{r.split('/')[1]}.md"; assert cp.exists(), f"run `card` first: {cp}"
        exists = api.repo_exists(r, **TYPE); fs = files(k)
        print(r, "| exists" if exists else "| new", "|", len(fs), "files", flush=True)
        if exists:
            raise SystemExit(f"{r} exists: refusing (this script never overwrites)")
        if dry:
            continue
        api.create_repo(r, private=False, **TYPE)
        ops = [CommitOperationAdd(path_in_repo=a, path_or_fileobj=str(p)) for a, p in fs.items()] + [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cp))]
        c = api.create_commit(r, operations=ops, commit_message="sfagen R17 pipeline: handover_block, 100 synthetic (N=100 even rule)", **TYPE)
        api.create_tag(r, tag="v3.0", revision=c.oid, **TYPE)
        tags = {t.name: api.repo_info(r, revision=t.name, **TYPE).sha for t in api.list_repo_refs(r, **TYPE).tags}
        remote = set(api.list_repo_files(r, revision="v3.0", **TYPE)); miss = [a for a in fs if a not in remote]
        if tags.get("v3.0") != c.oid or miss:
            raise RuntimeError(f"{r}: tag {tags} missing {miss[:5]}")
        done[r] = c.oid; print("  ok", c.oid[:10], flush=True)
    if not dry:
        OUT.mkdir(parents=True, exist_ok=True); (OUT / "hub_publish.json").write_text(json.dumps({"code_commit": COMMIT, "repos": done}, indent=1))
elif mode == "overwrite":
    # tag the current v3.0 commit OLD_TAG (verified), replace every file in one commit, move v3.0 (verified); same contract as push_robotwin.py
    from huggingface_hub import CommitOperationDelete
    api = HfApi(); dry = os.environ.get("PUBLISH") != "1"; done = {}; OLD = os.environ.get("OLD_TAG", "r17-notexture")
    for k, r in REPOS.items():
        cp = CARDS / f"{r.split('/')[1]}.md"; assert cp.exists(), f"run `card` first: {cp}"; fs = files(k)
        tagc = lambda: {x.name: api.repo_info(r, revision=x.name, **TYPE).sha for x in api.list_repo_refs(r, **TYPE).tags}  # noqa: E731
        tags = tagc(); assert "v3.0" in tags, f"{r}: no v3.0"; old = tags.get(OLD) or tags["v3.0"]
        ops = [CommitOperationAdd(path_in_repo=a, path_or_fileobj=str(p)) for a, p in fs.items()] + [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cp))]
        keep = {o.path_in_repo for o in ops}; stale = [f for f in api.list_repo_files(r, revision=old, **TYPE) if f not in keep and f != ".gitattributes"]
        print(r, "| overwrite |", OLD, old[:10], "| upload", len(ops), "delete", len(stale), flush=True)
        if dry:
            continue
        if OLD not in tags:
            api.create_tag(r, tag=OLD, revision=old, tag_message="first R17 upload (texture bank off), kept for reproducibility", **TYPE)
        if tagc().get(OLD) != old:
            raise RuntimeError(f"{r}: {OLD} tag missing; nothing overwritten")
        c = api.create_commit(r, operations=[CommitOperationDelete(path_in_repo=f) for f in stale] + ops,
                              commit_message=f"sfagen {VAR}: same 100 episodes re-rendered with the R16 texture bank", **TYPE)
        api.delete_tag(r, tag="v3.0", **TYPE); api.create_tag(r, tag="v3.0", revision=c.oid, **TYPE)
        T = tagc(); remote = set(api.list_repo_files(r, revision="v3.0", **TYPE)); miss = [a for a in keep if a not in remote]
        if T.get("v3.0") != c.oid or T.get(OLD) != old or miss:
            raise RuntimeError(f"{r}: tags {T} missing {miss[:5]}")
        done[r] = {"v3.0": c.oid, OLD: old}; print("  ok", c.oid[:10], flush=True)
    if not dry:
        OUT.mkdir(parents=True, exist_ok=True); (OUT / f"hub_overwrite_{VAR}.json").write_text(json.dumps({"code_commit": COMMIT, "repos": done}, indent=1))
