"""Publish the P0-4 Amendment 2 RoboTwin datasets (9 tasks x {source_10, sim_aug_100, source_and_sim_aug_100}) to NEW Hub repos.
usage: push_p04.py cards            -> hub/cards/<repo>.md (every number read from files; review first)
       PUBLISH=1 push_p04.py push   -> new public dataset repos; refuses existing repos and failed pre-push checks; one commit
                                       each; tags v3.0 and verifies it; re-checks the remote file list; writes hub/hub_publish.json
Without PUBLISH=1, `push` is a dry run. Same contract as simbench/tools/push_robotwin.py `push`."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from huggingface_hub import HfApi, CommitOperationAdd

E = Path(__file__).resolve().parent; H = E / "hub"; CARDS = H / "cards"; OWNER = "ethanCSL"; TYPE = dict(repo_type="dataset")
TASKS = "adjust_bottle lift_pot dump_bin_bigbin beat_block_hammer handover_block pick_dual_bottles open_laptop place_empty_cup press_stapler".split()
KINDS = {"source": "source_10_p04", "synthetic": "sim_aug_100_p04", "mixed": "source_and_sim_aug_100_p04"}
CODE = "9bb768fd0a95d4a93b05e6b145adbdead657f7fe"; TAG = "sfagen-v1.4-rc"; GH = "https://github.com/StanleyChueh/lerobot_openarm"


def repo(t, k):
    return f"{OWNER}/robotwin_{t}_lerobot_{KINDS[k]}"


def stats(t):
    sel = json.loads((E / "run" / t / "lazy_selection.json").read_text()); tm = json.loads((E / "run" / t / "e2e_times.json").read_text())
    prov = json.loads((H / t / "synthetic/meta/sfa_provenance_merged.json").read_text())["episodes"]
    g = E / "run" / t / "ghost_check.json"; gc = json.loads(g.read_text()) if g.exists() else None
    sh = np.array([100 * np.hypot(*e["shift_m"][:2]) for e in prov]); ts = np.array([e["n_frames"] / e["source_frames"] for e in prov])
    modes = pd.Series([e["schedule"].get("retiming_mode", "local") if e.get("schedule") else "n/a" for e in prov]).value_counts().to_dict()
    per_src = pd.Series([e["source_real_episode"] for e in prov]).value_counts().sort_index().to_dict()
    return dict(planned=sel["planned_candidates"], evaluated=sel.get("evaluated"), passed=sel.get("passed"), topup=sel.get("topup", []),
                wall_min=round(tm["gen_wall_s"] / 60, 1), shift_med=float(np.median(sh)), shift_max=float(sh.max()),
                stretched=int((ts > 1.0005).sum()), stretch_max=float(ts.max()), modes=modes, per_src=per_src,
                ghost=None if gc is None else (sum(1 for e in gc["episodes"] if e["p95"] is not None and e["p95"] > 30), len(gc["episodes"])))


def card(t, k):
    d = H / t / k; info = json.loads((d / "meta/info.json").read_text()); sub = json.loads((H / t / "source/subset.json").read_text())
    task_str = str(pd.read_parquet(d / "meta/tasks.parquet").index[0]); s = stats(t)
    what = {"source": "10 source demos", "synthetic": "100 sfagen synthetic episodes only", "mixed": "10 source demos + 100 sfagen synthetic episodes"}[k]
    head = f"""---
license: other
license_name: robotwin-upstream
license_link: https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE
task_categories: [robotics]
tags: [LeRobot, robotwin, aloha-agilex, sim-free-augmentation, sfagen]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# RoboTwin 2.0 `{t}`: {what} (P0-4)

LeRobot v3.0 dataset, {info['total_episodes']} episodes / {info['total_frames']} frames at {info['fps']} fps, robot `aloha-agilex`
(14-D joint state/action; head camera `cam_high` + wrist cameras `cam_left_wrist`, `cam_right_wrist`, 640x480).
Part of the P0-4 matched policy study: train on `{repo(t, 'source')}` vs `{repo(t, 'mixed')}`.

**Source demos.** `demo_clean` episodes 10-19 of `{t}` in [`{sub['source_repo']}`](https://huggingface.co/datasets/{sub['source_repo']})
at revision `{sub['source_revision'][:12]}` (global episode indices {sub['source_episodes'][0]}-{sub['source_episodes'][-1]}); fixed rule, not a random draw.
These 10 demos are the only real input of the synthetic episodes.
"""
    if k == "source":
        body = "\nThis repo contains only those 10 source demos (no synthetic data).\n"
    else:
        tu = "; ".join(f"tier {x['tier']} ({'all eligible source demos per 3 cm target' if 'grid_step_m' not in x['override'] else '2 cm grid'}): +{x['added']} candidates" for x in s["topup"]) or "not needed"
        gh = "pending" if s["ghost"] is None else f"{s['ghost'][0]} / {s['ghost'][1]} episodes flagged"
        body = f"""
**Synthetic episodes.** Made by *sfagen* (simulation-free augmentation: no physics simulator and no simulator state) from the
10 source demos and the robot URDF only. The object is moved to a new table position, the arm trajectory is retargeted by
IK, and the head-camera image is re-rendered from the source frames. Wrist cameras are time-remapped source RGB; frames
whose wrist view no longer matches the scene are flagged by `wrist_view_valid` = 0 (not generated wrist views).
- object shift from its source demo: median {s['shift_med']:.1f} cm, max {s['shift_max']:.1f} cm (cap 11 cm); target positions on a 3 cm lattice,
  chosen evenly over 3 cm cells (emptiest cell first). Synthetic episodes per source demo: {s['per_src']}.
- candidates: {s['planned']} planned, {s['evaluated']} checked, {s['passed']} passed, 100 selected. Pool top-up: {tu}.
- speed rule (P0-4 Amendment 2, registered before generation): commanded joint speed <= 1.3x and acceleration <= 1.6x the
  per-joint maximum over the 10 source demos (a joint nearly idle in the demos gets at least 0.5x the largest envelope of its
  own arm); moved-hand speed 0.6-1.25x the source at the same source moment. No episode is sped up; {s['stretched']} of 100 are
  slowed in the moved segments (max length {s['stretch_max']:.2f}x the source demo). Retiming: {s['modes']}.
- every selected episode passed IK, joint limits, swept-volume self/body/object clearance, table and placement checks,
  and the image-quality gate (ghost p95 <= 30, object-miss <= 0.126, leftover <= 400 px). Independent post-hoc ghost audit
  on the final videos: {gh}.
{'- contains the 10 source demos as well; per-frame flag `is_synthetic` (0 = source, 1 = synthetic).' if k == 'mixed' else '- contains NO source episodes.'}
- per-episode provenance (source demo, shift, retiming, every check value): `meta/sfa_provenance_merged.json`.

These are research data from a pipeline under development; inspect the videos before training on them.
"""
    tail = f"""
**Load** (`lerobot` >= 0.4): `LeRobotDataset("{repo(t, k)}", revision="v3.0")`. Task string: "{json.dumps(task_str)[1:-1]}".

**Provenance.** sfagen code commit [`{CODE[:10]}`]({GH}/commit/{CODE}) (tag `{TAG}`, branch `main-pipeline`). Upstream data:
RoboTwin 2.0 (https://github.com/RoboTwin-Platform/RoboTwin); the upstream LeRobot dataset declares no license, so the RoboTwin
terms apply. Please cite RoboTwin 2.0 when using these data.
"""
    return head + body + tail


def files(t, k):
    root = H / t / k
    return {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file()}


mode = sys.argv[1]; chk = json.loads((H / "check.json").read_text())
if mode == "cards":
    CARDS.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        for k in KINDS:
            (CARDS / f"{repo(t, k).split('/')[1]}.md").write_text(card(t, k)); print("card", repo(t, k))
elif mode == "push":
    api = HfApi(); dry = os.environ.get("PUBLISH") != "1"; out = H / "hub_publish.json"
    done = json.loads(out.read_text())["repos"] if out.exists() else {}
    bad = [t for t in TASKS if not chk.get(t, {}).get("pass")]
    if bad:
        raise SystemExit(f"pre-push check missing/failed: {bad}")
    for t in TASKS:
        for k in KINDS:
            R = repo(t, k)
            if R in done:
                continue
            fs = files(t, k); cp = CARDS / f"{R.split('/')[1]}.md"; assert cp.exists(), f"write and review cards first: {cp}"
            if api.repo_exists(R, **TYPE):
                raise RuntimeError(f"{R} already exists; this tool never overwrites")
            ops = [CommitOperationAdd(path_in_repo=a, path_or_fileobj=str(p)) for a, p in fs.items()] + [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(cp))]
            print(R, "| new public repo | upload", len(ops), "files", f"{sum(p.stat().st_size for p in fs.values()) / 1e6:.0f} MB", flush=True)
            if dry:
                continue
            api.create_repo(R, private=False, exist_ok=False, **TYPE)
            c = api.create_commit(R, operations=ops, commit_message=f"sfagen P0-4 (Amendment 2, {TAG}) RoboTwin {t}: {k}", **TYPE)
            api.create_tag(R, tag="v3.0", revision=c.oid, **TYPE)
            if {x.name: x.target_commit for x in api.list_repo_refs(R, **TYPE).tags}.get("v3.0") != c.oid:
                raise RuntimeError(f"{R}: v3.0 tag does not point at {c.oid}")
            remote = set(api.list_repo_files(R, revision="v3.0", **TYPE)); missing = [a for a in list(fs) + ["README.md"] if a not in remote]
            if missing:
                raise RuntimeError(f"{R}: missing on the Hub: {missing[:5]}")
            done[R] = c.oid; out.write_text(json.dumps({"code_commit": CODE, "tag": TAG, "repos": done}, indent=1)); print("  ok", c.oid[:10], flush=True)
