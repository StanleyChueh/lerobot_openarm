"""Build one group export as parallel parts (one per source episode), then merge them back into `<group>_export/dataset`.

A part is a work dir with the export's small files, the shared cache/candidates links and the body renders of one
source episode, so `sfagen build` exports exactly that source's episodes, in the same order and with the same bytes as
the single-process build (checked: rows, decoded frames and provenance identical on real Pringles, 85 episodes).
LeRobot's merge re-packs video files and re-aggregates stats (float summation order; index stats as in package_task)."""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def make_parts(export: Path) -> list[tuple[int, Path, int]]:
    """Split `export/body` by source episode into `export/parts/e<src>`; returns [(src, part_dir, n_episodes)] in source order."""
    by_src = {}
    for f in sorted((export / "body").iterdir()):
        by_src.setdefault(int(f.name.split("_", 1)[0]), []).append(f)
    out = []
    for src in sorted(by_src):
        d = export / "parts" / f"e{src}"; (d / "body").mkdir(parents=True)
        for f in export.iterdir():
            if f.is_symlink():
                os.symlink(os.readlink(f), d / f.name)
            elif f.is_file():
                shutil.copy2(f, d / f.name)
        for f in by_src[src]:
            os.link(f, d / "body" / f.name)
        out.append((src, d, sum(f.suffix == ".npy" for f in by_src[src])))
    return out


def merge_parts(export: Path, parts: list[tuple[int, Path, int]], repo_id: str) -> int:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.dataset_tools import merge_datasets
    dss = [LeRobotDataset(f"{repo_id}_e{src}", root=d / "dataset") for src, d, _ in parts]
    dss = [x for x in dss if x.meta.total_episodes > 0]
    if len(dss) == 1:
        shutil.copytree(dss[0].root, export / "dataset")
    else:
        merge_datasets(dss, output_repo_id=repo_id, output_dir=export / "dataset")
    provs = [json.loads((Path(x.root) / "meta/sfa_provenance.json").read_text()) for x in dss]; eps = []; n = 0
    for p, x in zip(provs, dss):
        eps += [{**e, "export_episode_index": n + e["export_episode_index"]} for e in p["episodes"]]; n += x.meta.total_episodes
    (export / "dataset/meta/sfa_provenance.json").write_text(json.dumps({**provs[0], "episodes": eps}, indent=1, default=float))
    return n


def build_groups(jobs: list[tuple[str, str, Path, str]], here: Path, env: dict, procs: int, log=print) -> None:
    """jobs = [(group, cfg, export_dir, repo_id)]. Runs every (group, source) part through `procs` concurrent
    `sfagen build` processes, biggest part first, then merges each group's parts in source order."""
    plan = {g: make_parts(ex) for g, cf, ex, rid in jobs}
    tasks = sorted(((n, g, cf, src, d) for g, cf, ex, rid in jobs for src, d, n in plan[g]), key=lambda t: -t[0])

    def run(t):
        n, g, cf, src, d = t; t0 = time.time()
        with open(d / "build.log", "w") as fh:
            rc = subprocess.run([sys.executable, "-B", "-m", "sfagen", "build", cf, "--work-dir", str(d), "--repo-id", f"local/{g}_e{src}"],
                                cwd=str(here), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc:
            raise RuntimeError(f"build failed: {d}/build.log")
        return round(time.time() - t0, 1)

    with ThreadPoolExecutor(max(1, procs)) as pool:
        secs = list(pool.map(run, tasks))
    log(json.dumps({"parallel_build_parts": len(tasks), "procs": procs, "part_s_max": max(secs, default=0), "part_s_sum": round(sum(secs), 1)}))
    for g, cf, ex, rid in jobs:
        n = merge_parts(ex, plan[g], rid)
        for src, d, _ in plan[g]:              # parts are intermediate; logs kept
            shutil.rmtree(d / "dataset", ignore_errors=True)
        log(f"merged {g}: {n} episodes from {len(plan[g])} parts")


if __name__ == "__main__":     # self-check of the part split on a synthetic export dir
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        ex = Path(t) / "R_export"; (ex / "body").mkdir(parents=True); (ex / "calibration.json").write_text("{}")
        os.symlink("/nonexistent/cache", ex / "cache")
        for s, k in [(3, "a"), (1, "b"), (1, "c"), (10, "d")]:
            for ext in (".npy", ".json", ".fingerprint"):
                (ex / "body" / f"{s}_{k}{ext}").write_text("x")
        p = make_parts(ex)
        assert [(s, n) for s, _, n in p] == [(1, 2), (3, 1), (10, 1)], p        # numeric source order, episodes per part
        assert sorted(f.name for f in (ex / "parts/e1/body").iterdir()) == sorted(f"1_{k}{e}" for k in "bc" for e in (".npy", ".json", ".fingerprint"))
        assert (ex / "parts/e1/calibration.json").exists() and os.readlink(ex / "parts/e1/cache") == "/nonexistent/cache"
        assert not (ex / "parts/e1/parts").exists()
    print("parallel_build self-check OK")
