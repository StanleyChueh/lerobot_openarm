"""Build one group export as parallel parts (one per source episode), then merge them back into `<group>_export/dataset`.

A part is a work dir with the export's small files, the shared cache/candidates links and the body renders of one
source episode, so `sfagen build` exports exactly that source's episodes, in the same order and with the same bytes as
the single-process build (checked: rows, decoded frames and provenance identical on real Pringles, 85 episodes).
LeRobot's merge re-packs video files and re-aggregates stats (float summation order; index stats as in package_task)."""
from __future__ import annotations
import filecmp, json, os, shutil, subprocess, sys, threading, time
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


def _build_part(here: Path, env: dict, cf: str, g: str, src: int, d: Path, multi: bool) -> int:
    """One part = `sfagen build` of one work dir. multi: the group has several parts, so the merge drops the part's span report
    file and `sfagen verify` checks the merged spans (blocking) -> the part skips its own span report."""
    with open(d / "build.log", "w") as fh:
        return subprocess.run([sys.executable, "-B", "-m", "sfagen", "build", cf, "--work-dir", str(d), "--repo-id", f"local/{g}_e{src}"],
                              cwd=str(here), env={**env, **({"SFAGEN_SKIP_PART_SPAN": "1"} if multi else {})}, stdout=fh, stderr=subprocess.STDOUT).returncode


SMALL = ("calibration.json", "table_height.json", "lowest_arm.json", "rig_plane.json")   # what balanced_select copies into <group>_export


def same_part(a: Path, b: Path) -> bool:
    """Part dirs a and b give the same build input: same entries, equal small files, same link targets, body = same files (inodes)."""
    ea = {f.name for f in a.iterdir()} - {"build.log", "dataset", "profile.jsonl"}; eb = {f.name for f in b.iterdir()} - {"build.log", "dataset", "profile.jsonl"}
    if ea != eb:
        return False
    for n in ea:
        x, y = a / n, b / n
        if x.is_symlink() or y.is_symlink():
            if not (x.is_symlink() and y.is_symlink() and os.readlink(x) == os.readlink(y)):
                return False
        elif n == "body":
            bx = sorted(f.name for f in x.iterdir())
            if bx != sorted(f.name for f in y.iterdir()) or not all(os.path.samefile(x / f, y / f) for f in bx):
                return False
        elif not (x.is_file() and y.is_file() and filecmp.cmp(x, y, shallow=False)):
            return False
    return True


class EarlyBuilds:
    """Speed O: build a source's part as soon as its render job ends (render leaves CPU idle; the build's x264 encode is CPU-bound).
    Staged outside <group>_export (balanced_select creates that later). Opportunistic: a staged part is used only if the part
    directory that make_parts builds from balanced_select's export is the same build input (same_part); on a mismatch or a
    failed build the normal build phase builds it. New processes start only while `mem()` leaves room for one more."""

    def __init__(self, run: Path, here: Path, env: dict, multi: set, max_procs: int, mem, per_proc: int = 6 * 2**30, log=print):
        self.root = run / "_early_parts"; shutil.rmtree(self.root, ignore_errors=True)   # a retry (gen_after W=4) starts clean
        self.run, self.here, self.env, self.multi, self.mem, self.per_proc, self.log = run, here, env, multi, mem, per_proc, log
        self.pool = ThreadPoolExecutor(32); self.fut = {}; self.gate = threading.Lock(); self.active = 0
        self.slots = threading.Semaphore(max(1, max_procs)); self.max_procs = max(1, max_procs)   # widen() raises it when render ends

    def submit(self, g: str, cf: str, src: int, keys: list) -> None:
        try:
            self._stage(g, cf, src, keys)
        except Exception as err:              # opportunistic: the normal build phase builds this part
            self.log(f"early part {g} e{src} not staged: {err!r}")

    def _stage(self, g, cf, src, keys):
        gd = self.run / g; d = self.root / g / f"e{src}"; (d / "body").mkdir(parents=True)
        for f in SMALL:
            if (gd / f).exists():
                shutil.copy2(gd / f, d / f)
        for s in ("cache", "candidates"):
            os.symlink(gd.resolve() / s, d / s)
        for k in keys:
            for ext in (".npy", ".json", ".fingerprint"):
                os.link(gd / "body" / f"{src}_{k}{ext}", d / "body" / f"{src}_{k}{ext}")
        self.fut[(g, src)] = self.pool.submit(self._run, g, cf, src, d)

    def _run(self, g, cf, src, d):
        self.slots.acquire()
        self.gate.acquire()                   # RAM admission, one start at a time; the gate reopens 10 s later so the new process shows in mem()
        while True:
            used, lim = self.mem()
            if used + self.per_proc <= lim:
                break
            time.sleep(2)
        self.active += 1; tm = threading.Timer(10, self.gate.release); tm.daemon = True; tm.start(); t0 = time.time()
        try:
            rc = _build_part(self.here, self.env, cf, g, src, d, g in self.multi)
        except Exception as err:              # opportunistic: never fail the run here
            rc = repr(err)
        finally:
            self.active -= 1; self.slots.release()
        self.log(f"early part {g} e{src}: start {t0:.0f} end {time.time():.0f} rc {rc}")
        return round(time.time() - t0, 1) if rc == 0 else None

    def widen(self, n: int) -> None:
        """Render has ended: let up to n staged parts build at once (the normal build phase's process count)."""
        for _ in range(n - self.max_procs):
            self.slots.release()
        self.max_procs = max(self.max_procs, n)

    def running(self) -> int:
        return self.active

    def adopt(self, plan: dict) -> tuple[set, list]:
        """Wait for the staged builds; move each matching one's dataset into its make_parts dir. Returns (adopted, seconds)."""
        done, secs = set(), []
        for g, parts in plan.items():
            for src, d, n in parts:
                f = self.fut.get((g, src))
                if f is None:
                    continue
                s = f.result(); e = self.root / g / f"e{src}"
                if s is not None and same_part(e, d):
                    shutil.move(str(e / "dataset"), str(d / "dataset")); shutil.move(str(e / "build.log"), str(d / "build.log"))
                    done.add((g, src)); secs.append(s)
                else:
                    self.log(f"early part {g} e{src} not used ({'build failed' if s is None else 'input differs'}); rebuilding")
        self.pool.shutdown(); shutil.rmtree(self.root, ignore_errors=True)
        return done, secs


def build_groups(jobs: list[tuple[str, str, Path, str]], here: Path, env: dict, procs: int, log=print, early: EarlyBuilds | None = None) -> None:
    """jobs = [(group, cfg, export_dir, repo_id)]. Runs every (group, source) part through `procs` concurrent
    `sfagen build` processes, biggest part first, then merges each group's parts in source order. early: parts already
    started during render (EarlyBuilds) are adopted instead of rebuilt."""
    plan = {g: make_parts(ex) for g, cf, ex, rid in jobs}
    tasks = sorted(((n, g, cf, src, d) for g, cf, ex, rid in jobs for src, d, n in plan[g]), key=lambda t: -t[0])

    def run(t):
        n, g, cf, src, d = t; t0 = time.time()
        if _build_part(here, env, cf, g, src, d, len(plan[g]) > 1):
            raise RuntimeError(f"build failed: {d}/build.log")
        return round(time.time() - t0, 1)

    staged = set(early.fut) if early else set()
    if early:
        early.widen(procs)
    with ThreadPoolExecutor(max(1, procs - (early.running() if early else 0))) as pool:
        secs = list(pool.map(run, [t for t in tasks if (t[1], t[3]) not in staged]))
    early_secs = []
    if early:
        done, early_secs = early.adopt(plan)
        with ThreadPoolExecutor(max(1, procs)) as pool:
            secs += list(pool.map(run, [t for t in tasks if (t[1], t[3]) in staged - done]))
    log(json.dumps({"parallel_build_parts": len(tasks), "procs": procs, "part_s_max": max(secs, default=0), "part_s_sum": round(sum(secs), 1),
                    "early_parts": len(early_secs), "early_part_s_sum": round(sum(early_secs), 1)}))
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
