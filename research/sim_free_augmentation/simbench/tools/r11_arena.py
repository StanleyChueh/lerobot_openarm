"""R11 even arena coverage for RoboTwin tasks (v04 method generation; only where targets go and what is selected change).

Arena = the area where the task itself spawns the moved object (configs/robotwin/arenas.yaml, from RoboTwin envs code),
mapped to the sfagen robot frame and cut into the selector's 3 cm cells (a cell belongs to the arena if any 5 mm sample
of the spawn area falls in it).
  cells    TASK OUT.json                 arena cells (robot frame) -> balanced_select.py --arena
  coverage TASK TASK_DIR [Q]             per arena cell: real demos + passing rendered candidates; holes
  fill     TASK TASK_DIR [Q]             for every arena cell with real + candidates < Q: 4 extra targets at cell centre
                                         +-1 cm (inside the arena), one fill config per episode group (object targets
                                         only; same rules/gates; recon cache, rig files copied from the group dir)
Usage: r11_arena.py {cells|coverage|fill} TASK ... (TASK_DIR = RUN/<task>, holding one dir per group)"""
import collections, copy, json, os, shutil, sys
from pathlib import Path

import numpy as np, yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parents[1]; C = Path(os.environ.get("SFAGEN_RT_CONFIGS", HERE / "configs/robotwin")); STEP = 0.03  # R13: robot config dir
A = yaml.safe_load((HERE / "configs/robotwin/arenas.yaml").read_text())  # spawn areas: task-level, same frame for every robot
_p = np.array(A["robot_pose"], float); ROT = Rotation.from_quat(_p[3:], scalar_first=True).as_matrix()[:2, :2]; BASE = _p[:2]
to_world = lambda xy: np.atleast_2d(xy) @ ROT.T + BASE  # noqa: E731  (robot frame -> world, yaw only)
to_robot = lambda xy: (np.atleast_2d(xy) - BASE) @ ROT  # noqa: E731
cell = lambda p: tuple(int(v) for v in np.round(np.asarray(p, float) / STEP))  # noqa: E731  (same as balanced_select)


def inside(task, w):
    a = A["tasks"][task]; w = np.atleast_2d(w)
    box = lambda b: (w[:, 0] >= b[0][0]) & (w[:, 0] <= b[0][1]) & (w[:, 1] >= b[1][0]) & (w[:, 1] <= b[1][1])  # noqa: E731
    ok = np.any([box(b) for b in a["boxes"]], 0)
    for b in a.get("exclude_boxes", []):
        ok &= ~box(b)
    for cx, cy, r in a.get("exclude_discs", []):
        ok &= np.hypot(w[:, 0] - cx, w[:, 1] - cy) >= r
    return ok


def arena_cells(task):
    lo = np.min([b for b in A["tasks"][task]["boxes"]], 0)[:, 0]; hi = np.max([b for b in A["tasks"][task]["boxes"]], 0)[:, 1]
    g = np.stack(np.meshgrid(*[np.arange(l, h + 1e-9, .005) for l, h in zip(lo, hi)]), -1).reshape(-1, 2)
    return sorted({cell(p) for p in to_robot(g[inside(task, g)])})


def groups(task):
    return sorted(p.stem[len(task) + 1:] for p in C.glob(f"{task}_*.yaml") if p.stem != f"{task}_base")


def counts(task, tdir):
    cfg = yaml.safe_load((C / f"{task}_{groups(task)[0]}.yaml").read_text())
    src = {int(k): np.array(v) for k, v in cfg["variations"]["object_targets"]["source_positions_xy_m"].items()}
    real = collections.Counter(cell(p) for p in src.values()); cand = collections.Counter()
    for g in sorted(p for p in tdir.iterdir() if p.is_dir() and (p / "candidates").exists() and not p.name.endswith("_export")):
        for cj in sorted((g / "candidates").glob("ep*/checks.json")):
            e = int(cj.parent.name[2:])
            for k, v in json.loads(cj.read_text()).items():
                if v["pass"] and (g / "body" / f"{e}_{k}.json").exists():
                    moved = v["family"] in ("object_workspace", "object_position")
                    cand[cell(src[e] + np.asarray(v["shift_m"][:2]) if moved else src[e])] += 1
    return src, real, cand


def coverage(task, tdir, Q):
    cells = arena_cells(task); src, real, cand = counts(task, tdir)
    full = [c for c in cells if real[c] + cand[c] >= Q]; part = [c for c in cells if 0 < real[c] + cand[c] < Q]
    hole = [c for c in cells if real[c] + cand[c] == 0]
    out = dict(task=task, Q=Q, arena_cells=len(cells), cells_reaching_Q=len(full), cells_below_Q=len(part), empty_cells=len(hole),
               candidates_in_arena=sum(cand[c] for c in cells), candidates_outside_arena=sum(n for c, n in cand.items() if c not in set(cells)),
               max_possible_selection=sum(min(Q, real[c] + cand[c]) - min(Q, real[c]) for c in cells))
    return out, cells, real, cand


if __name__ == "__main__":
    cmd, task = sys.argv[1:3]
    if cmd == "cells":
        Path(sys.argv[3]).write_text(json.dumps({"task": task, "step": STEP, "cells": arena_cells(task)})); print(len(arena_cells(task)), "cells")
    elif cmd in ("coverage", "fill"):
        tdir = Path(sys.argv[3]).resolve(); Q = int(sys.argv[4]) if len(sys.argv) > 4 else 2
        out, cells, real, cand = coverage(task, tdir, Q); print(json.dumps(out))
        if cmd == "fill":
            need = [c for c in cells if real[c] + cand[c] < Q]
            pts = [np.array(c) * STEP + d for c in need for d in ((-.01, -.01), (-.01, .01), (.01, -.01), (.01, .01))]
            pts = [p for p in pts if inside(task, to_world(p))[0] and cell(p) in set(need)]
            for g in groups(task):
                cfg = yaml.safe_load((C / f"{task}_{g}.yaml").read_text()); gd = tdir / g; fd = tdir / f"{g}_fill"
                assert not fd.exists(), fd
                fd.mkdir(); shutil.copytree(gd / "cache", fd / "cache")
                for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
                    shutil.copy2(gd / f, fd / f)
                f = copy.deepcopy(cfg); f["work_dir"] = str(fd)
                f["variations"] = {"object_targets": {**cfg["variations"]["object_targets"], "positions_xy_m": [[round(float(x), 4) for x in p] for p in pts]}}
                f["r11_fill"] = {"rule": f"arena cells with real + candidates < Q={Q}: 4 targets at cell centre +-1 cm inside the spawn area", "cells": len(need), "targets": len(pts)}
                (C / "r11").mkdir(exist_ok=True); (C / "r11" / f"{task}_{g}_fill.yaml").write_text(yaml.safe_dump(f, sort_keys=False))
                print(task, g, "fill targets", len(pts), "in", len(need), "cells")
