"""Rigs and calibration pools from the datasets alone (no hand-made task list).
A rig = datasets with the same robot_type, the same URDF file (sha256) and the same image keys and shapes (meta/info.json):
the same robot seen by the same cameras. Pools = each rig's sorted tasks taken with a stride (pool k = tasks[k::n], n = ceil(tasks / POOL); compute split
only; every pool calibrates the same rig camera, so the pools also cross-check each other).
Usage: derive_rigs.py OUT_POOLS_TXT URDF DATASET_ROOT [...] [--pool 10]   -> lines "<rig>_pool<k>\t<task> <task> ..." """
import hashlib, json, sys
from pathlib import Path


def rig_key(root, urdf_sha):
    info = json.loads((Path(root) / "meta" / "info.json").read_text())
    cams = sorted((k, tuple(v.get("shape", ()))) for k, v in info["features"].items() if v.get("dtype") in ("video", "image"))
    return json.dumps([info.get("robot_type"), urdf_sha, cams])


def pools(roots, urdf_sha, size):
    rigs = {}
    for r in sorted(roots, key=lambda p: Path(p).name):
        rigs.setdefault(rig_key(r, urdf_sha), []).append(Path(r).name)
    out = []
    for i, (_, tasks) in enumerate(sorted(rigs.items(), key=lambda kv: kv[1][0])):
        n = -(-len(tasks) // size); out += [(f"rig{i}_pool{k}", tasks[k::n]) for k in range(n)]   # stride: every pool spans the task list
    return out


if __name__ == "__main__":
    a = sys.argv[1:]; size = int(a[a.index("--pool") + 1]) if "--pool" in a else 10
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--pool")]
    sha = hashlib.sha256(Path(pos[1]).read_bytes()).hexdigest()
    res = pools(pos[2:], sha, size)
    Path(pos[0]).write_text("".join(f"{p}\t{' '.join(t)}\n" for p, t in res))
    print(len({p.split('_')[0] for p, _ in res}), "rig(s),", len(res), "pools,", sum(len(t) for _, t in res), "tasks")
