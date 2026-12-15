"""Copy of p04_policy/e2e_ghost.py for P0-4 A2: same measurement, v1.4 code path, Context/Recon cached per (group, source demo)
(each source demo is shared by ~10 episodes; uncached it rebuilt the reconstruction 100x on CPU). Validated identical on adjust_bottle.
E2E-50 automatic ghost check (Amendment 3) on the final renders of every selected episode. Usage: e2e_ghost.py TASK_DIR
-> TASK_DIR/ghost_check.json {episodes: [...], n_fail}"""
import sys, json, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_v14/research/sim_free_augmentation/sfagen")
sys.path.insert(0, str(Path(__file__).parent))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen.render import candidate_frames_tw  # noqa: E402
from sfagen.generate import load_candidate  # noqa: E402
from ghost_check import score, THR  # noqa: E402
warnings.filterwarnings("ignore")
T = Path(sys.argv[1]); B = np.load(T / "rigbg.npy"); res = []
cache = {}; out_path = T / (sys.argv[2] if len(sys.argv) > 2 else "ghost_check.json")
sel = json.loads((T / "selection.json").read_text())["selection"]; order = sorted(range(len(sel)), key=lambda i: (sel[i]["group"], sel[i]["source"], i))
res_at = {}
for idx in order:
    r = sel[idx]
    if (r["group"], r["source"]) not in cache:
        ctx = Context(T / f"cfg_{r['group']}.yaml"); cache = {(r["group"], r["source"]): (ctx, Recon(ctx, r["source"], "cpu"))}   # keep one: loop runs grouped by source demo
    ctx, rec = cache[(r["group"], r["source"])]; c = load_candidate(ctx, rec, r["key"])
    i, j, q, g, objs = next(iter(candidate_frames_tw(rec, c)))
    img = np.load(T / r["group"] / "body" / f"{r['source']}_{r['key']}.npy", mmap_mode="r")[0]
    s, _ = score(rec, j, objs, img, B)
    res_at[idx] = ({"group": r["group"], "ep": r["source"], "key": r["key"], "p95": s, "pass": s is None or s <= THR})
res = [res_at[i] for i in range(len(sel))]
out = {"threshold": THR, "episodes": res, "n_fail": sum(not x["pass"] for x in res)}
out_path.write_text(json.dumps(out, indent=1)); print(T.name, "ghost fails", out["n_fail"], "/", len(res))
