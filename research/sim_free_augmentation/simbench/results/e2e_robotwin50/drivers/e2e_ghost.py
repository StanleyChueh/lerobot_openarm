"""E2E-50 automatic ghost check (Amendment 3) on the final renders of every selected episode. Usage: e2e_ghost.py TASK_DIR
-> TASK_DIR/ghost_check.json {episodes: [...], n_fail}"""
import sys, json, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/sfagen")
sys.path.insert(0, str(Path(__file__).parent))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen.render import candidate_frames_tw  # noqa: E402
from sfagen.generate import load_candidate  # noqa: E402
from ghost_check import score, THR  # noqa: E402
warnings.filterwarnings("ignore")
T = Path(sys.argv[1]); B = np.load(T / "rigbg.npy"); res = []
for r in json.loads((T / "selection.json").read_text())["selection"]:
    ctx = Context(T / f"cfg_{r['group']}.yaml"); rec = Recon(ctx, r["source"], "cpu"); c = load_candidate(ctx, rec, r["key"])
    i, j, q, g, objs = next(iter(candidate_frames_tw(rec, c)))
    img = np.load(T / r["group"] / "body" / f"{r['source']}_{r['key']}.npy", mmap_mode="r")[0]
    s, _ = score(rec, j, objs, img, B)
    res.append({"group": r["group"], "ep": r["source"], "key": r["key"], "p95": s, "pass": s is None or s <= THR})
out = {"threshold": THR, "episodes": res, "n_fail": sum(not x["pass"] for x in res)}
(T / "ghost_check.json").write_text(json.dumps(out, indent=1)); print(T.name, "ghost fails", out["n_fail"], "/", len(res))
