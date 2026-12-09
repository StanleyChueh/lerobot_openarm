"""Rig table plane (fix T1, like the per-rig camera R16): median of the free-fit box bottoms (object_fit support_plane
free_bottom of boxes whose bottom was free, i.e. not equal to the table rule) over every demo of the given setup dirs.
Writes {"z", "n", "p10", "p90", "rule", "sources"} -> OUT_JSON (copied into work dirs as table_height.json).
Usage: rig_table.py OUT_JSON SETUP_DIR [SETUP_DIR ...]"""
import json, sys
from pathlib import Path
import numpy as np


def free_bottoms(setup):
    out = []
    for f in sorted(Path(setup).glob("*/cache/recon_ep*.npz")):
        info = json.loads(str(np.load(f, allow_pickle=True)["info"])); tab = info["table"]["z"]
        for fi in info.get("object_fit", {}).values():
            fb = (fi.get("support_plane") or {}).get("free_bottom")
            if fb is not None and abs(fb - tab) > 1e-6:      # equal to the table rule = bottom was not free
                out.append(float(fb))
    return out


if __name__ == "__main__":
    zs = {s: free_bottoms(s) for s in sys.argv[2:]}; allz = np.array([z for v in zs.values() for z in v])
    assert len(allz) >= 10, f"too few free bottoms: {len(allz)}"
    r = {"z": float(np.median(allz)), "n": int(len(allz)), "p10": float(np.percentile(allz, 10)), "p90": float(np.percentile(allz, 90)),
         "rule": "rig table plane: median free-fit box bottom (fix T1)", "sources": {Path(s).name: len(v) for s, v in zs.items()}}
    Path(sys.argv[1]).write_text(json.dumps(r, indent=1)); print(json.dumps(r))
