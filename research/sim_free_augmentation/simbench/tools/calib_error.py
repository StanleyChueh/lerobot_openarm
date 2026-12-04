"""Camera error of a calibration vs the RoboTwin recorded camera (R16 metric: median reprojection px of a table-height grid).
Usage: calib_error.py CONFIG [aloha|franka]   (camera = CONFIG camera perturbed by WORK/calibration.json params7)"""
import json, sys
from pathlib import Path
import numpy as np, yaml
SB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.camera import Camera  # noqa: E402


def err(cam, T):
    g = np.stack(np.meshgrid(np.linspace(.45, .95, 11), np.linspace(-.35, .35, 15), np.linspace(.74, .90, 3)), -1).reshape(-1, 3)
    ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H); u, _ = cam.project(g)
    return float(np.median(np.linalg.norm(u - ut, axis=1)[vis]))


c = yaml.safe_load(open(sys.argv[1])); rig = sys.argv[2] if len(sys.argv) > 2 else ("franka" if "franka" in c["robot"]["urdf"] else "aloha")
t = json.loads((SB / f"results/r13/{rig}_camera_truth.json").read_text()); T = Camera({"intrinsics": t["intrinsics"], "extrinsics": t})
cal = Path(c["work_dir"]) / "calibration.json"; d = json.loads(cal.read_text()) if cal.exists() else {}
c0 = Camera(c["camera"]); cam = c0.perturbed(d["params7"]) if "params7" in d else c0
print(json.dumps({"initial_px": round(err(c0, T), 2), "calibrated_px": round(err(cam, T), 2), "method": d.get("method"), "refine_rounds": len(d.get("refine", {}).get("rounds", []))}))
