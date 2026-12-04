"""R16: camera from `calibrate --tracks` alone (no --search, no refine) vs the recorded camera, per task and intrinsics mode.
Writes only into OUT_DIR/<name>_<mode>/ (scratch work dirs).  Usage: r16_tracks_eval.py OUT_DIR NAME:TRUTH_JSON ..."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.camera import Camera  # noqa: E402
from sfagen import track_calib  # noqa: E402

OUT = Path(sys.argv[1]); res = {}
for arg in sys.argv[2:]:
    name, tj = arg.split(":"); tj = json.loads(Path(tj).read_text()) if tj != "-" else None
    for mode in ("trusted", "fit"):
        w = OUT / f"{name}_{mode}"; w.mkdir(parents=True, exist_ok=True); (w / "calibration.json").unlink(missing_ok=True)
        ctx = Context(str(SB / f"configs/r15/{name}.yaml"), str(w)); ctx.cfg.setdefault("calibration", {}).update(intrinsics=mode, track_max=600, track_samples=200, track_starts=3, track_nfev=60)   # light settings
        t0 = time.time(); rep = track_calib.run(ctx, log=lambda *a: None); cam = ctx.cam0.perturbed(rep["params7"]); r = {"track": rep, "s": time.time() - t0}
        if tj:
            T = Camera({"intrinsics": tj["intrinsics"], "extrinsics": tj})
            g = np.stack(np.meshgrid(np.linspace(0.45, 0.95, 11), np.linspace(-0.35, 0.35, 15), np.linspace(0.74, 0.90, 3)), -1).reshape(-1, 3)
            ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H)
            for k, c in (("guess", ctx.cam0), ("tracks", cam)):
                u, _ = c.project(g); e = np.linalg.norm(u - ut, axis=1)[vis]
                r[k] = {"reproj_px_median": float(np.median(e)), "centre_err_cm": float(100 * np.linalg.norm(c.t - T.t)),
                        "rot_err_deg": float(np.degrees(Rot.from_matrix(c.R.T @ T.R).magnitude())), "focal_ratio": float(c.K[0, 0] / T.K[0, 0])}
        res[f"{name}_{mode}"] = r; print(name, mode, json.dumps({k: v for k, v in r.items() if k != "track"}), flush=True)
        (OUT / "tracks_eval.json").write_text(json.dumps(res, indent=1))
