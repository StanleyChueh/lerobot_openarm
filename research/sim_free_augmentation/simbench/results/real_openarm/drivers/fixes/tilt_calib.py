"""T10 diagnostic (PROTOCOL 18:45): make the body camera look THETA deg less downward (R' = R_fit @ Rx, sign chosen so the
optical axis rises), position + focal unchanged. Usage: tilt_calib.py THETA CFG_YAML (rewrites the calibration.json of its work dir)."""
import json, sys, numpy as np, pinocchio as pin, yaml
sys.path.insert(0, "/home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/sfagen")
from sfagen.camera import Camera
th = np.radians(float(sys.argv[1])); cfg = yaml.safe_load(open(sys.argv[2])); prior = Camera(cfg["camera"])
f = __import__("pathlib").Path(cfg["work_dir"]) / "calibration.json"; d = json.load(open(f)); p = np.asarray(d["params7"], float)
down = lambda c: np.degrees(np.arcsin(-c.R[2, 2]))   # optical axis angle below horizontal
fit = prior.perturbed(p); best = None
for s in (1, -1):
    Rx = pin.exp3(np.array([s * th, 0, 0])); q = p.copy(); q[:3] = pin.log3(pin.exp3(p[:3]) @ Rx); c = prior.perturbed(q)
    if down(c) < down(fit) and (best is None or down(c) < down(best[1])): best = (q, c)
q, c = best
assert abs((down(fit) - down(c)) - np.degrees(th)) < 1.0, (down(fit), down(c))   # it is a pure 10 deg pitch, not a roll
assert np.allclose(c.t, fit.t) and np.isclose(c.K[0, 0], fit.K[0, 0])
json.dump({**d, "params7": q.tolist(), "t10_tilt_deg": float(sys.argv[1]), "params7_fitted": p.tolist()}, open(f, "w"), indent=1)
print(f, "down %.1f -> %.1f deg" % (down(fit), down(c)))
