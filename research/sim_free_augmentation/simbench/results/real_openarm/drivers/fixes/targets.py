"""CYL: F1 shift vectors (source 8) added to the source-8 can position reconstructed with the cylinder proxy."""
import json, numpy as np
F = "/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/real_openarm/"
f1 = json.load(open(F + "f1/gen/run/pringles_v01/lazy_selection.json"))["selection"]
old = json.loads(str(np.load(F + "run_f1/setup_pringles_v01/R/cache/recon_ep8.npz", allow_pickle=True)["objects"]))[0]["table"]
new = json.loads(str(np.load(F + "run_cyl/setup_pringles_v01/R/cache/recon_ep8.npz", allow_pickle=True)["objects"]))[0]["table"]
o, n = np.asarray(old)[:2, 3], np.asarray(new)[:2, 3]
pos = [[round(float(p["pos"][0] - o[0] + n[0]), 6), round(float(p["pos"][1] - o[1] + n[1]), 6)] for p in f1]
json.dump(pos, open(F + "cyl/targets.json", "w")); print("source 8 old", o.round(3), "new", n.round(3))
