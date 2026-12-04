"""Model gap/height at the MEASURED hold angles of the model-gap probe (frozen rule: model recomputed at measured angles).
Right arm = median measured angles over the hold (hold_joints.csv; episode 0 from the measured run ep0_20261201_113436);
left arm = probe dataset observation.state at mid-hold (left stays at rest). Models: v1.0 (lerobot_openarm/model),
rail fix (the pipeline's current OpenArm model, assets/openarm_slide_fix), official enactic v1/default_bimanual @80c6b27.
Per hold and model: min mesh distance right arm (links 3-7, hand, fingers) <-> body, closest pair, R10 column depth of
the right gripper, and lowest right-gripper point above the table (z 0.1997 m, r16_openarm_tracks table fit).
Writes a SEALED json (prints only its sha256 + non-model sanity numbers) so later holds can still be measured blind.
usage: python -I probe_model_predictions.py PROBE_DIR OUT.json"""
import copy, csv, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pinocchio as pin
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.robot import Robot      # noqa: E402

P, out = Path(sys.argv[1]), Path(sys.argv[2])
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", out.parent / "work"); base = ctx.cfg["robot"]
OFF = SB / "simbench/assets/openarm_description_v1_1/official_compare"
TABLE_Z = 0.1997144684541088
def variant(urdf, dirs):
    c = copy.deepcopy(base); c["urdf"] = str(urdf); c["package_dirs"] = [str(d) for d in dirs]; c.pop("collision_attachments", None); return Robot(c, ctx.base)
MODELS = {"v1.0": variant("/home/stanley/Stanley_ws/lerobot_openarm/model/openarm_description.urdf", ["/home/stanley/Stanley_ws/lerobot_openarm/model/meshes"]),
          "railfix_current": variant(base["urdf"], base["package_dirs"]),
          "official": variant("/tmp/claude-1000/-home-stanley-Stanley-ws-lerobot-openarm/0aa6c3ee-22f4-4ade-82e2-5815a84aa9cd/scratchpad/official/official_v1_bimanual_novis.urdf",
                              ["/tmp/claude-1000/-home-stanley-Stanley-ws-lerobot-openarm/0aa6c3ee-22f4-4ade-82e2-5815a84aa9cd/scratchpad/official/pkgs"])}
names = json.loads((P / "dataset/meta/info.json").read_text())["features"]["observation.state"]["names"]
df = pd.read_parquet(P / "dataset/data/chunk-000/file-000.parquet")
holds = list(csv.DictReader(open(P / "results/hold_joints.csv")))
EP0_MEASURED = dict(zip([f"RJ{i}.pos" for i in range(1, 9)], [-0.4126, 0.4515, -0.5243, 1.5482, -0.1169, 0.6788, 0.1143, -1.2312]))  # INTERIM_REPORT, run 113436
R = {"table_z_m": TABLE_Z, "holds": []}; sanity = []
for h in holds:
    e = int(h["episode"]); a, b = map(float, h["hold_s"].split("-")); fr = df[df.episode_index == e].reset_index(drop=True)
    mid = int(round((a + b) / 2 * 30)); row = dict(zip(names, np.asarray(fr["observation.state"][mid], float)))
    cmd = dict(zip(names, np.asarray(fr["action"][mid], float)))
    meas = EP0_MEASURED if e == 0 else {f"RJ{i}.pos": float(h[f"meas_RJ{i}.pos"]) for i in range(1, 9)}
    sanity.append((e, round(max(abs(meas[k] - cmd[k]) for k in meas if k != "RJ8.pos"), 4)))
    row.update(meas); S = np.array([[row[n] for n in names]]); rec = {"episode": e, "mid_frame": mid, "state_used": dict(zip(names, S[0].round(5).tolist())), "models": {}}
    for tag, r in MODELS.items():
        cm = r.col.copy(); cm.removeAllCollisionPairs(); gn = [g.name for g in cm.geometryObjects]
        body = [i for i, s in enumerate(r.col_arm) if s == "B" and "camera" not in gn[i] and "link0" in gn[i] and "openarm_body" in gn[i]]
        arm = [i for i, n in enumerate(gn) if n.startswith("openarm_right_") and not any(k in n for k in ("link0", "link1", "link2"))]
        for i in body:
            for j in arm:
                cm.addCollisionPair(pin.CollisionPair(min(i, j), max(i, j)))
        gd = pin.GeometryData(cm); sp = r.split(S); q = r.q_full({s: sp[s][0] for s in r.arms}, {s: sp["g" + s][0] for s in r.arms})
        pin.computeDistances(r.m, r.d, cm, gd, q); d = [x.min_distance for x in gd.distanceResults]; k = int(np.argmin(d)); pr = cm.collisionPairs[k]
        W = lambda i: np.asarray(cm.geometryObjects[i].geometry.vertices()) @ gd.oMg[i].rotation.T + gd.oMg[i].translation  # noqa: E731
        grip = [i for i in arm if "hand" in gn[i] or "finger" in gn[i]]; G = np.vstack([W(i) for i in grip])
        col = [i for i in body if W(i)[:, 2].min() < .30 and W(i)[:, 2].max() > .60]; C = np.vstack([W(i) for i in col]); Cz = C[(C[:, 2] > .3) & (C[:, 2] < .6)]; C = Cz if len(Cz) else C
        lo, hi = C.min(0), C.max(0); ins = np.all((G[:, :2] > lo[:2]) & (G[:, :2] < hi[:2]), 1)
        depth = float(np.where(ins, -np.min(np.minimum(G[:, :2] - lo[:2], hi[:2] - G[:, :2]), 1), np.linalg.norm(np.maximum(0, np.maximum(lo[:2] - G[:, :2], G[:, :2] - hi[:2])), axis=1)).min())
        rec["models"][tag] = {"min_mesh_dist_mm": round(1e3 * float(d[k]), 1), "closest": [gn[pr.first], gn[pr.second]],
                              "column_depth_mm": round(1e3 * depth, 1), "gripper_lowest_above_table_mm": round(1e3 * (float(G[:, 2].min()) - TABLE_Z), 1)}
    R["holds"].append(rec)
out.write_text(json.dumps(R, indent=1)); print("sealed:", out, "sha256", hashlib.sha256(out.read_bytes()).hexdigest())
print("sanity (episode, max |measured - commanded| right arm joints, rad):", sanity)
