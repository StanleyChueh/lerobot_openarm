"""Build real-robot probe episodes that measure the gap between the 3D model and the real OpenArm.

Each episode starts at a real demo's first frame (the rest pose), follows that demo's own recorded right-arm path
(observation.state) to one chosen frame, holds still for HOLD_S, and returns along the same path reversed. The left arm
stays at its rest pose throughout. Perturbation episodes then turn one right-arm joint by a few degrees in the
direction that increases the model's body clearance, and hold there. At every hold the user measures:
  gap     shortest gap from the right gripper (hand or fingers) to the body column, mm
  height  lowest point of the right gripper above the table, mm
This script writes the LeRobot dataset (action = observation.state = command, no cameras), the model's prediction of
both numbers at every hold, and a measurement sheet. The model is driven by the same joint vector the robot gets.
Usage: r09_probe_build.py CONFIG WORK_DIR OUT_DIR"""
import json, shutil, sys
from pathlib import Path

import numpy as np
import pinocchio as pin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "sfagen"))
from sfagen.context import Context  # noqa: E402

FPS, HOLD_S, SETTLE_S, BLEND_S, DEG, SLOW = 30, 20.0, 2.0, 2.0, np.radians(5.0), 2.0
BASES = [(8, 64), (8, 70), (5, 196), (7, 202), (2, 70), (9, 192)]  # model's closest right-arm-to-body frames of the demos
PERTURB_BASE, PERTURB_JOINTS = (8, 64), (1, 2, 3, 4)
COLUMN_Z = (0.30, 0.60)  # body-column section the right hand passes, m in the body frame

cfg, work, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
ctx = Context(cfg, work); r = ctx.robot; R = r.sidx["R"]; L = r.sidx["L"]; gR = r.grip["R"]["state_index"]; gL = r.grip["L"]["state_index"]
table = ctx.table_height
geoms = r.col.geometryObjects; names = [g.name for g in geoms]
gd = pin.GeometryData(r.col)
grip = [i for i, n in enumerate(names) if n.startswith("openarm_right_") and ("hand" in n or "finger" in n)]
right = [i for i, n in enumerate(names) if n.startswith("openarm_right_") and "camera" not in n and not any(k in n for k in ("link0", "link1", "link2"))]
left = [i for i, n in enumerate(names) if n.startswith("openarm_left_")]
body = names.index("openarm_body_link0_0")
V = {i: np.asarray(geoms[i].geometry.vertices()) for i in grip + [body]}
Vb = V[body]; col = Vb[(Vb[:, 2] > COLUMN_Z[0]) & (Vb[:, 2] < COLUMN_Z[1])]
box_lo, box_hi = col.min(0), col.max(0); box_lo[2], box_hi[2] = COLUMN_Z
print(f"column section (body frame) x {1e3*box_lo[0]:.1f}..{1e3*box_hi[0]:.1f}  y {1e3*box_lo[1]:.1f}..{1e3*box_hi[1]:.1f} mm; table z {table:.4f} m")
pairs = {}
cm = r.col.copy(); cm.removeAllCollisionPairs()
for a in right:
    cm.addCollisionPair(pin.CollisionPair(body, a)); pairs[len(pairs)] = ("body", a)
for a in right:
    for b in left:
        cm.addCollisionPair(pin.CollisionPair(min(a, b), max(a, b))); pairs[len(pairs)] = ("left arm", a)
cd = pin.GeometryData(cm)


def model(x):
    """model numbers for one 16-d joint vector: signed gripper-to-column gap (box), mesh distances, gripper height."""
    sp = r.split(x); q = r.q_full({s: sp[s][0] for s in r.arms}, {s: sp["g" + s][0] for s in r.arms})
    pin.updateGeometryPlacements(r.m, r.d, cm, cd, q)
    Mb = cd.oMg[body]; pts = np.vstack([(cd.oMg[i].rotation @ V[i].T).T + cd.oMg[i].translation for i in grip])
    pb = (Mb.rotation.T @ (pts - Mb.translation).T).T; inside = np.all((pb > box_lo) & (pb < box_hi), 1)
    d_out = np.linalg.norm(np.maximum(0, np.maximum(box_lo - pb, pb - box_hi)), axis=1)
    d_in = np.min(np.minimum(pb - box_lo, box_hi - pb), axis=1)
    gap = np.where(inside, -d_in, d_out)
    dist = {k: pin.computeDistance(cm, cd, k).min_distance for k in pairs}
    near = {}
    for k, (what, a) in pairs.items():
        if what not in near or dist[k] < near[what][0]:
            near[what] = (dist[k], names[a])
    lim_ok = all(np.all((sp[s][0] >= r.lo[s] - 1e-6) & (sp[s][0] <= r.hi[s] + 1e-6)) for s in r.arms)
    return dict(column_gap_mm=round(1e3 * float(gap.min()), 1), body_mesh_mm=round(1e3 * near["body"][0], 1), body_part=near["body"][1],
                left_arm_mm=round(1e3 * near["left arm"][0], 1), height_mm=round(1e3 * (float(pts[:, 2].min()) - table), 1), limits_ok=bool(lim_ok))


def ramp(a, b, sec):
    n = int(round(sec * FPS)); s = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    return a[None] + s[:, None] * (b - a)[None]


def path(e, t):
    """rest -> demo e's right-arm path to frame t, played SLOW x slower; left arm and left gripper held at frame 0."""
    st = ctx.src.arrays(e)[0].copy(); p = st[: t + 1].copy(); p[:, L] = st[0, L]; p[:, gL] = st[0, gL]
    u = np.linspace(0, t, int(round(t * SLOW)) + 1)
    return np.stack([np.interp(u, np.arange(t + 1), p[:, k]) for k in range(p.shape[1])], 1)


eps, sheet = [], []
for e, t in BASES:
    p = path(e, t); hold = np.repeat(p[-1:], int((SETTLE_S + HOLD_S) * FPS), 0)
    eps.append((np.vstack([p, hold, p[::-1]]), f"demo {e} frame {t}", p[-1], len(p) + int(SETTLE_S * FPS)))
p = path(*PERTURB_BASE); base = p[-1]; m0 = model(base)
for j in PERTURB_JOINTS:
    best = None
    for sgn in (1, -1):
        x = base.copy(); x[R[j - 1]] += sgn * DEG; m = model(x)
        if m["limits_ok"] and m["height_mm"] > 30 and m["left_arm_mm"] > 30 and (best is None or m["column_gap_mm"] > best[1]["column_gap_mm"]):
            best = (x, m, sgn)
    if best is None or best[1]["column_gap_mm"] < m0["column_gap_mm"] + 5:
        print(f"joint {j}: no safe +-5 deg turn away from the body; skipped"); continue
    x, m, sgn = best
    go = ramp(base, x, BLEND_S); hold = np.repeat(x[None], int((SETTLE_S + HOLD_S) * FPS), 0)
    traj = np.vstack([p, np.repeat(base[None], int(SETTLE_S * FPS), 0), go, hold, go[::-1], p[::-1]])
    eps.append((traj, f"demo {PERTURB_BASE[0]} frame {PERTURB_BASE[1]}, right joint {j} {'+' if sgn > 0 else '-'}5 deg", x,
                len(p) + int((2 * SETTLE_S + BLEND_S) * FPS)))

# safety screen along every episode: model clearance to the left arm and the table, and joint limits
for k, (traj, label, hx, h0) in enumerate(eps):
    ms = [model(x) for x in traj[:: 3]]
    worst_left, worst_h = min(m["left_arm_mm"] for m in ms), min(m["height_mm"] for m in ms)
    assert all(m["limits_ok"] for m in ms), f"episode {k}: joint limit"
    assert worst_left > 20, f"episode {k}: model right-left arm distance {worst_left} mm"
    step = np.abs(np.diff(traj, axis=0))[:, R + L].max()
    mh = model(hx)
    sheet.append(dict(episode=k, label=label, hold_from_s=round(h0 / FPS, 1), hold_to_s=round(h0 / FPS + HOLD_S, 1),
                      length_s=round(len(traj) / FPS, 1), max_step_deg=round(float(np.degrees(step)), 2),
                      path_min_left_arm_mm=worst_left, path_min_height_mm=worst_h, model=mh,
                      command=[round(float(v), 5) for v in hx]))
    print(f"ep{k}: {label:45s} hold {h0/FPS:5.1f}-{h0/FPS+HOLD_S:5.1f}s of {len(traj)/FPS:5.1f}s | model gap {mh['column_gap_mm']:6.1f} mm "
          f"(mesh {mh['body_mesh_mm']:5.1f}, {mh['body_part'][14:]}) height {mh['height_mm']:6.1f} mm | path: left arm >= {worst_left} mm, height >= {worst_h} mm, step <= {np.degrees(step):.2f} deg")

from lerobot.datasets import LeRobotDataset  # noqa: E402

info = json.loads((Path(ctx.cfg["source"]["root"]) / "meta/info.json").read_text())
feat = {k: dict(dtype="float32", shape=[16], names=info["features"][k]["names"]) for k in ("action", "observation.state")}
ds_root = out / "dataset"
if ds_root.exists():
    shutil.rmtree(ds_root)
ds = LeRobotDataset.create("local/openarm_model_gap_probe_v1", FPS, feat, root=ds_root, robot_type="openarm_umeow", use_videos=False)
for traj, label, *_ in eps:
    for x in traj.astype(np.float32):
        ds.add_frame({"action": x, "observation.state": x, "task": label})
    ds.save_episode()
ds.finalize()
(out / "predictions.json").write_text(json.dumps(dict(config=cfg, table_z_m=table, column_box_body_frame_m=[box_lo.round(4).tolist(), box_hi.round(4).tolist()],
                                                      hold_s=HOLD_S, episodes=sheet), indent=1))
print("wrote", ds_root, len(eps), "episodes")
