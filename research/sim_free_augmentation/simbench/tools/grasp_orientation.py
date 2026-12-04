"""How do humans grasp the can near the robot body? Real OpenArm Pringles demos (50: ethanCSL/openarm_pringles_lerobot_real_v00
@2c1bc860; the 10 sources are its first 10). At the first gripper close of the picking arm (the arm that closes first): TCP
position (FK of the measured joints, rail-fix model) ~ can position, the finger closing axis and the approach axis
(tool z) in the world, the wrist joints, and the distance to the body column. Writes grasp_orientation.json + figures.
usage: python -I grasp_orientation.py OUT_DIR"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path.home() / ".cache/huggingface/hub/datasets--ethanCSL--openarm_pringles_lerobot_real_v00/snapshots/2c1bc860347c44fc0fbae7567469d36ee49baa8d"
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", OUT / "work"); r = ctx.robot
df = pd.read_parquet(ROOT / "data/chunk-000/file-000.parquet")
rows = []
for e, g in df.groupby("episode_index"):
    S = np.stack(g.sort_values("frame_index")["observation.state"].to_numpy()); sp = r.split(S); ev = {}
    for s in r.arms:
        o = sp["g" + s]; was_open = np.maximum.accumulate(o > 0.7); c = np.flatnonzero(was_open & (o < 0.5))
        ev[s] = int(c[0]) if len(c) else None
    s = min((a for a in r.arms if ev[a] is not None), key=lambda a: ev[a]); t = ev[s]
    r.fk({a: sp[a][t] for a in r.arms}, {a: sp["g" + a][t] for a in r.arms}); T = r.frame(r.tcp[s])
    fa = r.finger_axis(s); fa = fa / np.linalg.norm(fa); appr = T[:3, 2]
    p = T[:3, 3]; d_col = float(np.linalg.norm(np.maximum(0, np.abs(p[:2]) - 0.03)))  # to the 60 mm column (xy)
    rows.append(dict(episode=int(e), source10=bool(e < 10), arm=s, grasp_frame=t, tcp_xyz_cm=(100 * p).round(1).tolist(),
                     dist_to_column_cm=round(100 * d_col, 1), finger_axis_yaw_deg=round(float(np.degrees(np.arctan2(fa[1], fa[0]))) % 180, 1),
                     approach_xyz=appr.round(3).tolist(), approach_down_deg=round(float(np.degrees(np.arcsin(-appr[2]))), 1),
                     approach_yaw_deg=round(float(np.degrees(np.arctan2(appr[1], appr[0]))), 1),
                     wrist_deg={f"J{j + 1}": round(float(np.degrees(sp[s][t][j])), 1) for j in (4, 5, 6)}))
R = pd.DataFrame(rows); (OUT / "grasp_orientation.json").write_text(json.dumps(rows, indent=1))
print(R[["episode", "arm", "tcp_xyz_cm", "dist_to_column_cm", "finger_axis_yaw_deg", "approach_yaw_deg", "approach_down_deg"]].to_string())
X = np.array([r_["tcp_xyz_cm"] for r_ in rows]); yaw = R.finger_axis_yaw_deg.to_numpy(); ay = R.approach_yaw_deg.to_numpy(); dn = R.approach_down_deg.to_numpy()
near = X[:, 0] < 21
print("\ncorrelation with forward distance x: finger-axis yaw r=%.2f, approach yaw r=%.2f, approach down r=%.2f" % (np.corrcoef(X[:, 0], yaw)[0, 1], np.corrcoef(X[:, 0], ay)[0, 1], np.corrcoef(X[:, 0], dn)[0, 1]))
print("near body (x < 21 cm): n=%d  finger yaw median %.0f deg, approach yaw median %.0f, down %.0f" % (near.sum(), np.median(yaw[near]), np.median(ay[near]), np.median(dn[near])))
print("farther  (x >= 21 cm): n=%d  finger yaw median %.0f deg, approach yaw median %.0f, down %.0f" % ((~near).sum(), np.median(yaw[~near]), np.median(ay[~near]), np.median(dn[~near])))
fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.15, 1, 1], "wspace": 0.3})
a = axs[0]; a.add_patch(plt.Rectangle((-3, -3), 6, 6, color="#5b6475", alpha=0.6)); a.text(0, -4.6, "body column", ha="center", fontsize=8)
for (x, y, _), w, src in zip(X, yaw, R.source10):
    u = np.array([np.cos(np.radians(w)), np.sin(np.radians(w))]) * 2.2
    a.plot([y - u[1], y + u[1]], [x - u[0], x + u[0]], color="#d33333" if x < 21 else "#2f5ea8", lw=2.2, alpha=0.9)
    a.scatter([y], [x], s=18, c="k" if src else "#9aa3b2", zorder=3)
a.set_aspect("equal"); a.invert_xaxis(); a.set_xlabel("y (cm, robot left ->)"); a.set_ylabel("x (cm, forward from the body)"); a.grid(color="#e6e8ec")
a.set_title("grasp position + finger closing axis (top view)\nblack dot = one of the 10 sources, red = within 21 cm", fontsize=9, loc="left")
for ax_, v, lab in ((axs[1], yaw, "finger closing axis yaw (deg, 0 = along x)"), (axs[2], ay, "approach direction yaw (deg)")):
    ax_.scatter(X[:, 0], v, c=np.where(X[:, 0] < 21, "#d33333", "#2f5ea8"), s=26); ax_.set_xlabel("can distance forward from the body, x (cm)"); ax_.set_ylabel(lab); ax_.grid(color="#e6e8ec")
    for s_ in ("top", "right"): ax_.spines[s_].set_visible(False)
fig.savefig(OUT / "grasp_orientation.png", dpi=110, bbox_inches="tight"); print("saved")
