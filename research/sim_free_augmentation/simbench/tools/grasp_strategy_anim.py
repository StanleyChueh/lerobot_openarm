"""Top-view animation: the can moves from a source demo's start toward the robot body; how each generator places the gripper.
  MimicGen   : transforms the source grasp segment rigidly with the object pose (keeps the source approach direction),
               interpolates transit, keeps the episode only if a simulator rollout succeeds.
  Ours (now) : same object-centric transform (translation, orientation unchanged), exact IK at contact, joint-space
               transit; keeps the episode only if the swept collision certificate passes (20 mm from the body).
  Proposed   : the can is symmetric about its vertical axis, so the grasp yaw is free: choose it per position (fitted on
               the 50 human demos, or by a collision-aware IK over yaw), then IK + the same certificate.
Schematic geometry (cm): body column 6x6 at the origin, can r = 3.7, hand 8 x 17 cm behind the TCP, forearm 24 cm behind.
usage: python -I grasp_strategy_anim.py OUT_DIR   (reads OUT_DIR/grasp_orientation.json)"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon, Rectangle, Circle  # noqa: E402
OUT = Path(sys.argv[1]); G = json.loads((OUT / "grasp_orientation.json").read_text())
X = np.array([g["tcp_xyz_cm"][:2] for g in G]); Y = np.array([g["approach_yaw_deg"] for g in G])
A = np.c_[np.ones(len(X)), X]; coef, *_ = np.linalg.lstsq(A, Y, rcond=None); pred = A @ coef
r2 = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum(); print("approach yaw = %.1f %+.2f x %+.2f y  (deg, cm), R2 = %.2f" % (*coef, r2))
yaw_fit = lambda p: float(coef[0] + coef[1] * p[0] + coef[2] * p[1])  # noqa: E731
src = next(g for g in G if g["episode"] == 3); P0 = np.array(src["tcp_xyz_cm"][:2]); yaw0 = src["approach_yaw_deg"]; P1 = np.array([11.0, 5.0])
COL = np.array([[-3, -3], [3, -3], [3, 3], [-3, 3]], float); MARGIN = 2.0


def gripper(p, yaw):
    a = np.radians(yaw); ap = np.array([np.cos(a), np.sin(a)]); cl = np.array([-ap[1], ap[0]])  # approach, closing axis (x, y)
    hand = [p - ap * 4 + cl * 8.5, p - ap * 4 - cl * 8.5, p - ap * 12 - cl * 8.5, p - ap * 12 + cl * 8.5]
    fore = [p - ap * 12 + cl * 3.2, p - ap * 12 - cl * 3.2, p - ap * 36 - cl * 3.2, p - ap * 36 + cl * 3.2]
    fing = [[p + cl * 4.6, p + cl * 4.6 - ap * 4], [p - cl * 4.6, p - cl * 4.6 - ap * 4]]
    return np.array(hand), np.array(fore), fing


def hits(poly):  # polygon vs (column grown by the margin): separating-axis test on the two convex shapes
    C = np.array([[-3 - MARGIN, -3 - MARGIN], [3 + MARGIN, -3 - MARGIN], [3 + MARGIN, 3 + MARGIN], [-3 - MARGIN, 3 + MARGIN]])
    for P in (poly, C):
        for i in range(4):
            e = P[(i + 1) % 4] - P[i]; n = np.array([-e[1], e[0]])
            if max(poly @ n) < min(C @ n) or max(C @ n) < min(poly @ n): return False
    return True


def draw(ax, p, yaw, title, sub, show_humans=False):
    ax.clear(); ax.set_xlim(22, -16); ax.set_ylim(-8, 42); ax.set_aspect("equal"); ax.grid(color="#eceef2"); ax.set_xticks([]); ax.set_yticks([])
    ax.add_patch(Rectangle((-3 - MARGIN, -3 - MARGIN), 6 + 2 * MARGIN, 6 + 2 * MARGIN, fill=False, ls="--", ec="#9aa3b2", lw=1))
    ax.add_patch(Polygon(COL[:, ::-1], color="#5b6475")); ax.text(0, -6.5, "body column", ha="center", fontsize=8, color="#5b6475")
    if show_humans:
        for (x, y), w in zip(X, Y):
            u = np.array([np.cos(np.radians(w)), np.sin(np.radians(w))]) * 2.5; ax.plot([y - u[1], y], [x - u[0], x], color="#c3c8d2", lw=1)
    hand, fore, fing = gripper(p, yaw); bad = hits(hand) or hits(fore); c = "#d33333" if bad else "#2f5ea8"
    for poly, alpha in ((fore, 0.35), (hand, 0.6)): ax.add_patch(Polygon(poly[:, ::-1], color=c, alpha=alpha))
    for f in fing: ax.plot([f[0][1], f[1][1]], [f[0][0], f[1][0]], color=c, lw=3)
    ax.add_patch(Circle((p[1], p[0]), 3.7, color="#e8a33d", alpha=0.85)); ax.plot([P0[1]], [P0[0]], "k*", ms=9)
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold"); ax.text(21, 40.5, sub, fontsize=8.2, va="top", color="#1d2433")
    ax.text(21, -6.8, ("COLLISION -> episode discarded" if bad else "clear -> episode kept") + f"   yaw {yaw:.0f} deg", fontsize=9, color=c, fontweight="bold")


tmp = Path(tempfile.mkdtemp()); n = 90
for i in range(n + 20):
    s = min(i, n) / n; p = P0 + (P1 - P0) * (0.5 - 0.5 * np.cos(np.pi * s))
    fig, axs = plt.subplots(1, 3, figsize=(15, 6.2)); fig.subplots_adjust(wspace=0.05, left=0.01, right=0.99, top=0.9, bottom=0.02)
    draw(axs[0], p, yaw0, "MimicGen", "object-centric segment transform\n(keeps the source approach direction)\n-> checked by a simulator rollout")
    draw(axs[1], p, yaw0, "Ours (current sfagen)", "same transform: translation, orientation unchanged\nexact IK at contact, joint-space transit\n-> checked by the swept collision certificate")
    draw(axs[2], p, yaw_fit(p), "Proposed: grasp yaw chosen per position", "can is symmetric about its axis -> yaw is free\nyaw from the 50 human demos (grey arrows)\nor collision-aware IK; then the same certificate", show_humans=True)
    fig.suptitle(f"Top view. Can moves from real demo 3's start (star, x {P0[0]:.0f} cm) toward the body (x {p[0]:.1f} cm)", fontsize=11)
    fig.savefig(tmp / f"{i:04d}.png", dpi=80); plt.close(fig)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", str(tmp / "%04d.png"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", str(OUT / "grasp_strategy.mp4")], check=True)
subprocess.run(["cp", str(tmp / f"{n + 10:04d}.png"), str(OUT / "grasp_strategy_last.png")], check=True)
json.dump({"approach_yaw_fit_deg": dict(intercept=coef[0], per_cm_x=coef[1], per_cm_y=coef[2], r2=r2), "source": 3, "target_cm": P1.tolist()}, open(OUT / "grasp_strategy.json", "w"), indent=1)
print("ok")
