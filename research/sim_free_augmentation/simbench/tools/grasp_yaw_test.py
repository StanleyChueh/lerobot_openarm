"""Real-geometry test of the proposal: at the GRASP pose only (not the whole path), move the can from source demo S's
start toward the body and solve the sfagen IK (plan.ik, damped least squares) for the right arm, (a) keeping the source
grasp orientation (MimicGen / current sfagen) and (b) rotating the grasp about the can's vertical axis to the yaw the
50 human demos use there (fit from grasp_orientation.json). Rail-fix model; clearance = min mesh distance right arm
(links 3-7, hand, fingers) <-> body; IK residual reported. Animation (top view of the real link hulls) + a grid test over
all near-body proposed can positions. usage: python -I grasp_yaw_test.py OUT_DIR [SOURCE=3]"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pinocchio as pin, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.plan import ik  # noqa: E402
OUT = Path(sys.argv[1]); SRC = int(sys.argv[2]) if len(sys.argv) > 2 else 3
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", OUT / "work"); r = ctx.robot
fit = json.loads((OUT / "grasp_strategy.json").read_text())["approach_yaw_fit_deg"]
yaw_h = lambda p: fit["intercept"] + fit["per_cm_x"] * 100 * p[0] + fit["per_cm_y"] * 100 * p[1]  # noqa: E731  (p in m)
cm = r.col.copy(); cm.removeAllCollisionPairs(); gn = [g.name for g in cm.geometryObjects]
body = [i for i, s in enumerate(r.col_arm) if s == "B" and "openarm_body" in gn[i]]
arm = [i for i, n in enumerate(gn) if n.startswith("openarm_right_") and not any(k in n for k in ("link0", "link1", "link2"))]
for i in body:
    for j in arm: cm.addCollisionPair(pin.CollisionPair(min(i, j), max(i, j)))
gd = pin.GeometryData(cm)
S, _ = ctx.src.arrays(SRC); sp = r.split(S); o = sp["gR"]; t = int(np.flatnonzero(np.maximum.accumulate(o > 0.7) & (o < 0.5))[0])
qs = {a: sp[a][t].copy() for a in r.arms}; gs = {a: sp["g" + a][t] for a in r.arms}
r.fk(qs, gs); T0 = r.frame(r.tcp["R"]); p0 = T0[:3, 3].copy()
a0 = T0[:3, 2]; yaw0 = float(np.degrees(np.arctan2(a0[1], a0[0])))
lo, hi = r.lo["R"], r.hi["R"]


def solve(p, dyaw, qw):
    Rz = pin.rpy.rpyToMatrix(0, 0, np.radians(dyaw)); T = T0.copy(); T[:3, :3] = Rz @ T0[:3, :3]
    T[:3, 3] = np.r_[p, p0[2]] + Rz @ (T0[:3, 3] - p0); q = ik(r, "R", T, qw, qs, lo, hi, iters=300)
    qa = dict(qs); qa["R"] = q; x = r.q_full(qa, gs); pin.framesForwardKinematics(r.m, r.d, x)
    err = pin.log6(r.d.oMf[r.tcp["R"]].inverse() * pin.SE3(T[:3, :3], T[:3, 3])).vector
    pin.computeDistances(r.m, r.d, cm, gd, x); d = min(z.min_distance for z in gd.distanceResults)
    return q, 1e3 * d, 1e3 * float(np.linalg.norm(err[:3])), float(np.degrees(np.linalg.norm(err[3:])))


def hulls(q):
    qa = dict(qs); qa["R"] = q; r.fk(qa, gs); out = []
    for n, s, P in r.link_points():
        if s == "B": P = P[(P[:, 2] > 0.20) & (P[:, 2] < 0.65)]  # body at arm height only (not the floor plate)
        if len(P) >= 3 and (s == "B" or (s == "R" and not any(k in n for k in ("link0", "link1")))):
            try: out.append((s, n, P[ConvexHull(P[:, :2]).vertices][:, :2]))
            except Exception: pass
    return out


# ---- animation: from the source start toward the body
target = np.array([0.125, 0.06]); n = 70; qa_, qb_ = qs["R"].copy(), qs["R"].copy(); tmp = Path(tempfile.mkdtemp()); trace = []
for i in range(n + 15):
    s = min(i, n) / n; p = p0[:2] + (target - p0[:2]) * (0.5 - 0.5 * np.cos(np.pi * s))
    qa_, da, ea, ra = solve(p, 0.0, qa_); dy = yaw_h(p) - yaw0; qb_, db, eb, rb = solve(p, dy, qb_); trace.append(dict(x_cm=100 * p[0], keep_mm=da, rot_mm=db, rot_dyaw=dy, keep_ik_mm=ea, rot_ik_mm=eb))
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 6.4)); fig.subplots_adjust(wspace=0.04, left=0.02, right=0.98, top=0.86, bottom=0.03)
    for ax, q, d, e, title in ((axs[0], qa_, da, ea, f"MimicGen / current sfagen: keep demo {SRC}'s grasp yaw ({yaw0:.0f} deg)"),
                               (axs[1], qb_, db, eb, f"Proposed: grasp yaw from the human demos ({yaw0 + dy:.0f} deg)")):
        c = "#d33333" if d < 0.5 else ("#e8a33d" if d < 20 else "#2f5ea8")
        for sd, nm, H in hulls(q):
            ax.add_patch(Polygon(H[:, ::-1], closed=True, fc=("#5b6475" if sd == "B" else c), alpha=(0.85 if sd == "B" else 0.45), ec="none"))
        ax.add_patch(plt.Circle((p[1], p[0]), 0.037, color="#e8a33d", alpha=0.9)); ax.plot([p0[1]], [p0[0]], "k*", ms=10)
        ax.set_xlim(0.30, -0.30); ax.set_ylim(-0.12, 0.45); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(title, fontsize=10.5, loc="left", fontweight="bold")
        ax.text(0.29, -0.105, ("INSIDE the body" if d < 0.5 else f"{d:.0f} mm from the body") + (" -> rejected (< 20 mm)" if d < 20 else " -> passes 20 mm") + f"   IK error {e:.1f} mm",
                fontsize=9.5, color=c, fontweight="bold")
    fig.suptitle(f"Real OpenArm model, top view, right arm at the GRASP. Can (orange) moves from demo {SRC}'s grasp (star) to x {100 * p[0]:.1f} cm, y {100 * p[1]:.1f} cm", fontsize=10.5)
    fig.savefig(tmp / f"{i:04d}.png", dpi=80); plt.close(fig)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", str(tmp / "%04d.png"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", str(OUT / f"grasp_yaw_src{SRC}.mp4")], check=True)
subprocess.run(["cp", str(tmp / f"{n + 10:04d}.png"), str(OUT / f"grasp_yaw_src{SRC}_last.png")], check=True)
# ---- grid: every proposed can position within 21 cm of the body, from this source, both strategies (grasp pose only)
cfg = yaml.safe_load((SB / "simbench/configs/r10/openarm_pringles_railfix.yaml").read_text()); P = np.array(cfg["variations"]["object_targets"]["positions_xy_m"])
grid = []
for p in P[P[:, 0] < 0.21]:
    qa1, d1, e1, _ = solve(p, 0.0, qs["R"]); qb1, d2, e2, _ = solve(p, yaw_h(p) - yaw0, qs["R"])
    grid.append(dict(p_cm=(100 * p).round(1).tolist(), keep_mm=round(d1, 1), keep_ik_mm=round(e1, 2), rot_mm=round(d2, 1), rot_ik_mm=round(e2, 2), dyaw=round(yaw_h(p) - yaw0, 1)))
ok = lambda d, e: d >= 20 and e <= 1.0  # noqa: E731
summ = dict(source=SRC, source_grasp_cm=(100 * p0).round(1).tolist(), source_yaw_deg=yaw0, n_near_positions=len(grid),
            pass_keep=sum(ok(g["keep_mm"], g["keep_ik_mm"]) for g in grid), pass_rot=sum(ok(g["rot_mm"], g["rot_ik_mm"]) for g in grid),
            inside_keep=sum(g["keep_mm"] < 0.5 for g in grid), inside_rot=sum(g["rot_mm"] < 0.5 for g in grid))
json.dump(dict(summary=summ, grid=grid, trace=trace), open(OUT / f"grasp_yaw_src{SRC}.json", "w"), indent=1); print(json.dumps(summ))
