"""Paper charts for the method section (method/*.pdf|png). CPU only, nothing re-run:
  fig_camera   R15 per-task camera error vs the R16 rig camera (numbers from results/r16/index.html)
  fig_motion   offset weight w(t), joint-space Hermite blend, retiming tau(n): drawn by the pipeline's OWN functions
               (sfagen.plan.smoothstep/_hermite, sfagen.workspace_plan.time_map) on an illustrative phase layout
  fig_render   render PSNR vs simulator truth, 4 variants (R16 bench, handover, 134 pairs)
Run: .venv/bin/python -I method_figs.py (needs pinocchio for the sfagen import)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent; OUT = H / "method"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(H.parents[2] / "sfagen"))
from sfagen.plan import smoothstep, _hermite          # noqa: E402
from sfagen.workspace_plan import time_map            # noqa: E402

BLUE, ORANGE, GRAY, INK, MUTED = "#2f5ea8", "#c0631a", "#9aa3b2", "#1d2433", "#5b6475"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e8ec",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig)


# ---- camera: R15 per-task refine vs one camera per rig (R16) ---------------------------------------------------------------
tasks = ["handover_block", "move_can_pot", "pick_dual_bottles", "place_container_plate", "place_empty_cup", "stack_blocks_three", "stack_blocks_two"]
r15 = [3.4, 7.9, 2.3, 4.8, 4.5, 2.6, 3.3]                              # px, results/r16/index.html (R15 column)
fig, ax = plt.subplots(figsize=(3.4, 1.9))
y = np.arange(len(tasks))
ax.barh(y, r15, height=0.55, color=GRAY, edgecolor="white", linewidth=1)
for yi, v in zip(y, r15):
    ax.text(v - 0.12, yi, f"{v:.1f}", va="center", ha="right", color="white", fontsize=6.3, fontweight="bold")
ax.axvline(1.0, color=BLUE, lw=2); ax.text(1.08, -0.85, "R16 rig camera: 1.0 px (all 7)", color=INK, fontsize=6.5)
ax.axvline(5.0, color=ORANGE, lw=1.2, ls="--"); ax.text(5.08, 6.45, "gate 5 px", color=INK, fontsize=6.5)
ax.set_yticks(y, [t.replace("_", " ") for t in tasks]); ax.invert_yaxis(); ax.set_xlim(0, 9); ax.set_ylim(6.7, -1.2)
ax.set_xlabel("median reprojection error vs recorded camera (px)"); ax.grid(axis="y", visible=False)
ax.set_title("Per-task camera (R15, gray) vs one camera per rig (R16)", fontsize=7.5, color=INK, loc="left")
save(fig, "fig_camera")

# ---- motion: w(t), joint blend, time map --------------------------------------------------------------------------------
m = {"t_motion": 10, "t_approach": 45, "t_grasp": 60, "t_rejoin": 100}   # illustrative phase layout (frames)
T = 140; t = np.arange(T, dtype=float)
w = np.zeros(T)
a = (t >= m["t_motion"]) & (t < m["t_approach"]); w[a] = smoothstep((t[a] - m["t_motion"]) / (m["t_approach"] - m["t_motion"]))
w[(t >= m["t_approach"]) & (t <= m["t_grasp"] + 10)] = 1
b = (t > m["t_grasp"] + 10) & (t < m["t_rejoin"]); w[b] = 1 - smoothstep((t[b] - m["t_grasp"] - 10) / (m["t_rejoin"] - m["t_grasp"] - 10))
fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.75), gridspec_kw={"wspace": 0.5})
ax = axs[0]; ax.plot(t, w, color=BLUE)
for x, lab, ha in ((m["t_motion"], "$t_m$", "center"), (m["t_approach"], "$t_a$", "center"), (m["t_grasp"], "$t_g$", "left"), (m["t_rejoin"], "$t_r$", "center")):
    ax.axvline(x, color=GRAY, lw=0.8, ls=":"); ax.text(x + {"right": -1, "left": 1, "center": 0}[ha], 1.08, lab, ha=ha, color=INK, fontsize=6.5)
ax.axvspan(m["t_approach"], m["t_grasp"] + 10, color=BLUE, alpha=0.08, lw=0)
ax.text((m["t_approach"] + m["t_grasp"] + 10) / 2, 0.45, "exact\nIK", ha="center", color=INK, fontsize=6.5)
ax.set_ylim(-0.05, 1.2); ax.set_xlabel("source frame $t$"); ax.set_ylabel("offset weight $w(t)$"); ax.set_title("(a) TCP offset $w(t)\\,\\mathbf{d}$", loc="left", fontsize=7.5)

ax = axs[1]                                                              # one joint: ramp-in Hermite to the exact block
e = m["t_approach"]; L = e - m["t_motion"] + 1; s = (t[m["t_motion"] - 1:e] - (m["t_motion"] - 1)) / L
q_src = 0.6 * np.tanh((t - 30) / 18)                                     # illustrative source joint
dq_e, ddq_e = 0.25, 0.004
dq = np.zeros(T); dq[m["t_motion"] - 1:e] = _hermite(s, np.array([dq_e]), np.array([ddq_e * L]))[:, 0]
h = m["t_grasp"] + 10; dq[e:h + 1] = dq_e + ddq_e * (t[e:h + 1] - e)          # exact block (IK result, illustrative)
bb = m["t_rejoin"]; tt = np.arange(h + 1, bb)                              # ramp-out exactly as plan.joint_blend_ik
dq[tt] = _hermite((bb - tt) / (bb - h), np.array([dq[h]]), np.array([-(dq[h] - dq[h - 1]) * (bb - h)]))[:, 0]
ax.plot(t[:115], q_src[:115], color=GRAY, label="source $q_t$"); ax.plot(t[:115], (q_src + dq)[:115], color=ORANGE, label="edited $q_t+\\Delta q_t$")
ax.axvspan(e, h, color=BLUE, alpha=0.08, lw=0); ax.text((e + h) / 2, 0.12, "exact\nIK", ha="center", color=INK, fontsize=6.5)
ax.text(e - 4, 0.95, "Hermite\nramp-in", ha="right", color=INK, fontsize=6.5); ax.text(h + 4, 1.0, "ramp-out", ha="left", color=INK, fontsize=6.5)
ax.legend(frameon=False, fontsize=6.5, loc="lower right"); ax.set_xlabel("source frame $t$"); ax.set_ylabel("joint angle (rad)"); ax.set_ylim(-0.7, 1.25)
ax.set_title("(b) joint blend (one joint)", loc="left", fontsize=7.5)

ax = axs[2]; tau, _ = time_map(m, T, 1.4); n = np.arange(len(tau))
ax.plot(n[:-1], np.diff(tau), color=BLUE)
ax.axhline(1, color=GRAY, lw=1, ls="--"); ax.text(len(tau) - 2, 1.03, "source pace", ha="right", color=INK, fontsize=6.5)
ax.text(70, 0.47, "transit slowed:\nlonger path, same speed", ha="center", color=INK, fontsize=6.5)
ax.set_ylim(0.4, 1.15); ax.set_xlabel("output frame $n$"); ax.set_ylabel("$d\\tau/dn$")
ax.set_title("(c) retiming $\\tau$, $s=1.4$", loc="left", fontsize=7.5)
save(fig, "fig_motion")

# ---- render: PSNR vs simulator truth -------------------------------------------------------------------------------------
lab = ["R12 camera", "R12 camera\n+ texture bank", "R16 camera", "R16 camera\n+ texture bank"]
v = [15.00, 15.16, 18.63, 20.37]
fig, ax = plt.subplots(figsize=(3.4, 1.7))
x = np.arange(4); col = [GRAY, GRAY, BLUE, BLUE]
ax.bar(x, v, width=0.6, color=col, edgecolor="white", linewidth=2)
for xi, vi in zip(x, v):
    ax.text(xi, vi - 1.6, f"{vi:.2f}", ha="center", color="white", fontsize=6.5, fontweight="bold")
ax.set_xticks(x, lab, fontsize=6.5); ax.set_ylim(0, 26); ax.set_ylabel("PSNR vs simulator frame (dB)"); ax.grid(axis="x", visible=False)
ax.set_title("Render quality, handover, 134 pairs (R16)", loc="left", fontsize=7.5)
for x0, x1, yb, s_ in ((0, 2, 19.6, "camera +3.62 dB [2.83, 4.70]"), (2, 3, 22.4, "texture +1.74 dB [1.54, 1.93]")):
    ax.plot([x0, x0, x1, x1], [yb - 0.5, yb, yb, yb - 0.5], color=MUTED, lw=0.8); ax.text((x0 + x1) / 2, yb + 0.4, s_, ha="center", color=INK, fontsize=6.3)
save(fig, "fig_render")
print("wrote", sorted(p.name for p in OUT.iterdir()))

# ---- qualitative render strip: truth | R12 camera | R16 camera | R16 + texture bank (same frame, R16 bench_frames.jpg) -------
from PIL import Image                                                    # noqa: E402
bf = Image.open(H.parent / "r16/media/bench_frames.jpg").convert("RGB")
quads = [bf.crop(b) for b in ((0, 0, 640, 480), (640, 0, 1280, 480), (0, 480, 640, 960), (640, 480, 1280, 960))]
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.45), gridspec_kw={"wspace": 0.04})
for ax, im, t_ in zip(axs, quads, ["simulator frame (truth)", "R12 camera", "R16 camera", "R16 camera + texture bank"]):
    ax.imshow(im.crop((0, 24, 640, 480))); ax.set_axis_off(); ax.set_title(t_, fontsize=7, color=INK)
save(fig, "fig_render_qual")
