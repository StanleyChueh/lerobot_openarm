"""Chart of toy_results/ (written by toy_rrlac.py) -> toy_results/toy_rrlac.png."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent / "toy_results"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c2c2c2", "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})


def lines(ax, names, color, average=False):
    curves = [[100 * v for v in json.loads((HERE / f"{name}.json").read_text())] for name in names]
    for curve in curves:
        ax.plot(range(0, 10 * len(curve), 10), curve, color=color, lw=1 if average else 2, alpha=0.3 if average else 0.85)
    if average:
        ax.plot(range(0, 10 * len(curves[0]), 10), np.mean(curves, 0), color=color, lw=3)


fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
fig.suptitle("Practice in a simple simulation: how often the battery ends up in the slot", x=0.01, ha="left", fontsize=14,
             weight="bold")
left.set_title("How long to train after each round (start: 4 of 10)", loc="left", color=INK, fontsize=12)
lines(left, [f"first_version_seed_{i}" for i in range(3)], ORANGE)
lines(left, ["seed_3", "seed_4", "seed_5", "seed_6_episodes400", "seed_7_episodes400"], BLUE)
left.axhline(40, color=MUTED, lw=1.2, ls=(0, (4, 3)))
left.text(398, 42, "GR00T stand-in alone", ha="right", color=MUTED)
left.text(398, 88, "as much as the paper (5 trainings)", ha="right", color=INK)
left.text(130, 9, "11 times as much,\nmy first version (3 trainings)", color=INK)
right.set_title("Start: 1 of 20, like the real robot", loc="left", color=INK, fontsize=12)
lines(right, [f"offset_hard_seed_{i}_budget0.03" for i in (29, 30, 31)], BLUE, average=True)
lines(right, [f"offset_hard_takeover_needed_seed_{i}_budget0.03" for i in (29, 30, 31)], AQUA, average=True)
right.axhline(6, color=MUTED, lw=1.2, ls=(0, (4, 3)))
right.text(59.5, 8, "GR00T stand-in alone", ha="right", color=MUTED)
right.text(21, 90, "a person takes over\nwhen it goes wrong", color=INK, va="top")
right.text(46.5, 36, "success / fail\nlabels only", color=INK, va="top")
for ax in (left, right):
    ax.set(ylim=(0, 103), xlabel="practice runs", yticks=range(0, 101, 20))
    ax.set_xlim(0, None)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
fig.text(0.01, -0.075, "Thin line = one training, thick line on the right = average of 3; every point is 2,000 new test runs without help."
         "\nThis is a made-up task with cameras that show the error exactly. The real ones may not, so read it as: the learner works.",
         color=MUTED, fontsize=10)
fig.savefig(HERE / "toy_rrlac.png", dpi=160, bbox_inches="tight", facecolor="white")
