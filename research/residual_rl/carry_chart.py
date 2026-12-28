"""Chart of what made_up_help.py measured (`carry place|late SEED plain RUNS`, seeds 0 to 3) -> carry_over.png."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# share of the needed correction that is given, %, one number per seed: (runs it learned from, new runs)
PLACE = {5: ([74, 69, 77, 76], [39, 20, 32, 39]), 10: ([89, 89, 91, 90], [44, 56, 60, 37]), 15: ([94, 93, 91, 94], [58, 62, 49, 55])}
LATE = {10: ([93, 92, 93, 91], [5, 11, 13, 10])}
BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#c9c9c9", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c2c2c2", "text.color": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.labelcolor": MUTED})

fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained")
fig.suptitle("How much of a person's help does the correction give by itself afterwards?", x=0.01, ha="left", fontsize=14, weight="bold")
left.set_title("After learning from 10 runs", loc="left", fontsize=12)
for at, results in ((0, PLACE[10]), (1, LATE[10])):
    for side, values, color, name in ((-0.19, results[0], GRAY, "same runs"), (0.19, results[1], BLUE, "new runs")):
        left.bar(at + side, np.mean(values), 0.36, color=color)
        left.plot(at + side + np.linspace(-0.07, 0.07, 4), values, "o", ms=4.5, color=INK, mec="white", mew=0.8)
        left.text(at + side, max(values) + 3, f"{name}\n{np.mean(values):.0f}%", ha="center", va="bottom")
left.set_xticks([0, 1], ["where the hands are\nshows what is wrong\n(help in 6 or 7 of the 10)", "only the pictures\nshow what is wrong\n(help in all 10)"])
left.set_xlim(-0.55, 1.55)
right.set_title("New runs, where the hands show it: more help, more use", loc="left", fontsize=12)
right.plot(list(PLACE), [np.mean(new) for _, new in PLACE.values()], color=BLUE, lw=2)
for runs, (_, new) in PLACE.items():
    right.plot([runs] * 4, new, "o", ms=4.5, color=INK, mec="white", mew=0.8)
    right.text(runs, max(new) + 4, f"{np.mean(new):.0f}%", ha="center", va="bottom")
right.set_xticks(list(PLACE), ["5 runs\n(help in 3 to 5)", "10 runs\n(6 or 7)", "15 runs\n(10 or 11)"])
right.set(xlim=(3, 17), xlabel="it learned from")
for ax in (left, right):
    ax.set(ylim=(0, 119), yticks=range(0, 101, 20))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
fig.text(0.01, -0.13, "The help is made up: up to 5 mm, added by hand to your 20 recorded robot runs; the training is the real one. Dot = one of 4 random"
         "\nsplits into runs to learn from and new runs. 100% = the correction does everything the person would have done."
         "\nThis is a best case: the made-up person reacts at once. One who reacts a second late gave far less to learn from (12% instead of 49%).", color=MUTED, fontsize=10)
fig.savefig(Path(__file__).with_name("carry_over.png"), dpi=160, bbox_inches="tight", facecolor="white")
