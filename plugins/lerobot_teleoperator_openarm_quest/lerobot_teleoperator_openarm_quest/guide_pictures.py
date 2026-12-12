"""How-to pictures for quest_hands --guide, one per GUIDE_STEPS key, drawn with matplotlib (PNG files).

    python -m lerobot_teleoperator_openarm_quest.guide_pictures OUT_DIR   # writes <key>.png for a look
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon  # noqa: E402

BG, HAND, GHOST, ARROW, TEXT = "black", "#f2c29b", "#f2c29b", "#39ff14", "white"


def _rect(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _place(pts, at, deg):
    a = np.radians(deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ rot.T + np.asarray(at)


def _shape(ax, pts, at, deg, ghost):
    ax.add_patch(Polygon(_place(pts, at, deg), closed=True, fc="none" if ghost else HAND,
                         ec=GHOST if ghost else "#7a4a2a", lw=2, ls="--" if ghost else "-", alpha=0.8 if ghost else 1))


def hand_top(ax, at=(0, 0), deg=0.0, ghost=False):
    """Right hand seen from above, palm down, wrist at `at`, pointing up the page turned by deg."""
    parts = [_rect(-0.2, 0.2, -1.0, 0), _rect(-0.33, 0.33, 0, 0.7)]
    parts += [_rect(x - 0.07, x + 0.07, 0.7, 0.7 + ln) for x, ln in ((-0.245, 0.45), (-0.08, 0.58), (0.08, 0.54),
                                                                    (0.245, 0.42))]
    parts.append(_place(_rect(-0.075, 0.075, 0, 0.5), (-0.33, 0.15), 50))  # thumb, on the left when palm down
    for p in parts:
        _shape(ax, p, at, deg, ghost)


def hand_side(ax, at=(0, 0), bend=0.0, ghost=False):
    """Hand seen from your right side: forearm to the left, fingers forward (right), bent at the wrist by bend."""
    _shape(ax, _rect(-1.1, 0, -0.16, 0.16), at, 0, ghost)
    _shape(ax, _rect(0, 1.1, -0.12, 0.12), at, bend, ghost)


def palm_front(ax, at=(0, 0), roll=0.0, ghost=False):
    """Your right hand seen from behind, along the forearm: palm across, thumb on the left, turned by roll."""
    _shape(ax, _rect(-0.5, 0.5, -0.13, 0.13), at, roll, ghost)
    _shape(ax, _rect(-0.75, -0.5, -0.06, 0.2), at, roll, ghost)  # thumb


def _arrow(ax, p0, p1, text="", both=True, rad=0.0, off=(0, 0)):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>" if both else "-|>", mutation_scale=22, color=ARROW, lw=3,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        mid = (np.asarray(p0) + np.asarray(p1)) / 2 + off
        ax.text(*mid, text, color=ARROW, fontsize=15, ha="center", va="center", weight="bold")


def _you(ax, y=-2.2):
    ax.add_patch(Ellipse((0.4, y), 2.6, 0.7, fc="#333", ec="gray"))
    ax.add_patch(Circle((0.4, y), 0.35, fc="#555", ec="gray"))
    ax.text(0.4, y - 0.75, "you (seen from above)", color="gray", fontsize=11, ha="center")
    ax.annotate("", (-1.7, y + 1.2), (-1.7, y + 0.2), arrowprops=dict(arrowstyle="-|>", color="gray", lw=2))
    ax.text(-1.7, y + 1.4, "the way\nyou face", color="gray", fontsize=10, ha="center", va="bottom")


def thumbs_up(ax, at=(0, 0), thumb_left=True):
    x, y = at
    ax.add_patch(Polygon(_rect(x - 0.3, x + 0.3, y - 0.35, y + 0.25), fc=HAND, ec="#7a4a2a", lw=2))
    for k in range(4):
        ax.plot([x - 0.3, x + 0.3], [y + 0.2 - 0.14 * k] * 2, color="#7a4a2a", lw=1.5)
    tx = x - 0.3 if thumb_left else x + 0.1
    ax.add_patch(Polygon(_rect(tx, tx + 0.2, y + 0.25, y + 0.75), fc=HAND, ec="#7a4a2a", lw=2))


def _panel(title, xlim, ylim, ax=None, size=(4.8, 4.0)):
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=size, dpi=100)
        fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, color=TEXT, fontsize=14)
    return fig, ax


def draw(key: str):
    """The figure for one guide step (None for an unknown key)."""
    if key in ("start", "stop"):
        fig, ax = _panel("both THUMBS UP, hold 1 s" + ("\n(hands in your WORKING pose)" if key == "start" else ""),
                         (-2, 2), (-1.4, 1.6))
        thumbs_up(ax, (-0.8, -0.2), thumb_left=False)
        thumbs_up(ax, (0.8, -0.2))
        ax.text(0, -1.2, "left hand          right hand", color="gray", fontsize=12, ha="center")
    elif key in ("move_fwd", "move_side", "rot_swing"):
        title = {"move_fwd": "seen from above: slide FORWARD", "move_side": "seen from above: slide LEFT",
                 "rot_swing": "seen from above: swing the wrist\nleft / right, forearm still"}[key]
        fig, ax = _panel(title, (-2.6, 2.6), (-2.8, 2.6))
        _you(ax)
        if key == "move_fwd":
            hand_top(ax, (0.4, 0.9), ghost=True)
            hand_top(ax, (0.4, 0.0))
            _arrow(ax, (1.2, 0.0), (1.2, 0.9), "10 cm", off=(0.75, 0))
        elif key == "move_side":
            hand_top(ax, (-0.6, 0.2), ghost=True)
            hand_top(ax, (0.4, 0.2))
            _arrow(ax, (0.4, 1.9), (-0.6, 1.9), "10 cm", off=(0, 0.35))
        else:
            for d in (45, -45):
                hand_top(ax, (0.4, 0.2), d, ghost=True)
            hand_top(ax, (0.4, 0.2))
            _arrow(ax, (-0.3, 1.2), (1.1, 1.2), "45° each way", rad=-0.4, off=(0, 0.75))
    elif key in ("move_up", "rot_tilt"):
        fig, ax = _panel("seen from your right side: " + ("lift UP" if key == "move_up" else "tilt the wrist\nup / down, forearm still"),
                         (-1.3, 2.3), (-1.6, 1.8))
        ax.text(1.5, -1.4, "forward →", color="gray", fontsize=11, ha="right")
        if key == "move_up":
            hand_side(ax, (0.0, 0.7), ghost=True)
            hand_side(ax, (0.0, -0.5))
            _arrow(ax, (1.4, -0.5), (1.4, 0.7), "10 cm", off=(-0.55, 0))
        else:
            for b in (45, -45):
                hand_side(ax, (0, 0), b, ghost=True)
            hand_side(ax, (0, 0))
            _arrow(ax, (0.85, 0.85), (0.85, -0.85), "45°\neach way", rad=-0.45, off=(1.0, 0))
    elif key == "rot_twist":
        fig, ax = _panel("seen from behind your hand:\nTWIST the forearm like a screwdriver", (-1.6, 1.6), (-1.3, 1.6))
        for r in (45, -45):
            palm_front(ax, (0, 0), r, ghost=True)
        palm_front(ax, (0, 0))
        ax.add_patch(Circle((0, 0), 0.12, fc="#7a4a2a"))
        _arrow(ax, (-0.85, 0.75), (0.85, 0.75), "45° each way", rad=-0.35, off=(0, 0.55))
    elif key == "pinch":
        fig, axes = plt.subplots(1, 2, figsize=(4.8, 4.0), dpi=100)
        fig.patch.set_facecolor(BG)
        for ax, gap, name in ((axes[0], 35, "OPEN"), (axes[1], 3, "PINCHED")):
            _panel(name, (-1, 1.4), (-1.2, 1.2), ax)
            for s in (1, -1):  # index above, thumb below, meeting at the tips
                _shape(ax, _rect(0, 1.1, -0.09, 0.09), (-0.6, 0.12 * s), s * gap / 2, False)
            ax.text(0.2, -1.0, "thumb + index\nonly", color="gray", fontsize=10, ha="center")
        fig.suptitle("PINCH = close the gripper", color=TEXT, fontsize=14)
    elif key == "screw":
        fig, axes = plt.subplots(1, 4, figsize=(6.4, 3.0), dpi=100)
        fig.patch.set_facecolor(BG)
        for ax, (name, roll, pinched, arc) in zip(axes, (("1 pinch", 0, True, None), ("2 twist", -45, True, (1, -1)),
                                                         ("3 release", -45, False, None), ("4 twist back", 0, False, (-1, 1)))):
            _panel(name, (-1.1, 1.1), (-1.1, 1.3), ax)
            palm_front(ax, (0, 0), roll)
            ax.add_patch(Circle((0, 0), 0.14, fc=ARROW if pinched else "none", ec=ARROW, lw=2))
            if arc:
                _arrow(ax, (-0.6 * arc[0], 0.75), (0.6 * arc[0], 0.75), both=False, rad=0.4 * arc[1])
        fig.suptitle("repeat: pinch, twist, release, twist back   (green dot = pinched)", color=TEXT, fontsize=12)
    else:
        return None
    fig.tight_layout()
    return fig


def write_all(out_dir: str, keys) -> dict:
    """{key: png path} for every key that has a picture."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for key in keys:
        fig = draw(key)
        if fig is not None:
            paths[key] = os.path.join(out_dir, f"{key}.png")
            fig.savefig(paths[key], facecolor=BG)
            plt.close(fig)
    return paths


if __name__ == "__main__":
    import sys

    from .quest_hands import GUIDE_STEPS

    print(write_all(sys.argv[1], [s[0] for s in GUIDE_STEPS]))
