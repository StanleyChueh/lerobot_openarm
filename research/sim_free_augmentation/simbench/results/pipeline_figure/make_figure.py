"""Build the two sfagen pipeline figures from media/*.jpg (made by make_thumbs.py):
  paper_pipeline.svg  detailed method figure (two-column width, 7.2 in), every stage with its thumbnail
  talk_pipeline.svg   16:9 slide version, 6 steps, one sentence each
Images are embedded (base64), so both SVGs are standalone. Numbers are copied from R01-R16 / overview; nothing is re-run."""
import base64, math
from html import escape
from pathlib import Path

H = Path(__file__).resolve().parent; M = H / "media"
FONT = "font-family='Helvetica, Arial, sans-serif'"
INK, MUTED, LINE = "#1d2433", "#5b6475", "#9aa3b2"
GROUPS = {"A": ("#e8f0fb", "#2f5ea8"), "B": ("#eaf6ee", "#2f7d4a"), "C": ("#fdf1e4", "#b0611a"), "D": ("#f1ecf8", "#6a46a3")}


def img(name, x, y, w, h):
    b = base64.b64encode((M / f"{name}.jpg").read_bytes()).decode()
    return (f"<clipPath id='c{name}{int(x)}{int(y)}'><rect x='{x}' y='{y}' width='{w}' height='{h}' rx='6'/></clipPath>"
            f"<image href='data:image/jpeg;base64,{b}' x='{x}' y='{y}' width='{w}' height='{h}' preserveAspectRatio='xMidYMid slice' clip-path='url(#c{name}{int(x)}{int(y)})'/>"
            f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='6' fill='none' stroke='#c9ced8'/>")


def text(x, y, s, size=15, weight="normal", fill=INK, anchor="start"):
    return f"<text x='{x}' y='{y}' {FONT} font-size='{size}' font-weight='{weight}' fill='{fill}' text-anchor='{anchor}'>{escape(s)}</text>"


def lines(x, y, rows, size=14, gap=18, fill=MUTED):
    return "".join(text(x, y + i * gap, r, size, fill=fill) for i, r in enumerate(rows))


def arrow(x1, y1, x2, y2, color=LINE):
    return f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color}' stroke-width='2.5' marker-end='url(#ah)'/>"


DEFS = f"<defs><marker id='ah' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='7' markerHeight='7' orient='auto'><path d='M0,0 L10,5 L0,10 z' fill='{LINE}'/></marker></defs>"


def table_icon(x, y, w, h):
    """Schematic (not data): lowest recorded gripper point over all demos -> table plane 5 mm below it."""
    g = [f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='6' fill='#fafbfc' stroke='#c9ced8'/>"]
    ty = y + h * 0.72
    g.append(f"<rect x='{x + 8}' y='{ty}' width='{w - 16}' height='{h * 0.2}' fill='#d9c7a8'/>")
    pts = [(x + w * (0.12 + 0.76 * i / 40), y + h * (0.18 + 0.47 * (0.5 + 0.5 * math.cos(i / 40 * 2 * math.pi * 1.5)) ** 0.6)) for i in range(41)]
    g.append("<polyline fill='none' stroke='#2f5ea8' stroke-width='2' points='" + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + "'/>")
    lo = max(pts, key=lambda p: p[1])
    g.append(f"<circle cx='{lo[0]:.1f}' cy='{lo[1]:.1f}' r='5' fill='#d33'/>")
    g.append(f"<line x1='{x + 8}' y1='{ty}' x2='{x + w - 8}' y2='{ty}' stroke='#7a5a2a' stroke-width='2' stroke-dasharray='5 3'/>")
    g.append(text(x + w / 2, y + h - 8, "schematic: lowest arm point − 5 mm", 11, fill=MUTED, anchor="middle"))
    return "".join(g)


def bars_icon(x, y, w, h):
    """Policy success, n = 20 each, 95% Wilson interval (RoboTwin handover pilot; OpenArm Pringles v00 vs v04)."""
    def wilson(k, n, z=1.96):
        p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; e = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return c - e, c + e
    rows = [("handover src", 0, "#9aa3b2"), ("handover +syn", 6, "#2f7d4a"), ("Pringles v00", 15, "#9aa3b2"), ("Pringles v04", 17, "#2f7d4a")]
    g = [f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='6' fill='#fafbfc' stroke='#c9ced8'/>"]
    fs = max(10, h / 13); x0, bw = x + w * 0.5, w * 0.31; rh = (h - 2.2 * fs - 10) / 4
    for i, (lab, k, col) in enumerate(rows):
        yy = y + 8 + i * rh; lo, hi = wilson(k, 20); bh = min(rh * 0.55, 2 * fs)
        g.append(text(x0 - 6, yy + bh / 2 + fs * 0.35, lab, fs, fill=INK, anchor="end"))
        g.append(f"<rect x='{x0}' y='{yy:.1f}' width='{max(bw * k / 20, 1.5):.1f}' height='{bh:.1f}' fill='{col}'/>")
        g.append(f"<line x1='{x0 + bw * lo:.1f}' y1='{yy + bh / 2:.1f}' x2='{x0 + bw * hi:.1f}' y2='{yy + bh / 2:.1f}' stroke='{INK}' stroke-width='1.5'/>")
        g.append(text(x0 + bw * hi + 5, yy + bh / 2 + fs * 0.35, f"{k}/20", fs, "bold", fill=INK))
    g.append(text(x + w / 2, y + h - 8, "policy success, n = 20, 95% Wilson CI", fs * 0.9, fill=MUTED, anchor="middle"))
    return "".join(g)


# ---------------------------------------------------------------- paper figure
TW, TH, GAP = 200, 150, 20          # tile thumb size and gap
def tile(x, y, num, title, desc, thumb, group):
    col = GROUPS[group][1]
    out = [thumb(x, y + 30, TW, TH) if callable(thumb) else img(thumb, x, y + 30, TW, TH)]
    out.append(f"<circle cx='{x + 11}' cy='{y + 12}' r='11' fill='{col}'/>" + text(x + 11, y + 17, num, 13, "bold", "#fff", "middle"))
    out.append(text(x + 28, y + 18, title, 16, "bold"))
    out.append(lines(x, y + 30 + TH + 20, desc, 13.5, 17))
    return "".join(out)


def group_box(x, y, w, h, g, label):
    bg, col = GROUPS[g]
    return (f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='12' fill='{bg}' stroke='{col}' stroke-opacity='0.35'/>"
            + text(x + 14, y + 24, label, 15, "bold", col))


def paper():
    W, Hh = 1420, 655
    s = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {Hh}' width='7.2in' height='{7.2 * Hh / W:.3f}in'>", DEFS,
         f"<rect width='{W}' height='{Hh}' fill='#fff'/>"]
    # row 1: inputs + A (scene recovery)
    y1 = 10
    s.append(f"<rect x='10' y='{y1}' width='230' height='305' rx='12' fill='#f4f5f7' stroke='#c9ced8'/>" + text(24, y1 + 24, "Inputs", 15, "bold", INK))
    s.append(img("demo", 25, y1 + 40, TW, TH))
    s.append(lines(25, y1 + 40 + TH + 22, ["~10 source demos", "(RGB + joint states, LeRobot)", "+ robot URDF", "+ task config: object,", "   which arm grasps"], 13.5, 18, INK))
    ax = 260
    s.append(group_box(ax, y1, W - ax - 10, 305, "A", "A · Scene recovery from the demos (no simulator state)"))
    A = [("1", "Camera", ["point tracks + recorded joints,", "contour ICP; one camera per rig", "→ K, T_cam"], "camera"),
         ("2", "Table plane", ["lowest gripper point over", "all demos − 5 mm", "→ table height"], table_icon),
         ("3", "Masks + holder", ["SAM2 arm / object tracks;", "who holds the object when", "→ masks, grasp timeline"], "masks"),
         ("4", "Object proxy", ["3D box from what leaves", "the table after pickup", "→ object pose + size"], "object")]
    step = (W - ax - 10 - 36 - TW) / 3
    for i, (n, t, d, th) in enumerate(A):
        s.append(tile(ax + 18 + i * step, y1 + 40, n, t, d, th, "A"))
        if i:
            s.append(arrow(ax + 18 + i * step - step + TW + 8, y1 + 40 + 30 + TH / 2, ax + 18 + i * step - 8, y1 + 40 + 30 + TH / 2))
    s.append(arrow(240, y1 + 40 + 30 + TH / 2, ax + 12, y1 + 40 + 30 + TH / 2))
    # row 2: B, C, D
    y2 = 335; bx = 10; bw = 3 * TW + 2 * GAP + 36
    s.append(group_box(bx, y2, bw, 310, "B", "B · Motion synthesis"))
    cx = bx + bw + 14; cw = 2 * TW + GAP + 36
    s.append(group_box(cx, y2, cw, 310, "C", "C · Image synthesis"))
    dx = cx + cw + 14; dw = W - dx - 10
    s.append(group_box(dx, y2, dw, 310, "D", "D · Dataset"))
    B = [("5", "Targets", ["3 cm cells over the spawn", "area within reach of demos"], "targets"),
         ("6", "Edit motion", ["exact pose near grasp, joint", "blend elsewhere; source speed,", "episode may be longer"], "motion"),
         ("7", "Gates", ["IK, joint speed/accel vs demos,", "swept collision certificate,", "visibility, timing"], "gates")]
    for i, (n, t, d, th) in enumerate(B):
        s.append(tile(bx + 18 + i * (TW + GAP), y2 + 40, n, t, d, th, "B"))
    C = [("8", "Even selection", ["Q = 2 episodes per cell,", "emptiest cell first;", "before rendering"], "select"),
         ("9", "Render", ["warp object + arm pixels,", "texture bank for the arm,", "inpaint the rest"], "render")]
    for i, (n, t, d, th) in enumerate(C):
        s.append(tile(cx + 18 + i * (TW + GAP), y2 + 40, n, t, d, th, "C"))
    s.append(tile(dx + 18, y2 + 40, "10", "Export + evaluate", ["LeRobot v3.0, verified;", "train source vs", "source + synthetic"], bars_icon, "D"))
    s.append(arrow(bx + bw, y2 + 40 + 30 + TH / 2, cx + 14, y2 + 40 + 30 + TH / 2))
    s.append(arrow(cx + cw, y2 + 40 + 30 + TH / 2, dx + 14, y2 + 40 + 30 + TH / 2))
    # scene -> motion link
    s.append(f"<path d='M {W - 40} {y1 + 305} C {W - 40} {y1 + 322}, 60 {y1 + 306}, 60 {y2 - 2}' fill='none' stroke='{LINE}' stroke-width='2.5' marker-end='url(#ah)'/>")
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- slide figure
def talk():
    W, Hh = 1600, 900
    s = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {Hh}' width='{W}' height='{Hh}'>", DEFS, f"<rect width='{W}' height='{Hh}' fill='#fff'/>",
         text(60, 78, "sfagen: more robot demos without a simulator", 40, "bold"),
         text(60, 122, "10 recorded demos + the robot's URDF  →  hundreds of new demos with the object somewhere else", 24, fill=MUTED)]
    steps = [("Start", "10 recorded demos", "plus the robot URDF; nothing else", "demo", "#5b6475"),
             ("1", "Understand the scene", "camera, table, arm & object masks", "camera", GROUPS["A"][1]),
             ("2", "Pick new positions", "fill the table evenly, 3 cm grid", "select", GROUPS["B"][1]),
             ("3", "Move the robot there", "same speed; dashed = new joint path", "motion", GROUPS["B"][1]),
             ("4", "Redraw the pictures", "move object & arm pixels, fill gaps", "render", GROUPS["C"][1]),
             ("5", "Train & test", "does the policy succeed more often?", bars_icon, GROUPS["D"][1])]
    cw, ch, g, top = 470, 330, 45, 175
    for i, (n, t, d, th, col) in enumerate(steps):
        x = 60 + (i % 3) * (cw + g); y = top + (i // 3) * (ch + 50)
        s.append(f"<rect x='{x}' y='{y}' width='{cw}' height='{ch}' rx='16' fill='#f7f8fa' stroke='{col}' stroke-width='2'/>")
        s.append(f"<rect x='{x}' y='{y}' width='{cw}' height='8' rx='4' fill='{col}'/>")
        th_w, th_h = cw - 40, 220
        s.append(th(x + 20, y + 24, th_w, th_h) if callable(th) else img(th, x + 20, y + 24, th_w, th_h))
        s.append(f"<circle cx='{x + 40}' cy='{y + 268}' r='20' fill='{col}'/>" + text(x + 40, y + 276, n if n != "Start" else "▶", 20 if n != "Start" else 16, "bold", "#fff", "middle"))
        s.append(text(x + 72, y + 276, t, 27, "bold"))
        s.append(text(x + 72, y + 308, d, 19, fill=MUTED))
        if i % 3 < 2:
            s.append(arrow(x + cw + 4, y + ch / 2, x + cw + g - 6, y + ch / 2))
    s.append(f"<path d='M {60 + 2 * (cw + g) + cw / 2} {top + ch + 4} C {60 + 2 * (cw + g) + cw / 2} {top + ch + 40}, {60 + cw / 2} {top + ch + 10}, {60 + cw / 2} {top + ch + 46}' fill='none' stroke='{LINE}' stroke-width='2.5' marker-end='url(#ah)'/>")
    s.append("</svg>")
    return "".join(s)


(H / "paper_pipeline.svg").write_text(paper())
(H / "talk_pipeline.svg").write_text(talk())
print("wrote paper_pipeline.svg talk_pipeline.svg")
for name, fn in (("table", table_icon), ("eval", bars_icon)):   # page thumbnails for stages 2 and 10
    (M / f"{name}.svg").write_text(f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 320 240'>{fn(1, 1, 318, 238)}</svg>")
