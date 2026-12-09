"""Progress audit page (read-only): builds index.html from setup_runs.json + numbers copied from PROTOCOL/log.

Run: python3 make_page.py   (no GPU, no pipeline code; all numbers are cited in the page)
setup_runs.json was parsed from artifacts/simbench_runs/setup_all50/{v9v,v9v41,full50,r33,c50}/score*.log and
artifacts/simbench_runs/final_strict/score.log.
"""
import html, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
runs = json.load(open(os.path.join(HERE, "setup_runs.json")))
RUN_KEYS = list(runs)
SHORT = ["v9", "full50 (R30)", "r33", "c50 census", "R58 strict"]
DATES = ["12-06", "12-07 04:40", "12-07 12:12", "12-09 02:15", "12-09 10:44"]
TASKS = sorted(runs[RUN_KEYS[-1]])
esc = html.escape


def svg_open(w, h, label):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" class="chart">'


# ---------- chart 1: pass counts per full-50 run (dots, not connected: different gate sets) ----------
g16 = [sum(v["ok"] for v in runs[k].values()) for k in RUN_KEYS]
g7 = [29, 30, 41, None, None]  # full50 own ~30; r33 derived 39-42 (midpoint shown)  # by eye, from PROTOCOL (see table); None = G7 not done on all 50
G7LBL = ["29", "~30", "~39–42†", "", ""]
notes = ["G1-G5 on 41 tasks + G1-G6 on 9", "G1-G6; ~35 with G7 after r30b fixes", "G1-G6; G7 list in PROTOCOL l.881",
         "timing contended: not a verdict", "strict inputs; 49/50 if G5 recomputed"]


def chart_counts():
    W, H, L, R, T, B = 760, 300, 48, 20, 20, 70
    x = lambda i: L + (i + .5) * (W - L - R) / 5
    y = lambda v: T + (50 - v) / 50 * (H - T - B)
    s = [svg_open(W, H, "Tasks passing the setup gates per full 50-task run")]
    for v in (0, 10, 20, 30, 40, 50):
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{y(v)}" y2="{y(v)}" class="grid"/><text x="{L-8}" y="{y(v)+4}" class="ax" text-anchor="end">{v}</text>')
    for i, k in enumerate(RUN_KEYS):
        s.append(f'<text x="{x(i)}" y="{H-B+18}" class="ax" text-anchor="middle">{SHORT[i]}</text>'
                 f'<text x="{x(i)}" y="{H-B+33}" class="ax2" text-anchor="middle">{DATES[i]}</text>')
        hollow = i == 3
        s.append(f'<g><title>{esc(k)}: {g16[i]}/50 pass G1-G6 ({notes[i]})</title>'
                 f'<circle cx="{x(i)-10}" cy="{y(g16[i])}" r="7" class="{"s1h" if hollow else "s1"}"/>'
                 f'<text x="{x(i)-22}" y="{y(g16[i])+4}" class="lbl" text-anchor="end">{g16[i]}</text></g>')
        if g7[i] is not None:
            s.append(f'<g><title>{esc(k)}: about {g7[i]}/50 also pass G7 by eye (approximate)</title>'
                     f'<rect x="{x(i)+4}" y="{y(g7[i])-6}" width="12" height="12" transform="rotate(45 {x(i)+10} {y(g7[i])})" class="s2"/>'
                     f'<text x="{x(i)+22}" y="{y(g7[i])+4}" class="lbl">{G7LBL[i]}</text></g>')
        else:
            s.append(f'<text x="{x(i)+10}" y="{y(4)}" class="ax2" text-anchor="middle">G7 not run</text>')
    s.append("</svg>")
    return "".join(s)


# ---------- chart 2: setup time of the two slowest tasks across every run that timed them ----------
TIME = [  # (run, dustbin s, bowls_three s, contended?)  from score logs listed in the table under the chart
    ("v9v41", 717.4, 626.6, 0), ("full50", 703.9, 639.6, 0), ("r33", 705.5, 645.5, 0), ("r36dev2", 787.2, 675.9, 0),
    ("r37dev5", 588.9, 560.0, 0), ("r41dev", 591.4, 546.6, 0), ("r43dev", 603.0, 569.9, 0), ("r46dev", 756.1, 732.8, 1),
    ("r47dev", 609.0, 595.6, 0), ("c50", 787.6, 832.6, 1), ("v14dev", 635.0, None, 0), ("R58", None, 603.6, 0)]


def chart_time():
    W, H, L, R, T, B = 760, 320, 52, 20, 20, 50
    lo, hi = 500, 850
    n = len(TIME)
    x = lambda i: L + (i + .5) * (W - L - R) / n
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    s = [svg_open(W, H, "Setup seconds per run for put_bottles_dustbin and stack_bowls_three")]
    for v in range(500, 851, 50):
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{y(v)}" y2="{y(v)}" class="grid"/><text x="{L-8}" y="{y(v)+4}" class="ax" text-anchor="end">{v}</text>')
    s.append(f'<line x1="{L}" x2="{W-R}" y1="{y(600)}" y2="{y(600)}" class="limit"/><text x="{W-R}" y="{y(600)-6}" class="lbl" text-anchor="end">600 s budget (G5)</text>')
    for i, (r, d, b, c) in enumerate(TIME):
        s.append(f'<text x="{x(i)}" y="{H-B+18}" class="ax" text-anchor="middle">{r}</text>')
        if c:
            s.append(f'<text x="{x(i)}" y="{H-B+32}" class="ax2" text-anchor="middle">contended</text>')
        for v, cls, off, name in ((d, "s1", -5, "put_bottles_dustbin"), (b, "s2", 5, "stack_bowls_three")):
            if v is None:
                continue
            k = cls + ("h" if c else "")
            s.append(f'<g><title>{r}: {name} {v} s{" (other jobs running)" if c else ""}</title>'
                     f'<circle cx="{x(i)+off}" cy="{y(v)}" r="6" class="{k}"/></g>')
    s.append(f'<text x="{x(10)-10}" y="{y(635)-12}" class="lbl" text-anchor="end">dustbin, run alone: 635 s</text>')
    s.append(f'<text x="{x(11)-4}" y="{y(560)}" class="lbl" text-anchor="end">dustbin: OOM-killed</text>')
    s.append("</svg>")
    return "".join(s)


# ---------- chart 3: G6 block truth worst error ----------
G6 = [("v9", 0.76), ("full50 (R30)", 5.9), ("r33", 0.76), ("c50", 0.43), ("R58 strict", 0.46)]


def chart_g6():
    W, H, L, R, T, B = 760, 220, 110, 60, 10, 30
    mx = 8.0
    bh = (H - T - B) / len(G6)
    xv = lambda v: L + v / mx * (W - L - R)
    s = [svg_open(W, H, "Worst block-truth error per run, 60 blocks")]
    for v in range(0, 9, 2):
        s.append(f'<line x1="{xv(v)}" x2="{xv(v)}" y1="{T}" y2="{H-B}" class="grid"/><text x="{xv(v)}" y="{H-B+16}" class="ax" text-anchor="middle">{v} cm</text>')
    for i, (r, v) in enumerate(G6):
        yy = T + i * bh + 6
        s.append(f'<text x="{L-8}" y="{yy+bh/2}" class="ax" text-anchor="end">{r}</text>'
                 f'<g><title>{r}: worst of 60 blocks {v} cm</title><rect x="{L}" y="{yy}" width="{xv(v)-L}" height="{bh-14}" rx="4" class="{"bad" if v > 1.5 else "s1"}"/></g>'
                 f'<text x="{xv(v)+6}" y="{yy+bh/2}" class="lbl">{v} cm{"  ✗ R30 regression, reverted" if v > 1.5 else ""}</text>')
    s.append(f'<line x1="{xv(1.5)}" x2="{xv(1.5)}" y1="{T}" y2="{H-B}" class="limit"/>')
    s.append("</svg>")
    return "".join(s)


# ---------- heatmap: task x run ----------
def heatmap():
    rows = ['<table class="heat"><thead><tr><th>task</th>' + "".join(f"<th>{SHORT[i]}<br><span class=ax2>{DATES[i]}</span></th>" for i in range(5)) + "</tr></thead><tbody>"]
    for t in TASKS:
        cells = []
        for i, k in enumerate(RUN_KEYS):
            v = runs[k].get(t)
            if v is None:
                cells.append('<td class="na">-</td>')
                continue
            tip = f'{t} in {k}: {"PASS" if v["ok"] else "FAIL"}, {v["t"]:.0f} s. {v["why"]}'
            cells.append(f'<td class="{"ok" if v["ok"] else "no"}" title="{esc(tip)}">{"✓" if v["ok"] else "✗"} {v["t"]:.0f}</td>')
        rows.append(f"<tr><td class=tn>{t}</td>{''.join(cells)}</tr>")
    rows.append("</tbody></table>")
    return "".join(rows)


page = open(os.path.join(HERE, "template.html")).read()
for key, val in {"CHART_COUNTS": chart_counts(), "CHART_TIME": chart_time(), "CHART_G6": chart_g6(), "HEATMAP": heatmap()}.items():
    page = page.replace("{{" + key + "}}", val)
assert "{{" not in page
open(os.path.join(HERE, "index.html"), "w").write(page)
print("wrote", os.path.join(HERE, "index.html"))
