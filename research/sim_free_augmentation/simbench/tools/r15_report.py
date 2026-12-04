"""R15 report: camera refine vs recorded camera (all RoboTwin Aloha tasks + Franka) and the same command on OpenArm real,
plus the design answers (segmentation tools, render scope, camera settings, a non-general route).
Usage: r15_report.py OUT_HTML RUN_DIR [RUN_DIR2 ...]   (reads RUN_DIR*/*/r15_result.json, later dirs prefixed by their name; prose sections live in PROSE below)"""
import html, json, sys
from pathlib import Path

OUT = Path(sys.argv[1]); RUNS = [Path(a) for a in sys.argv[2:]]
R = {(p.parent.name if i == 0 else f"{p.parent.name} +{RUNS[i].name.split('_')[0]}"): json.loads(p.read_text()) for i, RUN in enumerate(RUNS) for p in sorted(RUN.glob("*/r15_result.json"))}
sim = {k: v for k, v in R.items() if v["refined"]}; real = {k: v for k, v in R.items() if not v["refined"]}


def ho(v):  # held-out contour px: first round before -> last adopted round after
    rs = (v.get("refine") or {}).get("rounds", [])
    if not rs:
        return None, None, 0
    ad = [r for r in rs if r["adopted"]]
    return rs[0]["contour_px_heldout"][0], (ad[-1] if ad else rs[0])["contour_px_heldout"][1 if ad else 0], len(ad)


rows = []
for k, v in R.items():
    b, a, n = ho(v); s = v["search"]["current"] if v["search"] else None; r = v["refined"]["current"] if v["refined"] else None
    rows.append((k, s, r, b, a, n, v["pass_5px"], v["elapsed_s"]))

# ---- chart: median reprojection px, search vs refined, per sim task (log-free linear, capped at 60)
W, rh, x0 = 640, 26, 190; cap = 60.0; sx = lambda p: x0 + min(p, cap) / cap * (W - x0 - 40)  # noqa: E731
bars = []
for i, (k, s, r, *_rest) in enumerate([x for x in rows if x[1]]):
    y = 20 + i * rh
    bars.append(f'<text x="0" y="{y + 12}">{html.escape(k)}</text>'
                f'<rect x="{x0}" y="{y}" width="{sx(s["reproj_px_median"]) - x0:.1f}" height="9" fill="var(--weak)"/>'
                f'<rect x="{x0}" y="{y + 10}" width="{sx(r["reproj_px_median"]) - x0:.1f}" height="9" fill="var(--{"ok" if r["reproj_px_median"] <= 5 else "bad"})"/>'
                f'<text x="{sx(s["reproj_px_median"]) + 4:.1f}" y="{y + 8}" class="sm">{s["reproj_px_median"]:.1f}</text>'
                f'<text x="{sx(r["reproj_px_median"]) + 4:.1f}" y="{y + 18}" class="sm">{r["reproj_px_median"]:.1f}</text>')
H = 20 + len(bars) * rh + 30
chart = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="reprojection error search vs refined">'
         + "".join(bars)
         + f'<line x1="{sx(5):.1f}" y1="10" x2="{sx(5):.1f}" y2="{H - 24}" stroke="var(--fg)" stroke-dasharray="4 3"/>'
         + f'<text x="{sx(5) + 3:.1f}" y="{H - 10}">5 px gate</text>'
         + f'<text x="{x0}" y="{H - 10}" class="mute">0</text><text x="{W - 60}" y="{H - 10}" class="mute">{cap:.0f}+ px</text></svg>')


def f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


trs = "".join(
    f"<tr><td><b>{html.escape(k)}</b></td>"
    + (f"<td>{s['reproj_px_median']:.1f} px · {s['centre_err_cm']:.1f} cm · {s['rot_err_deg']:.1f}°</td>" if s else "<td class=mute>no recorded camera</td>")
    + (f"<td>{r['reproj_px_median']:.1f} px · {r['centre_err_cm']:.1f} cm · {r['rot_err_deg']:.1f}°</td>" if r else "<td class=mute>no recorded camera</td>")
    + f"<td>{f(b)} → {f(a)} px</td><td>{n}</td>"
    + ("<td>" + ('<span class="tag" style="--c:var(--ok)">pass</span>' if p else '<span class="tag" style="--c:var(--bad)">fail</span>' if p is False else '<span class="tag" style="--c:var(--none)">n/a</span>') + "</td>")
    + f"<td>{t / 60:.0f} min</td></tr>"
    for k, s, r, b, a, n, p, t in rows)
first = [x for x in rows if "+" not in x[0]]; npass = sum(1 for x in first if x[6]); nsim = sum(1 for x in first if x[6] is not None)

PROSE = (Path(__file__).with_name("r15_prose.html")).read_text()
page = PROSE.replace("{{CHART}}", chart).replace("{{TABLE}}", trs).replace("{{NPASS}}", str(npass)).replace("{{NSIM}}", str(nsim)).replace("{{FINDINGS}}", (Path(__file__).with_name("r15_findings.html")).read_text())
OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(page.replace("{{AFTER}}", "")); (OUT.parent / "r15_results.json").write_text(json.dumps(R, indent=1))
print(OUT, npass, "/", nsim)
