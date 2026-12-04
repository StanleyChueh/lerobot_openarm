"""Visual status page (charts, overlays, clips; little text) from r15_results.json, R12 distribution summary and the
media made by r15_status_media.py.   Usage: r15_status_page.py   (writes results/r15/status.html next to status_media/)"""
import json
from pathlib import Path

SB = Path(__file__).resolve().parent.parent; D = SB / "results/r15"; M = json.loads((D / "status_media/media.json").read_text())
R = json.loads((D / "r15_results.json").read_text()); COV = json.loads((SB / "results/r12/distribution/summary.json").read_text())


def px(v, k):
    return v[k]["current"]["reproj_px_median"] if v.get(k) else None


def edge(v):  # held-out contour distance after the last adopted round
    rs = (v.get("refine") or {}).get("rounds", []); ad = [r for r in rs if r["adopted"]]
    return (ad[-1] if ad else rs[0])["contour_px_heldout"][1 if ad else 0]


# final camera per sim run: R15b result when it exists (it continued from R15)
fin = {}
for k, v in R.items():
    if px(v, "refined") is None:
        continue
    base = k.split(" +")[0]; fin.setdefault(base, {"start": px(R[base], "search")})
    fin[base].update(final=px(v, "refined"), edge=edge(v), b=" +" in k)
short = lambda k: k.replace("aloha_", "").replace("_", " ")  # noqa: E731
LAB = {"aloha_stack_blocks_three", "aloha_move_can_pot", "franka_place_empty_cup", "aloha_pick_dual_bottles"}  # scatter points labelled in place

# ---- chart 1: dumbbell start -> final
W, x0, rh = 620, 170, 30; X = lambda p: x0 + min(p, 40) / 40 * (W - x0 - 30)  # noqa: E731
rows = sorted(fin.items(), key=lambda kv: kv[1]["final"]); g = []
for i, (k, f) in enumerate(rows):
    y = 26 + i * rh; ok = f["final"] <= 5
    g.append(f'<text x="{x0 - 10}" y="{y + 4}" text-anchor="end">{short(k)}</text>'
             f'<line x1="{X(f["start"]):.1f}" x2="{X(f["final"]):.1f}" y1="{y}" y2="{y}" stroke="var(--mute)" stroke-width="2"/>'
             f'<circle cx="{X(f["start"]):.1f}" cy="{y}" r="5" fill="var(--start)"/>'
             f'<circle cx="{X(f["final"]):.1f}" cy="{y}" r="6" fill="var(--{"refined" if ok else "bad"})"/>'
             f'<text x="{(X(mx) + 10) if (rt := X(mx := max(f["start"], f["final"])) + 70 < W) else (X(min(f["start"], f["final"])) - 10):.1f}" y="{y + 4}" text-anchor="{"start" if rt else "end"}" class="v">{f["final"]:.1f} px{" ✓" if ok else " ✗"}</text>')
H = 26 + len(rows) * rh + 20
ticks = "".join(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="12" y2="{H - 18}" stroke="var(--line)"/><text x="{X(t):.1f}" y="{H - 4}" text-anchor="middle" class="m">{t}</text>' for t in (0, 10, 20, 30, 40))
dumbbell = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="camera error start vs final">{ticks}'
            f'<rect x="{X(0):.1f}" y="12" width="{X(5) - X(0):.1f}" height="{H - 30}" fill="var(--okbg)"/>'
            f'<text x="{X(5) + 4:.1f}" y="10" class="m">5 px gate</text>' + "".join(g) + "</svg>")

# ---- chart 2: edge score (what we can measure) vs true error (what matters)
W2, H2, l, b = 420, 300, 46, 36; ex = lambda e: l + e / 16 * (W2 - l - 14); ty = lambda p: H2 - b - min(p, 40) / 40 * (H2 - b - 12)  # noqa: E731
pts = "".join(f'<circle cx="{ex(f["edge"]):.1f}" cy="{ty(f["final"]):.1f}" r="6" fill="var(--{"refined" if f["final"] <= 5 else "bad"})"><title>{short(k)}</title></circle>' +
              (f'<text x="{ex(f["edge"]) - 8:.1f}" y="{ty(f["final"]) + 4:.1f}" text-anchor="end" class="m">{short(k)}</text>' if k in LAB else "") for k, f in fin.items())
oa = edge(R["openarm_pringles"])
scatter = (f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="edge score vs true camera error">'
           + "".join(f'<line x1="{ex(e):.1f}" x2="{ex(e):.1f}" y1="12" y2="{H2 - b}" stroke="var(--line)"/><text x="{ex(e):.1f}" y="{H2 - b + 16}" text-anchor="middle" class="m">{e}</text>' for e in (0, 4, 8, 12, 16))
           + "".join(f'<line x1="{l}" x2="{W2 - 14}" y1="{ty(p):.1f}" y2="{ty(p):.1f}" stroke="var(--line)"/><text x="{l - 6}" y="{ty(p) + 4:.1f}" text-anchor="end" class="m">{p}</text>' for p in (0, 10, 20, 30, 40))
           + f'<rect x="{l}" y="{ty(5):.1f}" width="{W2 - 14 - l}" height="{ty(0) - ty(5):.1f}" fill="var(--okbg)"/>'
           + f'<line x1="{ex(oa):.1f}" x2="{ex(oa):.1f}" y1="12" y2="{H2 - b}" stroke="var(--warn)" stroke-width="3" stroke-dasharray="5 4"/>'
           + f'<text x="{ex(oa) - 6:.1f}" y="{ty(22):.1f}" text-anchor="end" class="w">OpenArm real: {oa:.0f} px edge,</text><text x="{ex(oa) - 6:.1f}" y="{ty(22) + 15:.1f}" text-anchor="end" class="w">true error unknown</text>' + pts
           + f'<text x="{(l + W2) / 2:.0f}" y="{H2 - 4}" text-anchor="middle">edge distance we can measure (px)</text>'
           + f'<text transform="translate(12 {(H2 - b) / 2:.0f}) rotate(-90)" text-anchor="middle">true camera error (px)</text></svg>')

# ---- chart 3: coverage per task (Q=2 cells of 3 cm)
W3, x3 = 620, 170; cv = []
for i, (t, d) in enumerate(sorted(COV.items(), key=lambda kv: -kv[1]["R12 (same speed, longer allowed, no cap)"]["cells_with_2"] / kv[1]["R12 (same speed, longer allowed, no cap)"]["arena_cells"])):
    x = d["R12 (same speed, longer allowed, no cap)"]; n = x["arena_cells"]; full, empty = x["cells_with_2"], x["cells_empty"]; one = n - full - empty
    y = 10 + i * 30; s = (W3 - x3 - 160) / n; parts = [(full, "ok"), (one, "half"), (empty, "bad")]; cx = x3; seg = ""
    for c, col in parts:
        seg += f'<rect x="{cx:.1f}" y="{y}" width="{c * s:.1f}" height="16" fill="var(--{col})"/>'; cx += c * s
    cv.append(f'<text x="{x3 - 10}" y="{y + 13}" text-anchor="end">{t.replace("_", " ")}</text>{seg}'
              f'<text x="{x3 + n * s + 8:.1f}" y="{y + 13}" class="v">{full}/{n} cells · {x["synthetic"]} eps</text>')
cover = f'<svg viewBox="0 0 {W3} {10 + len(COV) * 30}" role="img" aria-label="coverage per task">{"".join(cv)}</svg>'

# ---- chart 4: where the time goes / what rendering is thrown away (R12 run)
tm = [("reconstruct", 10, "mute"), ("plan + checks", 216, "half"), ("render", 729, "bad")]; T = sum(v for _, v, _ in tm); cx = 0; tb = ""
for lab, v, col in tm:
    w = v / T * 340; tb += f'<rect x="{cx:.1f}" y="18" width="{w:.1f}" height="26" fill="var(--{col})"/>' + (f'<text x="{cx + 6:.1f}" y="36" class="in">{lab} {v} min</text>' if w > 110 else ""); cx += w
tb += f'<text x="0" y="12" class="m">R12 wall time, 7 tasks: {T} min</text>'
tb += ('<text x="0" y="68" class="m">body videos rendered vs kept</text>'
       f'<rect x="0" y="74" width="340" height="22" fill="var(--bad)"/><text x="6" y="90" class="in">1,683 rendered</text>'
       f'<rect x="0" y="100" width="{571 / 1683 * 340:.1f}" height="22" fill="var(--ok)"/><text x="6" y="116" class="in">571 kept (34 %)</text>')
timing = f'<svg viewBox="0 0 340 126" role="img" aria-label="time split and render waste">{tb}</svg>'

clips = "".join(f'<figure><video src="status_media/{c["file"]}" controls muted loop autoplay playsinline></video>'
                f'<figcaption><b>{t.replace("_", " ")}</b> · object moved {c["shift_cm"]:.0f} cm · {c["len_src"]} → {c["len_syn"]} frames ({c["len_syn"] / c["fps"]:.1f} s)</figcaption></figure>' for t, c in M["clips"].items())
dots = "".join(f'<figure><img src="status_media/dots_{t}_r12.jpg" alt="{t} coverage" loading="lazy"></figure>' for t in sorted(M["dots"]))
cams = "".join(f'<figure><img src="status_media/{M["cams"][k]}" alt="{k}" loading="lazy"><figcaption><b>{short(k)}</b> · {f["start"]:.1f} → <span class="{"okt" if f["final"] <= 5 else "badt"}">{f["final"]:.1f} px</span>{" (R15b)" if f["b"] else ""}</figcaption></figure>'
               for k, f in sorted(fin.items(), key=lambda kv: kv[1]["final"]))
npass = sum(1 for k, f in fin.items() if k.startswith("aloha") and f["final"] <= 5); nal = sum(1 for k in fin if k.startswith("aloha"))

page = (SB / "tools/r15_status_template.html").read_text()
for a, bb in {"{{DUMBBELL}}": dumbbell, "{{SCATTER}}": scatter, "{{COVER}}": cover, "{{TIMING}}": timing, "{{CLIPS}}": clips, "{{DOTS}}": dots,
              "{{CAMS}}": cams, "{{NPASS}}": str(npass), "{{NAL}}": str(nal), "{{OA}}": f"{oa:.0f}", "{{FR}}": f'{fin["franka_place_empty_cup"]["final"]:.0f}',
              "{{MCP}}": f'{fin["aloha_move_can_pot"]["final"]:.1f}', "{{NSYN}}": str(sum(d["R12 (same speed, longer allowed, no cap)"]["synthetic"] for d in COV.values()))}.items():
    page = page.replace(a, bb)
assert "{{" not in page, page[page.index("{{"):][:40]
(D / "status.html").write_text(page); print(D / "status.html", npass, "/", nal)
