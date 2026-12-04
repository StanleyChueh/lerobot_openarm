"""R16 showcase page (visual): how R16 fixed the three R12/R15 problems, what is still open, and where the pipeline can be
used today. Reads result files + showcase_media/media.json (r16_showcase_media.py).  Usage: r16_showcase.py -> results/r16/showcase.html"""
import json, math
from pathlib import Path

SB = Path(__file__).resolve().parent.parent; OUT = SB / "results/r16"; RUNS = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs"
J = lambda p: json.loads(Path(p).read_text())  # noqa: E731
M = J(OUT / "showcase_media/media.json"); rows = M["grid"]["rows"]
rig_a, rig_f = J(RUNS / "r16_rig_refine/rig_refine_result.json"), J(RUNS / "r16_rig_franka/refine/rig_refine_result.json")
bench = {c: J(RUNS / f"r16_bench/handover_{c}/bench_render.json")["summary"] for c in ("searchcam", "refinedcam")}
rm = J(RUNS / "r16_prerender_check/render_minutes.json")


# ---- chart: camera error per task, old vs rig (log x)
def lx(p, x0, w):
    return x0 + (math.log10(max(p, 0.3)) - math.log10(0.3)) / (math.log10(300) - math.log10(0.3)) * w


x0, w, rh = 190, 390, 26; H = 30 + len(rows) * rh
svg = [f'<svg viewBox="0 0 640 {H + 30}" role="img" aria-label="camera error per task, old vs rig camera">',
       f'<rect x="{x0}" y="18" width="{lx(5, x0, w) - x0:.0f}" height="{H - 18}" class="okbg"/>']
for p in (0.3, 1, 3, 10, 30, 100, 300):
    svg.append(f'<line x1="{lx(p, x0, w):.0f}" x2="{lx(p, x0, w):.0f}" y1="18" y2="{H}" class="grid"/><text x="{lx(p, x0, w):.0f}" y="{H + 14}" text-anchor="middle" class="tick">{p:g}</text>')
svg.append(f'<text x="{lx(5, x0, w):.0f}" y="12" text-anchor="middle" class="tick">5 px pass</text><text x="{x0 + w / 2:.0f}" y="{H + 28}" text-anchor="middle" class="tick">camera error vs recorded camera (px, log scale)</text>')
for i, r in enumerate(rows):
    y = 30 + i * rh; a, b = lx(r["old_px"], x0, w), lx(r["rig_px"], x0, w)
    svg.append(f'<text x="{x0 - 10}" y="{y + 4}" text-anchor="end" class="lab">{r["rig"]} · {r["task"].replace("_", " ")}</text>'
               f'<line x1="{a:.1f}" x2="{b:.1f}" y1="{y}" y2="{y}" class="conn"/><circle cx="{a:.1f}" cy="{y}" r="5" class="old"><title>old {r["old_px"]:.1f} px</title></circle>'
               f'<circle cx="{b:.1f}" cy="{y}" r="5" class="new"><title>rig {r["rig_px"]:.2f} px</title></circle>'
               f'<text x="{max(a, b) + 10:.1f}" y="{y + 4}" class="val">{r["old_px"]:.0f} → {r["rig_px"]:.1f}</text>')
c_cam = "".join(svg) + "</svg>"
n_old = sum(r["old_px"] <= 5 for r in rows); n_new = sum(r["rig_px"] <= 5 for r in rows)


# ---- chart: rig refine rounds
def rounds_chart(res, name):
    pts = [res["start_cam"]["reproj_px_median"]] + [h["cam_after"]["reproj_px_median"] for h in res["rounds"]]
    ad = [True] + [h["adopted"] for h in res["rounds"]]; W, Hh, l = 300, 150, 36; X = lambda i: l + 10 + i * (W - l - 60) / max(1, len(pts) - 1)  # noqa: E731
    Y = lambda p: Hh - 26 - min(p, 9) / 9 * (Hh - 56)  # noqa: E731
    s = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="{name} rig refine rounds"><rect x="{l}" y="{Y(5):.0f}" width="{W - l - 20}" height="{Y(0) - Y(5):.0f}" class="okbg"/>']
    s += [f'<text x="{l - 6}" y="{Y(p) + 4:.0f}" text-anchor="end" class="tick">{p}</text>' for p in (0, 5)]
    s.append('<polyline fill="none" class="line" points="' + " ".join(f"{X(i):.0f},{Y(p):.0f}" for i, p in enumerate(pts)) + '"/>')
    for i, (p, a) in enumerate(zip(pts, ad)):
        lab = "start" if i == 0 else f"round {i}" + ("" if a else " ✗")
        s.append(f'<circle cx="{X(i):.0f}" cy="{Y(p):.0f}" r="5" class="{"new" if a else "rej"}"/><text x="{X(i):.0f}" y="{Y(p) - 10:.0f}" text-anchor="middle" class="val">{p:.2f}</text>'
                 f'<text x="{X(i):.0f}" y="{Hh - 8}" text-anchor="middle" class="tick">{lab}</text>')
    return "".join(s) + f'<text x="{W - 20}" y="14" text-anchor="end" class="lab">{name} (px; ✗ = rejected)</text></svg>'


# ---- chart: arm in view over frames (Franka)
v = M["tracks"]["arm_in_view_frac"]; W, Hh, l = 640, 150, 40
pts = " ".join(f"{l + i * (W - l - 10) / (len(v) - 1):.1f},{Hh - 24 - f * (Hh - 40):.1f}" for i, f in enumerate(v))
first = next((i for i, f in enumerate(v) if f > 0.05), 0)
c_vis = (f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="share of robot points inside the image per frame">'
         + "".join(f'<line x1="{l}" x2="{W - 10}" y1="{Hh - 24 - f * (Hh - 40):.0f}" y2="{Hh - 24 - f * (Hh - 40):.0f}" class="grid"/><text x="{l - 6}" y="{Hh - 20 - f * (Hh - 40):.0f}" text-anchor="end" class="tick">{int(f * 100)}%</text>' for f in (0, .5, 1))
         + f'<rect x="{l}" y="16" width="{first * (W - l - 10) / (len(v) - 1):.0f}" height="{Hh - 40}" class="badbg"/><text x="{l + 6}" y="30" class="lab">arm out of view: frames 0–{first}</text>'
         + f'<polyline fill="none" class="line" points="{pts}"/><text x="{(W + l) / 2:.0f}" y="{Hh - 4}" text-anchor="middle" class="tick">frame of Franka place_empty_cup demo 0 (share of robot surface points inside the image)</text></svg>')

# ---- chart: render quality (PSNR vs the real frame)
bars = [("copy the source frame (no render)", bench["searchcam"]["mean"]["copy"]["psnr"], "old"),
        ("R12 camera, render", bench["searchcam"]["mean"]["base"]["psnr"], "old"),
        ("R12 camera + texture bank", bench["searchcam"]["mean"]["texture"]["psnr"], "old"),
        ("refined camera, render", bench["refinedcam"]["mean"]["base"]["psnr"], "new"),
        ("refined camera + texture bank", bench["refinedcam"]["mean"]["texture"]["psnr"], "new")]
x0, w = 250, 330; c_psnr = [f'<svg viewBox="0 0 640 {30 + len(bars) * 32}" role="img" aria-label="render PSNR">']
for p in (0, 5, 10, 15, 20):
    c_psnr.append(f'<line x1="{x0 + p / 22 * w:.0f}" x2="{x0 + p / 22 * w:.0f}" y1="4" y2="{8 + len(bars) * 32}" class="grid"/><text x="{x0 + p / 22 * w:.0f}" y="{22 + len(bars) * 32}" text-anchor="middle" class="tick">{p} dB</text>')
for i, (lab, p, c) in enumerate(bars):
    y = 10 + i * 32
    c_psnr.append(f'<text x="{x0 - 10}" y="{y + 14}" text-anchor="end" class="lab">{lab}</text><rect x="{x0}" y="{y}" width="{p / 22 * w:.1f}" height="20" rx="3" class="bar{c}"/><text x="{x0 + p / 22 * w + 6:.1f}" y="{y + 14}" class="val">{p:.1f}</text>')
c_psnr = "".join(c_psnr) + "</svg>"

# ---- chart: render minutes
x0, w = 190, 330; mx = max(v_["all_min"] for v_ in rm.values()); c_min = [f'<svg viewBox="0 0 640 {12 + len(rm) * 34}" role="img" aria-label="render minutes per task">']
for i, (t, v_) in enumerate(rm.items()):
    y = 8 + i * 34
    c_min.append(f'<text x="{x0 - 10}" y="{y + 16}" text-anchor="end" class="lab">{t.replace("_", " ")}</text>'
                 f'<rect x="{x0}" y="{y}" width="{v_["all_min"] / mx * w:.1f}" height="11" rx="2" class="barold"/><rect x="{x0}" y="{y + 13}" width="{v_["selected_min"] / mx * w:.1f}" height="11" rx="2" class="barnew"/>'
                 f'<text x="{x0 + v_["all_min"] / mx * w + 6:.1f}" y="{y + 16}" class="val">{v_["all_min"]:.0f} → {v_["selected_min"]:.0f} min</text>')
c_min = "".join(c_min) + "</svg>"
tot_a, tot_s = sum(v_["all_min"] for v_ in rm.values()), sum(v_["selected_min"] for v_ in rm.values())
rs = M["render"]["stats"]; (lab_old, st_old), (lab_new, st_new) = list(rs.items())
mcp = next(r for r in rows if r["rig"] == "aloha" and r["task"] == "move_can_pot"); fmc = next(r for r in rows if r["rig"] == "franka" and r["task"] == "move_can_pot")

page = (SB / "tools/r16_showcase_template.html").read_text()
for k, val in {"C_CAM": c_cam, "C_ROUND_A": rounds_chart(rig_a, "Aloha rig, 7 tasks"), "C_ROUND_F": rounds_chart(rig_f, "Franka rig, 5 tasks"), "C_VIS": c_vis,
               "C_PSNR": c_psnr, "C_MIN": c_min, "N_OLD": str(n_old), "N_NEW": str(n_new), "N_ALL": str(len(rows)),
               "MIN_A": f"{tot_a:.0f}", "MIN_S": f"{tot_s:.0f}", "MISS_OLD": f"{100 * st_old['miss_mean']:.0f}", "MISS_NEW": f"{100 * st_new['miss_mean']:.0f}",
               "MCP_OLD": f"{mcp['old_px']:.0f}", "MCP_NEW": f"{mcp['rig_px']:.1f}", "FMC_OLD": f"{fmc['old_px']:.0f}", "FMC_NEW": f"{fmc['rig_px']:.1f}",
               "FR_START": f"{rig_f['start_cam']['reproj_px_median']:.2f}", "FR_END": f"{rig_f['final_cam']['reproj_px_median']:.2f}",
               "AL_START": f"{rig_a['start_cam']['reproj_px_median']:.1f}", "AL_END": f"{rig_a['final_cam']['reproj_px_median']:.2f}",
               "N_TRACKS": str(M["tracks"]["n_tracks"]), "FIRST_VIS": str(first),
               "HOLE_MISS": ", ".join(f"{100 * m:.0f} %" for m in M["holes"]["miss"])}.items():
    page = page.replace("{{" + k + "}}", val)
assert "{{" not in page, page[page.index("{{"):page.index("{{") + 40]
(OUT / "showcase.html").write_text(page); print(OUT / "showcase.html")
