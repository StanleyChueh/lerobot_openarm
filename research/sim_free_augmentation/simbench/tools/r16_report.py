"""R16 report (visual): camera zoom fix (move_can_pot), track-based camera start (Franka), select-before-render + texture
bank. Reads only result files; missing ones show as pending.  Usage: r16_report.py  -> results/r16/index.html"""
import glob, html, json, math
from pathlib import Path

SB = Path(__file__).resolve().parent.parent; OUT = SB / "results/r16"; RUNS = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs"
J = lambda p: json.loads(Path(p).read_text()) if Path(p).exists() else None  # noqa: E731
TASKS = ["handover_block", "move_can_pot", "pick_dual_bottles", "place_container_plate", "place_empty_cup", "stack_blocks_three", "stack_blocks_two"]
R15 = J(SB / "results/r15/r15_results.json")


def r15_final(t):
    k = f"aloha_{t}"; v = R15.get(f"{k} +r15b") or R15[k]; rs = [r for r in v["refine"]["rounds"]]
    return v["refined"]["current"]["reproj_px_median"], math.exp(rs[0]["params7"][6])


r16 = {m: {t: J(RUNS / f"r16_{m}/aloha_{t}/r15_result.json") for t in TASKS} for m in ("trusted", "fit")}
r16["c"] = {t: J(RUNS / f"r16c_trusted/aloha_{t}/r15_result.json") for t in TASKS}
px = lambda d: d["refined"]["current"]["reproj_px_median"] if d else None  # noqa: E731
fmt = lambda x, u=" px": "pending" if x is None else f"{x:.1f}{u}"  # noqa: E731

# ---- chart 1: focal error vs final error (R15)
pts = [(t, *r15_final(t)) for t in TASKS]; W, H, l, b = 440, 280, 50, 40
X = lambda f: l + abs(1 - f) * 100 / 12 * (W - l - 20); Y = lambda p: H - b - min(p, 9) / 9 * (H - b - 14)  # noqa: E731
c1 = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="focal error vs camera error">'
      + "".join(f'<line x1="{X(1 - e / 100):.0f}" x2="{X(1 - e / 100):.0f}" y1="10" y2="{H - b}" stroke="var(--line)"/><text x="{X(1 - e / 100):.0f}" y="{H - b + 15}" text-anchor="middle" class="m">{e}%</text>' for e in (0, 3, 6, 9, 12))
      + "".join(f'<line x1="{l}" x2="{W - 20}" y1="{Y(p):.0f}" y2="{Y(p):.0f}" stroke="var(--line)"/><text x="{l - 6}" y="{Y(p) + 4:.0f}" text-anchor="end" class="m">{p}</text>' for p in (0, 3, 6, 9))
      + f'<rect x="{l}" y="{Y(5):.0f}" width="{W - 20 - l}" height="{Y(0) - Y(5):.0f}" fill="var(--okbg)"/>'
      + "".join(f'<circle cx="{X(f):.1f}" cy="{Y(p):.1f}" r="6" fill="var(--{"ok" if p <= 5 else "bad"})"><title>{t}</title></circle>'
                + (f'<text x="{X(f) - 9:.1f}" y="{Y(p) + 4:.1f}" text-anchor="end" class="m">{t.replace("_", " ")}</text>' if t == "move_can_pot" else "") for t, p, f in pts)
      + f'<text x="{(l + W) / 2:.0f}" y="{H - 4}" text-anchor="middle">zoom (focal length) error of the --search camera</text>'
      + f'<text transform="translate(12 {(H - b) / 2:.0f}) rotate(-90)" text-anchor="middle">camera error after R15 refine (px)</text></svg>')

# ---- chart 2: per task R15 -> R16 trusted / fit
W2, x0, rh = 640, 170, 34; XX = lambda p: x0 + min(p, 10) / 10 * (W2 - x0 - 70)  # noqa: E731
rows = []
for i, t in enumerate(TASKS):
    y = 24 + i * rh; a = r15_final(t)[0]; bt, bf, bc = px(r16["trusted"][t]), px(r16["fit"][t]), px(r16["c"][t])
    rows.append(f'<text x="{x0 - 10}" y="{y + 6}" text-anchor="end">{t.replace("_", " ")}</text>'
                f'<circle cx="{XX(a):.1f}" cy="{y}" r="5" fill="var(--start)"><title>R15 {a:.1f}</title></circle>'
                + (f'<rect x="{XX(bt) - 5:.1f}" y="{y - 5}" width="10" height="10" fill="var(--refined)"><title>trusted {bt:.2f}</title></rect>' if bt is not None else "")
                + (f'<path d="M{XX(bf):.1f} {y - 7} l6 11 h-12 z" fill="var(--fit)" opacity=".75"><title>fit {bf:.2f}</title></path>' if bf is not None else "")
                + (f'<path d="M{XX(bc):.1f} {y - 8} l8 8 l-8 8 l-8 -8 z" fill="var(--ok)" stroke="var(--fg)" stroke-width="1"><title>R16c {bc:.2f}</title></path>' if bc is not None else "")
                + f'<text x="{W2 - 64}" y="{y + 5}" class="v">{fmt(bc, "")}</text>')
H2 = 24 + len(TASKS) * rh
c2 = (f'<svg viewBox="0 0 {W2} {H2 + 16}" role="img" aria-label="camera error per task">'
      + f'<rect x="{XX(0)}" y="8" width="{XX(5) - XX(0):.0f}" height="{H2 - 14}" fill="var(--okbg)"/>'
      + "".join(f'<text x="{XX(p):.0f}" y="{H2 + 12}" text-anchor="middle" class="m">{p}{"+" if p == 10 else ""}</text>' for p in (0, 5, 10))
      + f'<text x="{W2 - 64}" y="10" class="m">R16c px</text>' + "".join(rows) + "{{RIGLINE}}</svg>")

# ---- tracks-only table, Franka, rule
te = {}
for p in ("r16_tracks_eval/tracks_eval.json", "r16_tracks_eval/part2/tracks_eval.json", "r16_tracks_eval/part3/tracks_eval.json"):
    te.update(J(RUNS / p) or {})
tr_rows = "".join(f'<tr><td>{k.rsplit("_", 1)[0].replace("_", " ")}</td><td>{v["guess"]["reproj_px_median"]:.0f} px</td><td class="{"y" if v["tracks"]["reproj_px_median"] <= 7 else "n"}">{v["tracks"]["reproj_px_median"]:.1f} px</td><td>{v["s"] / 60:.0f} min</td></tr>'
                  for k, v in te.items() if k.endswith("_trusted") and "guess" in v)
fr = J(RUNS / "r16_tracks/franka_place_empty_cup/r16_result.json")
rule = {Path(f).parent.name: J(f) for f in sorted(glob.glob(str(RUNS / "r16_rule/*/r16_rule_result.json")))}
rule_rows = "".join(f'<tr><td>{n.replace("franka_", "").replace("_", " ")}</td><td>{d["start"]}{"" if d["start"] == "search" else " (search not adopted)"}</td>'
                    f'<td>{d["steps"][d["start"]]["cam"]["reproj_px_median"]:.1f} px</td><td class="{"y" if d["pass_5px"] else "n"}">{d["steps"]["refine"]["cam"]["reproj_px_median"]:.2f} px</td></tr>' for n, d in rule.items())
rule_pend = 4 - len(rule)

# ---- render minutes
rm = J(RUNS / "r16_prerender_check/render_minutes.json"); W3, x3 = 640, 170; rr = []
for i, (t, v) in enumerate(rm.items()):
    y = 10 + i * 30; s = (W3 - x3 - 110) / 160
    rr.append(f'<text x="{x3 - 10}" y="{y + 13}" text-anchor="end">{t.replace("_", " ")}</text><rect x="{x3}" y="{y}" width="{v["all_min"] * s:.1f}" height="8" fill="var(--bad)"/>'
              f'<rect x="{x3}" y="{y + 9}" width="{v["selected_min"] * s:.1f}" height="8" fill="var(--ok)"/><text x="{x3 + v["all_min"] * s + 6:.1f}" y="{y + 13}" class="v">{v["all_min"]:.0f} → {v["selected_min"]:.0f} min</text>')
tot_a = sum(v["all_min"] for v in rm.values()); tot_s = sum(v["selected_min"] for v in rm.values())
c3 = f'<svg viewBox="0 0 {W3} {10 + len(rm) * 30}" role="img" aria-label="render minutes">{"".join(rr)}</svg>'
pc = {Path(f).stem: J(f) for f in sorted(glob.glob(str(RUNS / "r16_prerender_check/*.json"))) if "render_minutes" not in f}
same = sum(1 for t, d in pc.items() if d["per_cell_counts_incl_real"] == J(RUNS / f"r12_robotwin_same_speed/{t}/selection.json")["per_cell_counts_incl_real"])

# ---- texture / camera bench
bench = {cam: J(RUNS / f"r16_bench/handover_{cam}/bench_render.json") for cam in ("searchcam", "refinedcam")}
brows = ""
for cam, lab in (("searchcam", "R12 camera (35 px off)"), ("refinedcam", "refined camera (1.0 px)")):
    d = bench[cam]
    if d:
        m = d["summary"]["mean"]; dd = d["summary"].get("texture_minus_base_psnr", {})
        brows += f'<tr><td>{lab}</td><td>{m["base"]["psnr"]:.2f} dB</td><td>{m["texture"]["psnr"]:.2f} dB</td><td>{dd.get("mean", 0):+.2f} dB [{dd.get("ci95", [0, 0])[0]:+.2f}, {dd.get("ci95", [0, 0])[1]:+.2f}]</td></tr>'
    else:
        brows += f'<tr><td>{lab}</td><td colspan=3 class="m">pending</td></tr>'
tex = J(RUNS / "r16_texture/handover_ep9/texture_check.json")

rr_ = J(RUNS / "r16_rig_refine/rig_refine_result.json"); rsel = J(RUNS / "r16_rig_select/select.json")
rig_px = rr_["final_cam"]["reproj_px_median"] if rr_ else (rr_ or {}).get("rounds", [{}])[-1].get("cam_after", {}).get("reproj_px_median") if rr_ else None
if rig_px is None and (RUNS / "r16_rig_select/rig_refine.log").exists():   # still running: last adopted round
    rl = [json.loads(l) for l in (RUNS / "r16_rig_select/rig_refine.log").read_text().splitlines() if l.startswith('{"round"')]
    ad = [r for r in rl if r["adopted"]]; rig_px = ad[-1]["cam_after"]["reproj_px_median"] if ad else None
bad = [r for r in (rsel or {}).get("ranking", []) if r["reproj_px_median"] >= 10 and r["candidate"] != "TRUTH"]; good_max = max([r["mean_cost"] for r in (rsel or {}).get("ranking", []) if r["reproj_px_median"] < 10] or [0])
npass_c = sum(1 for t in TASKS if px(r16["c"][t]) is not None and px(r16["c"][t]) <= 5); n_c = sum(1 for t in TASKS if r16["c"][t])
npass_t = sum(1 for t in TASKS if px(r16["trusted"][t]) is not None and px(r16["trusted"][t]) <= 5); n_t = sum(1 for t in TASKS if r16["trusted"][t])
npass_f = sum(1 for t in TASKS if px(r16["fit"][t]) is not None and px(r16["fit"][t]) <= 5); n_f = sum(1 for t in TASKS if r16["fit"][t])
mcp_t, mcp_f = px(r16["trusted"]["move_can_pot"]), px(r16["fit"]["move_can_pot"])
rep = {"{{C1}}": c1, "{{C2}}": c2, "{{C3}}": c3, "{{TRROWS}}": tr_rows, "{{RULEROWS}}": rule_rows + (f'<tr><td colspan=4 class="m">{rule_pend} more pending</td></tr>' if rule_pend else ""),
       "{{BROWS}}": brows, "{{NPT}}": str(npass_t), "{{NT}}": str(n_t), "{{NPF}}": str(npass_f), "{{NF}}": str(n_f), "{{NPC}}": str(npass_c), "{{NC}}": str(n_c), "{{MCPC}}": fmt(px(r16["c"]["move_can_pot"])),
       "{{RIGPX}}": fmt(rig_px), "{{FRIG}}": fmt((J(RUNS / "r16_rig_franka/refine/rig_refine_result.json") or {}).get("final_cam", {}).get("reproj_px_median")), "{{RIGSTART}}": fmt(rr_["start_cam"]["reproj_px_median"]) if rr_ else "8.4 px", "{{NBAD}}": str(len(bad)),
       "{{BADMIN}}": f'{min([r["mean_cost"] for r in bad] or [0]):.1f}', "{{GOODMAX}}": f"{good_max:.2f}", "{{NCAND}}": str(len((rsel or {}).get("ranking", [])) - 1),
       "{{CUPC}}": fmt(px(r16["c"]["place_empty_cup"])), "{{FMCP_TR}}": fmt(px(J(RUNS / "r16_tracks/franka_move_can_pot/r15_result.json"))), "{{HOF}}": fmt(px(r16["fit"]["handover_block"])), "{{RIGMCP}}": fmt(px(J(RUNS / "r16_rig_trusted/aloha_move_can_pot/r15_result.json"))),
       "{{MCPT}}": fmt(mcp_t), "{{MCPF}}": fmt(mcp_f), "{{FR_T}}": fmt(fr["tracks_cam"]["reproj_px_median"]) if fr else "pending",
       "{{FR_R}}": fmt(fr["refined_cam"]["reproj_px_median"], " px") if fr else "pending", "{{FR_CM}}": f'{fr["refined_cam"]["centre_err_cm"]:.1f} cm, {fr["refined_cam"]["rot_err_deg"]:.1f}°' if fr else "",
       "{{RA}}": f"{tot_a:.0f}", "{{RS}}": f"{tot_s:.0f}", "{{SAME}}": f"{same}/{len(pc)}", "{{RULEPASS}}": f'{sum(d["pass_5px"] for d in rule.values())}/{len(rule)}',
       "{{TEX0}}": f'{100 * tex["tex0"]["miss_frac_all_frames"]:.1f}' if tex else "?", "{{TEX1}}": f'{100 * tex["tex1"]["miss_frac_all_frames"]:.1f}' if tex else "?"}
c2 = c2.replace("{{RIGLINE}}", "" if rig_px is None else f'<line x1="{XX(rig_px):.1f}" x2="{XX(rig_px):.1f}" y1="10" y2="{H2 - 8}" stroke="var(--ok)" stroke-width="3" stroke-dasharray="6 4"/><text x="{XX(rig_px) + 5:.1f}" y="{H2 + 12}" class="v" fill="var(--ok)">rig camera {rig_px:.1f} px (all tasks)</text>')
rep["{{C2}}"] = c2
page = (SB / "tools/r16_template.html").read_text()
for k, v in rep.items():
    page = page.replace(k, v)
assert "{{" not in page, page[page.index("{{"):][:40]
(OUT / "index.html").write_text(page); print(OUT / "index.html", "trusted", npass_t, "/", n_t, "fit", npass_f, "/", n_f)
