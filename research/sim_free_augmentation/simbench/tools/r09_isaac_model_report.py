"""Local HTML report: does the Isaac Lab real-rig OpenArm model remove the arm-body contact our model shows on real recordings?
Inputs (from r09_eval_clearance.py and r09_column_depth.py): MESH.json with models original/railfix/isaac/isaac_railfix, and one
column-depth JSON per model. Writes OUT_DIR/index.html (self-contained; embeds OUT_DIR/compare3d.html in an iframe if present).
Usage: r09_isaac_model_report.py MESH.json DEPTH_original.json DEPTH_railfix.json DEPTH_isaac.json DEPTH_isaac_railfix.json OUT_DIR"""
import html, json, sys
from pathlib import Path

MODELS = [("original", "Ours, original", "#8a8f98"), ("railfix", "Ours, rail fixed", "#3f7fd0"),
          ("isaac", "Isaac fingers", "#c47a1c"), ("isaac_railfix", "Isaac fingers + rail fixed", "#2e9a6a")]
HITS = {8, 10, 11}  # user-confirmed body contact, v04 eval

mesh = json.loads(Path(sys.argv[1]).read_text())
dep = {k: {(d["dataset"], d["episode"]): d["column_gap_mm"] for d in json.loads(Path(p).read_text())} for (k, _, _), p in zip(MODELS, sys.argv[2:6])}
out = Path(sys.argv[6]); out.mkdir(parents=True, exist_ok=True)
tag = lambda ds: "demo" if "5dd085b" in ds or "real_10_v00" in ds else ("v04" if "v04" in ds else "v00")  # noqa: E731
rows = [dict(set=tag(r["dataset"]), ep=r["episode"], placement=r.get("placement2") or r.get("placement"),
             **{k: dict(mesh=r[k]["min_mm"], part=r[k]["part"].replace("_0", ""), depth=dep[k][(r["dataset"], r["episode"])]) for k, _, _ in MODELS}) for r in mesh]


def summary(k):
    D = [r for r in rows if r["set"] == "demo"]; V = [r for r in rows if r["set"] == "v04"]; Z = [r for r in rows if r["set"] == "v00"]
    hit = [r[k]["depth"] for r in V if r["ep"] in HITS]; non = [r[k]["depth"] for r in V if r["ep"] not in HITS]
    return dict(touch=sum(r[k]["mesh"] <= .05 for r in D), deep=min(r[k]["depth"] for r in D), d8=next(r[k]["depth"] for r in D if r["ep"] == 8),
                d5=next(r[k]["depth"] for r in D if r["ep"] == 5), hits=hit, non=min(non), v00=min(r[k]["depth"] for r in Z))


S = {k: summary(k) for k, _, _ in MODELS}
f = lambda v: f"{v:+.1f}".replace("+", "") if v >= 0 else f"{v:.1f}"  # noqa: E731
srow = "".join(f"<tr><th>{n}</th><td>{S[k]['touch']}/10</td><td class='{'bad' if S[k]['d8'] < 0 else ''}'>{f(S[k]['d8'])}</td>"
               f"<td class='{'bad' if S[k]['d5'] < 0 else ''}'>{f(S[k]['d5'])}</td><td>{', '.join(f(h) for h in S[k]['hits'])}</td><td>{f(S[k]['non'])}</td>"
               f"<td>{f(S[k]['v00'])}</td></tr>" for k, n, _ in MODELS)

# dot chart: one row per recording, x = depth (mm), one dot per model
sel = [r for r in rows if r["set"] == "demo"] + [r for r in rows if r["set"] == "v04" and 4 <= r["ep"] <= 11] + [r for r in rows if r["set"] == "v00" and r["ep"] in (8, 9, 10)]
X0, X1, L, W, RH, T = -32, 32, 190, 720, 22, 34
X = lambda v: L + (max(X0, min(X1, v)) - X0) / (X1 - X0) * (W - L - 20)  # noqa: E731
H = T + RH * len(sel) + 30
svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Depth inside the body column per recording and model">']
svg.append(f'<rect x="{X(X0)}" y="{T - 8}" width="{X(0) - X(X0)}" height="{RH * len(sel) + 8}" fill="var(--hot)"/>')
for v in range(X0, X1 + 1, 8):
    svg.append(f'<line x1="{X(v)}" x2="{X(v)}" y1="{T - 8}" y2="{T + RH * len(sel)}" stroke="var(--line)" stroke-width="{1.6 if v == 0 else 1}"/>'
               f'<text x="{X(v)}" y="{T + RH * len(sel) + 16}" text-anchor="middle" class="ax">{v}</text>')
svg.append(f'<text x="{X(X0) + 4}" y="{T - 14}" class="ax">← inside the body column (model)</text><text x="{X(X1) - 4}" y="{T - 14}" text-anchor="end" class="ax">clear of it →</text>')
for i, r in enumerate(sel):
    y = T + RH * i + RH / 2
    real = "hit the body" if r["set"] == "v04" and r["ep"] in HITS else "no contact"
    lab = {"demo": f"real demo {r['ep']}", "v04": f"v04 eval {r['ep']}", "v00": f"v00 eval {r['ep']}"}[r["set"]]
    svg.append(f'<text x="8" y="{y + 4}" class="lab">{lab}</text><text x="{L - 8}" y="{y + 4}" text-anchor="end" class="{"badt" if real != "no contact" else "ax"}">{real}</text>')
    for k, n, c in MODELS:
        svg.append(f'<circle cx="{X(r[k]["depth"]):.1f}" cy="{y}" r="5" fill="{c}" fill-opacity=".9"><title>{lab}, {n}: {f(r[k]["depth"])} mm ({r[k]["part"]})</title></circle>')
svg.append("</svg>")
legend = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for _, n, c in MODELS)
iframe = '<iframe src="compare3d.html" title="3D comparison of the two robot models" loading="lazy"></iframe>' if (out / "compare3d.html").exists() else ""
best = S["isaac_railfix"]

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Isaac Model Check</title>
<style>
:root{{--bg:#f6f6f3;--fg:#1d2024;--muted:#5d636b;--line:#d9dbd6;--panel:#fff;--bad:#b3261e;--hot:rgba(179,38,30,.07);--accent:#2e9a6a;color-scheme:light}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16181b;--fg:#e7e8e6;--muted:#a0a6ad;--line:#33373c;--panel:#1e2125;--bad:#ff8a80;--hot:rgba(255,138,128,.09);color-scheme:dark}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 Inter,system-ui,-apple-system,"Segoe UI",sans-serif}}
.wrap{{max-width:1040px;margin:0 auto;padding:28px 16px 60px;display:grid;gap:22px}}
h1{{font:600 28px/1.2 "Space Grotesk",Inter,system-ui,sans-serif;margin:0;text-wrap:balance}} h2{{font:600 19px/1.3 "Space Grotesk",Inter,system-ui,sans-serif;margin:0 0 8px}}
p{{margin:0;max-width:72ch}} .muted{{color:var(--muted)}} .mono{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px;display:grid;gap:10px;min-width:0}}
.answer{{border-left:4px solid var(--bad)}}
.tbl{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}} thead th{{font-size:12.5px;color:var(--muted);font-weight:500}}
.bad,.badt{{color:var(--bad);fill:var(--bad)}} .ok{{color:var(--accent)}}
svg{{width:100%;height:auto;display:block}} .ax{{font:11px ui-monospace,monospace;fill:var(--muted)}} .lab{{font:12.5px Inter,system-ui,sans-serif;fill:var(--fg)}} .badt{{font:11px ui-monospace,monospace}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--muted)}} .legend i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}}
iframe{{width:100%;height:860px;border:1px solid var(--line);border-radius:10px;background:var(--panel)}}
ul{{margin:0;padding-left:20px;display:grid;gap:4px;max-width:72ch}}
</style></head><body><div class="wrap">
<header style="display:grid;gap:8px">
<p class="mono muted">R09 model check · {html.escape('ethanCSL/openarm-isaaclab-assets')} @ d763cb36 · IsaacLab openarm-dev b9d17d95 · {len([r for r in rows if r['set'] == 'demo'])} demos + 40 eval rollouts</p>
<h1>Does the Isaac Lab robot model remove the false arm–body contact?</h1>
</header>

<section class="card answer"><h2>Answer: no</h2>
<p>The Isaac Lab model uses the same arm, the same arm mount on the body, the same body and the same hand (with the same over-long rail) as our model,
byte for byte. It differs only in where the fingers sit. With its fingers and our rail fix, the best model still puts the right gripper
<b>{-best['d8']:.1f} mm inside</b> the body column on real demo 8, where the real robot had about 20 mm of gap, and still shows contact in
{best['touch']} of 10 real demos that never touched. About 2 cm of error is left, and it is in where the model places the arm, not in the gripper or body shape.</p></section>

<section class="card"><h2>What is the same and what differs</h2>
<div class="tbl"><table><thead><tr><th>part</th><th>our model (pipeline)</th><th>Isaac Lab model</th><th>same?</th></tr></thead><tbody>
<tr><td>source</td><td class="mono">lerobot_openarm/model/openarm_description.urdf (v10 xacro)</td><td class="mono">IsaacLab …/v1_camera_isaac/urdf/v1_camera.urdf → v1_camera_isaac.usd (+ hand, camera-mount USD layers)</td><td></td></tr>
<tr><td>arm joints 1–7 (origins, axes, limits)</td><td colspan="2">identical</td><td class="ok">yes</td></tr>
<tr><td>arm mount on the body</td><td colspan="2" class="mono">xyz (0, ∓0.031, 0.698) m, rpy (±90°, 0, 0)</td><td class="ok">yes</td></tr>
<tr><td>body and arm link collision meshes</td><td colspan="2">same files (sha256 match, e.g. body_link0_symp 6c18bbf7)</td><td class="ok">yes</td></tr>
<tr><td>hand / rail</td><td>hand.stl on link7, rail to ±84.1 mm</td><td>same hand.stl, added as a USD layer at the same pose, rail ±84.1 mm</td><td class="ok">yes</td></tr>
<tr><td>finger mounting</td><td class="mono">on hand, z 115.1 mm from link7, y ∓6 mm, closes to 0</td><td class="mono">on link7, z 102.5 mm, y ∓5 mm, closes to 5.06 mm</td><td class="bad">no</td></tr>
<tr><td>wrist camera mount</td><td>7 CAD collision parts from the pipeline config</td><td>camera-mount USD layer (convex decomposition)</td><td>similar</td></tr>
</tbody></table></div></section>

<section class="card"><h2>Results on real recordings</h2>
<p class="muted">Depth = how far the model puts the right gripper inside the body column (negative = inside), worst frame of each recording; every frame is checked.
Real demos never touched the body. v04 eval trials 8, 10 and 11 did (user-confirmed); the others did not.</p>
<div class="tbl"><table><thead><tr><th>model</th><th>real demos touching in the model</th><th>demo 8, mm</th><th>demo 5, mm</th><th>v04 hits 8 / 10 / 11, mm</th><th>deepest v04 non-hit, mm</th><th>deepest v00 eval, mm</th></tr></thead>
<tbody>{srow}</tbody></table></div>
<div class="legend">{legend}</div>
{''.join(svg)}
<p class="muted">Red band: the model says the gripper is inside the body. A correct model would put every “no contact” row to the right of 0 and the
“hit the body” rows near 0. All four models leave real demos 5 and 8 inside, and none separates the trials that hit from the ones that did not.</p></section>

<section class="card"><h2>The two models in 3D at the closest real frames</h2>
<p class="muted">Demo 8 frame 65 is the finger's deepest frame. Use “Both” to see where the two grippers differ. Needs an internet connection for the 3D library.</p>
{iframe}</section>

<section class="card"><h2>What this means and what is next</h2>
<ul>
<li>Neither the gripper rail nor the finger mounting explains the false contact; together they move the gripper by at most a few mm.</li>
<li>The arm, its mount and the body are the same in both models, so the Isaac model inherits the same ~2 cm error. The remaining suspects are the arm pose on the real
robot: joint zero offsets, the real arm mount / body version (your column measures 58 mm, the CAD 60 mm), or sag.</li>
<li>Next: fit those three causes against the recordings you already have (demos never touch; v04 trials 8, 10, 11 touch), check the result against the camera images,
and only then use the corrected model for collision-free planning.</li>
<li>Open question for you: which finger mounting matches the real gripper, ours (fingers 115 mm from link 7) or the Isaac one (102.5 mm)?</li>
</ul></section>
<p class="muted mono">Data: mesh.json, depth_*.json in this folder. Tools: simbench/tools/r09_eval_clearance.py, r09_column_depth.py, r09_isaac_finger_variant.py, r09_isaac_model_report.py.</p>
</div></body></html>"""
(out / "index.html").write_text(page); print(out / "index.html", len(page) // 1024, "KB")
