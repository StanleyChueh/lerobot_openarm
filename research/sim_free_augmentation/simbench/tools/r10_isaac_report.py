"""Self-contained local HTML report for the Isaac Sim replay of the 10 real demos (tools/r10_isaac_replay.py).
Usage: r10_isaac_report.py ISAAC_USD.json ISAAC_DECOMP.json OUR_DEPTH.json BODY_COLLISION.stl OUT.html"""
import html
import json
import sys

import numpy as np
from scipy.spatial import ConvexHull

usd, dec, ours, stl, out = sys.argv[1:6]
U = {e["episode"]: e for e in json.load(open(usd))["episodes"]}
Dd = {e["episode"]: e for e in json.load(open(dec))["episodes"]}
O = {r["episode"]: r for r in json.load(open(ours)) if "5dd085b" in r["dataset"]}
eps = sorted(U)
assert eps == sorted(Dd) == sorted(O), (eps, sorted(Dd), sorted(O))

# body collision mesh (body_link0_symp.stl, mm) and its convex hull = what the shipped USD collides with
b = open(stl, "rb").read(); n = int(np.frombuffer(b[80:84], np.uint32)[0])
T = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"].astype(float)
P = T.reshape(-1, 3); hull3 = ConvexHull(P / 1e3)
mesh_vol = abs(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum()) / 6e9


def view(ax, title):
    """SVG silhouette of the mesh (projected triangles) and the outline of its convex hull, axes (h, z) in mm."""
    W, H, s = 300, 420, 0.5  # px per mm
    x0, z0 = 170, 400
    pt = lambda h, z: f"{x0 + s * h:.0f},{z0 - s * z:.0f}"  # noqa: E731
    Q3 = T[:, :, [ax, 2]].copy()
    a = np.cross(Q3[:, 1] - Q3[:, 0], Q3[:, 2] - Q3[:, 0]); Q3[a < 0] = Q3[a < 0][:, ::-1]  # one winding, else front/back faces cancel in the fill
    tris = "".join(f"M{pt(*t[0])}L{pt(*t[1])}L{pt(*t[2])}Z" for t in Q3)
    Q = P[:, [ax, 2]]; hv = Q[ConvexHull(Q).vertices]
    hull = " ".join(pt(*q) for q in hv)
    lab = "x (forward/back)" if ax == 0 else "y (right / left)"
    return (f'<figure><svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}">'
            f'<polygon points="{hull}" class="hull"/><path d="{tris}" class="mesh"/>'
            f'<line x1="{x0}" y1="{z0 - s * 300}" x2="{W - 8}" y2="{z0 - s * 300}" class="ref"/><line x1="{x0}" y1="{z0 - s * 600}" x2="{W - 8}" y2="{z0 - s * 600}" class="ref"/>'
            f'<text x="{W - 8}" y="{z0 - s * 300 - 4}" text-anchor="end" class="ax">z 0.30 m</text><text x="{W - 8}" y="{z0 - s * 600 - 4}" text-anchor="end" class="ax">z 0.60 m</text>'
            f'<text x="{x0}" y="{H - 2}" text-anchor="middle" class="ax">{lab}</text></svg><figcaption>{title}</figcaption></figure>')


def cell(v, unit="mm"):
    if v is None:
        return '<td class="num muted">no contact pair</td>'
    cls = "bad" if v < 0 else "ok"
    return f'<td class="num {cls}">{v:+.1f} {unit}</td>'


rows = []
for e in eps:
    u, d, o = U[e]["kinematic"], Dd[e]["kinematic"], O[e]
    pdu = U[e]["pd"]
    rows.append(f"<tr><td>demo {e}</td><td class='ok'>no contact</td>{cell(o['column_gap_mm'])}"
                f"{cell(u['min_separation_mm'])}<td class='num'>{u['penetrating_frames']}</td>"
                f"{cell(d['min_separation_mm'])}<td class='num'>{d['penetrating_frames']}</td>"
                f"<td class='num'>{pdu['max_body_force_N']:.0f} N</td><td class='num'>{pdu['max_right_joint_dev_from_real_deg']:.1f}°</td></tr>")

n_u = sum(U[e]["kinematic"]["penetrating_frames"] > 0 for e in eps)
n_d = sum(Dd[e]["kinematic"]["penetrating_frames"] > 0 for e in eps)
n_o = sum(O[e]["column_gap_mm"] < 0 for e in eps)
n_f = sum(U[e]["pd"]["max_body_force_N"] > 1 for e in eps)
fr_u = sum(U[e]["kinematic"]["penetrating_frames"] for e in eps); fr_all = sum(U[e]["frames"] for e in eps)
fr_d = sum(Dd[e]["kinematic"]["penetrating_frames"] for e in eps)

# dot chart: per demo, three markers on a shared mm axis (clipped)
lo, hi = -120, 80
X = lambda v: 110 + (max(lo, min(hi, v)) - lo) / (hi - lo) * 520  # noqa: E731
dots = []
for k, e in enumerate(eps):
    y = 30 + k * 28
    dots.append(f'<text x="100" y="{y + 4}" text-anchor="end" class="ax">demo {e}</text><line x1="110" y1="{y}" x2="630" y2="{y}" class="grid"/>')
    for v, c, lab in ((O[e]["column_gap_mm"], "c-ours", "our 3D model"), (Dd[e]["kinematic"]["min_separation_mm"], "c-dec", "Isaac, accurate body"),
                      (U[e]["kinematic"]["min_separation_mm"], "c-usd", "Isaac as shipped")):
        if v is not None:
            clip = "◀ " if v < lo else ""
            dots.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="6" class="{c}"><title>{lab}: {v:+.1f} mm</title></circle>'
                        + (f'<text x="{X(v) + 9:.1f}" y="{y + 4}" class="ax">{clip}{v:.0f}</text>' if v < lo else ""))
zero = X(0)
chart = (f'<svg viewBox="0 0 660 {50 + 28 * len(eps)}" role="img" aria-label="closest approach per demo">'
         f'<line x1="{zero}" y1="12" x2="{zero}" y2="{24 + 28 * len(eps)}" class="zero"/>'
         f'<text x="{zero - 6}" y="10" text-anchor="end" class="ax">◀ inside the body</text><text x="{zero + 6}" y="10" class="ax">gap ▶</text>'
         + "".join(dots) + "".join(f'<text x="{X(t):.1f}" y="{44 + 28 * len(eps)}" text-anchor="middle" class="ax">{t}</text>' for t in range(lo, hi + 1, 40))
         + f'<text x="370" y="{44 + 28 * len(eps) + 14}" text-anchor="middle" class="ax">mm (values below {lo} are clipped)</text></svg>')

U0 = json.load(open(usd))
body_shape = next(s for s in U0["collision_shapes"] if "body_link0" in s["path"])
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Isaac Sim Real Replay</title>
<style>
:root{{--bg:#f7f8f6;--fg:#1d2320;--muted:#5d6762;--card:#fff;--line:#d9ded9;--ok:#1f7a4d;--bad:#b3261e;--ours:#2f5fb3;--dec:#1f7a4d;--usd:#c2410c;--hull:#f6d7c3;--mesh:#5d6762}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151917;--fg:#e6ebe7;--muted:#9aa59f;--card:#1e2421;--line:#333b37;--ok:#5cc391;--bad:#ff8a80;--ours:#8fb3ff;--dec:#5cc391;--usd:#ff9a5c;--hull:#5a3a26;--mesh:#c9d1cc;color-scheme:dark}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:980px;margin:0 auto;padding:28px max(16px,env(safe-area-inset-left)) 60px}}
h1{{font-size:1.7rem;margin:.2em 0;text-wrap:balance}} h2{{font-size:1.15rem;margin:1.8em 0 .5em}}
p,li{{max-width:72ch}} .muted{{color:var(--muted)}} .kicker{{text-transform:uppercase;letter-spacing:.08em;font-size:.75rem;color:var(--muted)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:16px 0}}
.answer{{border-left:5px solid var(--usd)}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:.9rem}} th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{font-weight:600;font-size:.8rem;color:var(--muted)}} .num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.ok{{color:var(--ok)}} .bad{{color:var(--bad);font-weight:600}}
svg{{width:100%;height:auto;display:block}} .ax{{font-size:11px;fill:var(--muted)}} .grid{{stroke:var(--line)}} .zero{{stroke:var(--fg);stroke-dasharray:3 3}} .ref{{stroke:var(--line);stroke-dasharray:4 3}}
.c-ours{{fill:var(--ours)}} .c-dec{{fill:var(--dec)}} .c-usd{{fill:var(--usd)}} .hull{{fill:var(--hull);stroke:var(--usd);stroke-width:1.5}} .mesh{{fill:var(--mesh)}}
.legend span{{display:inline-flex;align-items:center;gap:6px;margin-right:16px;font-size:.85rem}} .legend i{{width:12px;height:12px;border-radius:50%;display:inline-block}}
.views{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}} figure{{margin:0}} figcaption{{font-size:.85rem;color:var(--muted)}}
code{{font-size:.85em;background:var(--line);padding:1px 4px;border-radius:4px;overflow-wrap:anywhere}} pre{{overflow-x:auto;background:var(--card);border:1px solid var(--line);padding:10px;border-radius:8px;font-size:.8rem}}
</style></head><body><main>
<div class="kicker">R10 · OpenArm · Isaac Sim replay of the 10 real Pringles demos</div>
<h1>Isaac Sim also shows contact, and with its shipped body shape far more than our 3D model</h1>
<p class="muted">Robot: <code>{html.escape(U0["usd"].split("IsaacLab/")[-1])}</code> (OPENARM_BI_CFG in your IsaacLab fork, branch openarm-dev). Data: <code>{html.escape(U0["source"])}</code>, observation.state (measured joints). On the real robot none of these 10 demos touched the body.</p>

<div class="card answer"><b>Answer.</b> Yes, the robot still contacts the body in Isaac Sim.
<ul>
<li><b>As shipped</b> (every link collides as one convex hull): {n_u}/10 demos go inside the body, in {fr_u} of {fr_all} frames. When driven by the recorded actions through Isaac's PD motors, the body pushes on the arm in {n_f}/10 demos.</li>
<li>That is mostly an Isaac artefact. Isaac collides the body as one convex hull. The real body is a wide base plate (0.25 × 0.19 m) at the floor, a 60 mm column, and a wide head block on top. The hull wraps all three in one solid block, so at gripper height it is up to about 9 cm wider than the column on each side. The hull is {hull3.volume / mesh_vol:.1f}× the body's real volume.</li>
<li><b>With an accurate body shape</b> (the same mesh cooked as a convex decomposition): {n_d}/10 demos touch, {fr_d} frames in total. That is the same small overlap our 3D model shows ({n_o}/10), so Isaac independently confirms the remaining few-cm error. Isaac uses the same joints, mount and meshes as our URDF, so it cannot remove that error.</li></ul></div>

<h2>Closest approach per demo</h2>
<div class="legend"><span><i style="background:var(--ours)"></i>our 3D model (gripper depth in the body column)</span><span><i style="background:var(--dec)"></i>Isaac, accurate body shape</span><span><i style="background:var(--usd)"></i>Isaac as shipped (convex hull)</span></div>
<div class="card">{chart}</div>
<p class="muted">Isaac values are PhysX's own signed contact separation between body_link0 and the right links 3–7, camera mount and fingers. A demo with no dot for a model had no contact pair within PhysX's contact offset, so it is clear. For deep overlaps with the shipped hull, PhysX reports separations of −370 to −440 mm. Read those as "deep inside the hull", not as a physical depth; the chart clips them at {lo} mm.</p>

<h2>Why the shipped Isaac body is so much bigger</h2>
<div class="views">{view(0, "Side view: body mesh (grey) vs the convex hull Isaac collides with (orange)")}{view(1, "Front view: same")}</div>
<p>The body collision in the USD is <code>{html.escape(body_shape["path"].replace("/World/Robot/", ""))}</code> with <code>physics:approximation = {body_shape["approximation"]}</code>. Arm links 3–7 are convex hulls too, and the fingers are convex decompositions. Dashed lines mark z = 0.30 and 0.60 m, where the gripper passes the column.</p>

<h2>All numbers</h2>
<div class="card scroll"><table><thead><tr><th>Demo</th><th>Real robot</th><th class="num">Our 3D model: gripper vs column</th><th class="num">Isaac shipped: closest</th><th class="num">frames inside</th><th class="num">Isaac accurate body: closest</th><th class="num">frames inside</th><th class="num">Isaac shipped, PD-driven: max body force</th><th class="num">arm pushed off real path</th></tr></thead><tbody>
{''.join(rows)}</tbody></table></div>
<p class="muted">Negative = inside the body. The PD-driven columns drive the arm with the recorded action under gravity, as lerobot-replay drives the real arm. "Pushed off real path" is the largest right-joint difference from the real measured angles. Part of it is ordinary PD tracking error, not contact.</p>

<h2>How this was run</h2>
<ul>
<li><b>Kinematic:</b> each frame, the right and left joints were set to the recorded measured angles. <code>calibration.json</code> maps motor to sim angles with every sign +1 and offset 0, and the gripper is mapped from raw to the 0–0.044 sim range. After one PhysX step, the contact pairs between body_link0 and the right arm were read through the PhysX tensor API (<code>create_rigid_contact_view(...).get_contact_data</code>).</li>
<li><b>Accurate body:</b> the same run with body_link0 and right links 3–7 re-cooked as convex decompositions (64 hulls, voxel resolution 10⁶, shrink-wrap). The change was made in the live stage only; the USD files in the fork are unchanged.</li>
<li>This is a CPU/GPU simulation check only. No robot, no training, nothing pushed.</li></ul>
<pre>python tools/r10_isaac_replay.py --demos results/r10/isaac_replay/demos.json --calib ~/Stanley_ws/lerobot_openarm/calibration.json \\
  --out results/r10/isaac_replay/isaac_usd.json --collision usd --headless      # and --collision decomp
python tools/r10_isaac_report.py isaac_usd.json isaac_decomp.json ../r09/isaac_model_check/depth_original.json body_link0_symp.stl index.html</pre>
</main></body></html>"""
open(out, "w").write(page)
print("wrote", out, len(page) // 1024, "KB", dict(usd=n_u, decomp=n_d, ours=n_o, force=n_f))
