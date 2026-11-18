"""Write the local R08 v05 report (index.html) from r08_compare_versions.py outputs and the v05 run files.
Usage: r08_v05_report.py REPORT_DIR RUN_DIR DATASET_DIR"""
import collections, html, json, sys
from pathlib import Path

rep, run, data = map(Path, sys.argv[1:4])
S = json.loads((rep / "summary.json").read_text())
E = json.loads((rep / "episodes.json").read_text())
T = json.loads((rep / "target_proposals.json").read_text())
sel = json.loads((run / "selection.json").read_text())
why = collections.Counter()
fam_tot, fam_ok = collections.Counter(), collections.Counter()
for g in ("all", "extra"):
    for f in sorted((run / g / "candidates").glob("ep*/checks.json")):
        for v in json.loads(f.read_text()).values():
            fam_tot[v["family"]] += 1; fam_ok[v["family"]] += v["pass"]
            if v["pass"]:
                continue
            err = str(v.get("error", "")); s = (v.get("swept_clearance") or {}).get("failure") or {}
            if "no feasible clearance direction" in err and "body_link0" in err:
                why["arm would pass within 20 mm of the body at the grasp (repair cannot move it without moving the grasp)"] += 1
            elif "no feasible clearance direction" in err:
                why["repair: no safe direction (other pair)"] += 1
            elif "exceeds state limits" in err:
                why["repair needs a joint beyond its limit (mostly left shoulder link 0 / link 2)"] += 1
            elif "contact TCP shifted" in err:
                why["repair would move the grasp point > 1 mm"] += 1
            elif "necessary-condition" in err:
                why["existing speed / acceleration / joint-limit gates"] += 1
            elif s:
                p = s.get("pair", [])
                why["certificate: object too close to a non-grasping link" if any("object" in x for x in p) else
                    "certificate: arms too close (inter-arm)" if len({"left" in x for x in p}) == 2 else "certificate: other robot pair"] += 1
            else:
                why["existing gates (IK, placement, visibility, ...)"] += 1
edited = {v: min(r["body_min_edited_mm"] for r in E if r["version"] == v and r["body_min_edited_mm"] is not None) for v in S}
under20 = {v: sum(r["body_min_edited_mm"] is not None and r["body_min_edited_mm"] < 20 for r in E if r["version"] == v) for v in S}
targets = collections.defaultdict(list)
for r in T:
    targets[tuple(r["pos"])].append(r["ok"])
usable = sum(any(v) for v in targets.values())
rows = [("Synthetic episodes", "synthetic", None),
        ("Pass the R08 self-collision certificate (same check re-run on saved arrays)", "certified", None),
        ("Episodes whose generated (edited) motion comes within 20 mm of the body", None, under20),
        ("Closest generated (edited) frame to the body, mm", None, {k: f"{v:.1f}" for k, v in edited.items()}),
        ("Episodes with modeled body contact anywhere (incl. copied real-demo frames)", "body_contact_0mm", None),
        ("3 cm cells covered by synthetic targets", "cells_3cm", None),
        ("Training episodes within 4 cm of the 3 rear-left eval starts", "rear_left_counts", None),
        ("Mean training density, rear-right eval starts", None, {v: f"{S[v]['regions']['rear-right']:.1f}" for v in S}),
        ("Mean training density, front-left / front-right / middle", None,
         {v: " / ".join(f"{S[v]['regions'][k]:.1f}" for k in ("front-left", "front-right", "middle")) for v in S}),
        ("Render distortion score, p95 (lower is better)", None, {v: f"{S[v]['distortion_p95']:.2f}" for v in S})]
th = "".join(f"<th>{v}</th>" for v in S)
body = "".join(f"<tr><td>{html.escape(n)}</td>" + "".join(f"<td>{html.escape(str(d[v] if d else S[v][k]))}</td>" for v in S) + "</tr>" for n, k, d in rows)
rej = "".join(f"<tr><td>{n}</td><td>{html.escape(k)}</td></tr>" for k, n in why.most_common())
fam = "".join(f"<tr><td>{k}</td><td>{fam_ok[k]} / {n}</td></tr>" for k, n in fam_tot.items())
W = [
    ("The rear-left of the table is outside the certified workspace.",
     f"In the rear band (x &lt; 0.215 m) only {sum(any(v) for p, v in targets.items() if p[0] < .215)} of "
     f"{sum(1 for p in targets if p[0] < .215)} proposed targets are usable, all on the right side (y &le; 0); left of centre only "
     f"{sum(any(v) for p, v in targets.items() if p[0] < .215 and p[1] > 0)} pass. Almost every rejection is the modeled right "
     "hand passing within 20 mm of the body column during the grasp. The rear-left eval starts are 4.8-7.3 cm from the nearest "
     "usable target, and the rear-right starts 2.1-3.8 cm (edge of the region, density 3.0 vs 10.25 in v04). Do not evaluate "
     "rear-left with this policy, and treat rear-right as marginal. Ways to win it back: recalibrate the right arm (the URDF "
     "already puts the real, collision-free demos 2/5/7/8 within 0-20 mm of the body, so the model is pessimistic there; the "
     "Stage 1 joint-offset fit missed its 1 px bar); record a few real demos in the rear band (the source grasp approach is what "
     "forces the hand next to the body); or add a grasp-approach variation that tilts the hand away from the body."),
    ("Upper-left targets are blocked by the older speed/acceleration gates and by joint limits.",
     "The grey crosses in the safe-workspace map are targets reachable only with faster motion than the real demos or with "
     "repairs that hit the left shoulder limit. These are not collision failures."),
    ("Rendering of moved arms is still the weakest part of the picture.",
     "The v05 side-by-side frame (a handover) shows smeared textures on both arms. The p95 distortion score is lower than "
     "v04 mainly because v05's shifts are smaller (mean 5.4 vs 6.9 cm; 10 vs 15 episodes at 10 cm or more). The R08 Stage 3 distortion work (texture atlas, spill gate) is still open."),
    ("Safety is certified in the robot model only.",
     "The OpenArm wrist camera mount and cable are not in the gate: in the model they touch the robot in recorded demos, so "
     "their CAD placement is wrong and is not trusted. Controller tracking error, the cable's flex and the real arm "
     "calibration are not covered. Copied real-demo frames are trusted because the source demos are assumed collision-free; "
     f"{S['v05']['body_contact_0mm']} v05 episodes contain such frames that the model shows touching the body."),
    ("Grasped-object geometry is approximate.",
     "The can's reconstructed grasp pose sits up to 34 mm inside the hand in the real demos. Object checks therefore allow "
     "the holding hand over the source approach-to-release window and check the object only against the body, the other "
     "arm and upstream links."),
    ("Low yield and two mid-run amendments.",
     f"Only {sum(fam_ok.values())} / {sum(fam_tot.values())} proposals passed; 100 were reached by adding a 1.5 cm-offset "
     "target lattice (Amendment 2). Amendment 1 widened the grasp window to the source approach after attempt 1 rejected every "
     "grasp. Both are recorded in protocol.md; no robot-robot margin was changed. One run, not yet independently audited."),
    ("Transfer to other robots is only preflighted.",
     "OpenArm wipe-board and RoboTwin Aloha (3 tasks) passed the CPU preflight but were not generated. Aloha's own links 2 and 5 "
     "sit 11.7 mm apart in its folded pose (20 mm free margin), so edited motion near that pose will be rejected. LIBERO "
     "Franka is blocked: no local LIBERO demos with joint states."),
]
weak = "".join(f"<li><b>{t}</b> {d}</li>" for t, d in W)
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenArm Pringles v05</title><style>
:root{{--fg:#1d1d1f;--bg:#fff;--mut:#666;--line:#ddd;--ok:#2a9d8f;--bad:#e63946}}
@media (prefers-color-scheme:dark){{:root{{--fg:#eee;--bg:#161616;--mut:#aaa;--line:#333}}}}
body{{font:15px/1.5 system-ui,sans-serif;color:var(--fg);background:var(--bg);max-width:1180px;margin:0 auto;padding:16px}}
table{{border-collapse:collapse;margin:8px 0 20px;width:100%}}td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}}
th{{font-weight:600}}img{{max-width:100%;border:1px solid var(--line);border-radius:6px}}.mut{{color:var(--mut)}}code{{font-size:13px}}
li{{margin-bottom:10px}}h2{{margin-top:32px}}</style></head><body>
<h1>OpenArm Pringles v05: self-collision-safe synthetic data</h1>
<p class="mut">Local review copy, not pushed. Dataset: <code>{html.escape(str(data))}</code> ({sel['selected']} synthetic + 10 real = 110 episodes,
28,384 frames, 3 cameras). Code: branch <code>r08-general-clearance</code>; protocol <code>results/r08/general_clearance/protocol.md</code>.</p>
<h2>What changed</h2>
<p>Every synthetic episode must now hold a clearance certificate: on every generated frame, and on the motion between frames, each pair of robot parts that
are not direct neighbours stays at least 20 mm apart in the URDF model (2 mm for local mechanical neighbours). The pairs cover the right arm against the
body column, the arms against each other, and links against links of the same arm. Commands are checked as well as states. Recorded real-demo frames that are
copied unchanged are trusted, and the grasped can is checked against the body and the other arm. Proposals that cannot be repaired are discarded,
so unsafe can positions simply get no data. The rules use only the URDF and config fields, so the same code runs on other tasks and robots.</p>
<h2>v03 vs v04 vs v05</h2><table><tr><th></th>{th}</tr>{body}</table>
<p class="mut">v03 = published v03r2 loose set, v04 = R04 even N=100 set. All three were re-checked with the same frozen R08 rules on their saved candidate arrays.
The v05 synthetic arrays in the dataset are bit-identical to the certified ones (100/100); the 10 real episodes are bit-identical to the source.</p>
<h2>Where the data sits in the arena</h2><img src="distribution.png" alt="Object positions of real and synthetic episodes for v03, v04 and v05, with density maps">
<p class="mut">Top: synthetic can positions (green = passes R08, red = fails), real source demos (stars), eval starts (circles), rear-left eval starts (purple, 4 cm).
Bottom: training episodes within 4 cm of each grid point.</p>
<h2>Which can positions are safe</h2><img src="safe_target_map.png" alt="Map of usable and blocked can targets">
<p>{usable} of {len(targets)} proposed targets are usable. Yield by family:</p><table><tr><th>family</th><th>passed / proposed</th></tr>{fam}</table>
<h3>Why proposals were rejected</h3><table><tr><th>count</th><th>reason</th></tr>{rej}</table>
<h2>Side by side near the rear-left</h2><img src="rear_left_side_by_side.png" alt="Body-camera frames from v03, v04 and v05 near the rear-left">
<p class="mut">Each panel: the synthetic episode whose can target is closest to the rear-left eval starts, at its generated frame closest to the body. v03 and v04 drive the
right hand into the body in the model (0.0 mm). v05 has no rear-left episode; its closest is at [0.195, 0.035] and keeps 20.6 mm (that frame also shows the remaining rendering smear on moved arms).</p>
<h2>Current weaknesses and next improvements</h2><ol>{weak}</ol>
<p class="mut">Compute: plan + check 98 min (two GPUs in parallel), render 36 min, build 21 min, verify 5 min. No Hub upload, training or robot use.</p>
</body></html>"""
(rep / "index.html").write_text(page)
print(rep / "index.html")
