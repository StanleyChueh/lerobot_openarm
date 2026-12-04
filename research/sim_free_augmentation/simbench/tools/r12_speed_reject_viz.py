"""R12 speed/acceleration rejections (read-only): render candidates that the joint speed/acceleration gate rejected and
that were aimed at spawn-area cells left empty, so a person can judge whether the motion is acceptable.

Gate (sfagen checks.quick_failure): per joint, max |d action|*fps <= 1.25 x and max |d2 action|*fps^2 <= 1.5 x the
largest value over this group's source demos. Per example: source | synthetic video in real time, and per-frame
  * joint speed and acceleration of the worst joint as a ratio to that joint's source maximum,
  * IK position error (the gate also rejects > ik_pos_mm while holding / > ik_blend_pos_mm elsewhere),
  * tool-centre speed of the moved arm against the source at the same source moment (the "same speed" rule).
Per task up to 2 examples: median-severity "speed/accel only" and "speed/accel + IK error".
Usage: r12_speed_reject_viz.py RUN_DIR OUT_DIR TASK [TASK ...]   (GPU via CUDA_VISIBLE_DEVICES)"""
import base64, collections, gc, html, io, json, re, shutil, subprocess, sys, tempfile, xml.etree.ElementTree as ET
from pathlib import Path

import cv2, numpy as np, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent; SF = HERE.parents[1] / "sfagen"; CFG = HERE.parent / "configs/robotwin/r12"
sys.path.insert(0, str(SF)); sys.path.insert(0, str(HERE))
import r11_arena as A  # noqa: E402
RUN, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); TASKS = sys.argv[3:]
(OUT / "media").mkdir(parents=True, exist_ok=True)


def empty_cells(T):
    cnt = collections.Counter()
    for g in A.groups(T):
        for p in yaml.safe_load((CFG / f"{T}_{g}.yaml").read_text())["variations"]["object_targets"]["source_positions_xy_m"].values():
            cnt[A.cell(p)] += 1
    for s in json.loads((RUN / T / "selection.json").read_text())["selection"]:
        cnt[A.cell(s["pos"])] += 1
    return {c for c in A.arena_cells(T) if cnt[c] == 0}


def rejected(T, empty):
    """Speed/accel-rejected candidates aimed at empty cells: (group, episode, key, check, target)."""
    out = []
    for g in A.groups(T):
        P = yaml.safe_load((CFG / f"{T}_{g}.yaml").read_text())["variations"]["object_targets"]["positions_xy_m"]
        for f in sorted((RUN / T / g / "candidates").glob("ep*/checks.json")):
            e = int(f.parent.name[2:])
            for key, v in json.loads(f.read_text()).items():
                rs = v.get("fast_rejection_reasons") or []
                m = re.search(r"_target_(\d+)$", key)
                if m and ({"speed", "accel"} & set(rs)) and A.cell(P[int(m.group(1))]) in empty:
                    out.append((g, e, key, v, P[int(m.group(1))]))
    return out


def pick(rows):
    sev = lambda r: max(r[3]["speed_ratio_to_real_max"] / 1.25, r[3]["accel_ratio_to_real_max"] / 1.5)  # noqa: E731
    ex = []
    for name, f in (("speed/accel only", lambda r: not {"ik", "ik_blend"} & set(r[3]["fast_rejection_reasons"])),
                    ("speed/accel + IK error", lambda r: bool({"ik", "ik_blend"} & set(r[3]["fast_rejection_reasons"])))):
        s = sorted((r for r in rows if f(r)), key=sev)
        if s:
            ex.append((name, s[len(s) // 2]))
    return ex


def urdf_vel(path):
    return {j.get("name"): float(j.find("limit").get("velocity")) for j in ET.parse(path).getroot().iter("joint") if j.find("limit") is not None and j.find("limit").get("velocity")}


def mp4(frames, fps, path):
    h, w = frames[0].shape[:2]
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(path)], input=np.stack(frames).tobytes())
    assert p.returncode == 0, path


def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=90, bbox_inches="tight"); plt.close(fig); return base64.b64encode(b.getvalue()).decode()


def run_example(T, g, e, key, v, target, label, n):
    from sfagen.context import Context
    from sfagen.recon import Recon
    from sfagen.checks import Checker
    from sfagen.generate import load_candidate
    from sfagen.render import Renderer, candidate_frames_tw
    tmp = Path(tempfile.mkdtemp(prefix="r12spd_")); work = tmp / "w"; work.mkdir()
    shutil.copytree(RUN / T / g / "cache", work / "cache"); (work / "candidates").symlink_to(RUN / T / g / "candidates")  # run stays read-only
    for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
        shutil.copy2(RUN / T / g / f, work / f)
    ctx = Context(str(CFG / f"{T}_{g}.yaml"), str(work)); ck = Checker(ctx); env = ck.envelope(ctx.episodes())
    rec = Recon(ctx, e, "cuda:0"); c = load_candidate(ctx, rec, key); r = rec.robot; fps = ctx.src.fps
    idx = [i for s in r.arms for i in r.sidx[s]]; names = [j for s in r.arms for j in ctx.cfg["robot"]["arms"][s]["joints"]]
    Acur = c["action"][:, idx]; vs = np.abs(np.diff(Acur, axis=0)) * fps; ac = np.abs(np.diff(Acur, 2, axis=0)) * fps ** 2
    vr = vs / np.maximum(env["speed"], 1e-9); ar = ac / np.maximum(env["accel"], 1e-9)
    jv, ja = int(vr.max(0).argmax()), int(ar.max(0).argmax())
    tau = np.asarray(c.get("tau", np.arange(len(c["state"]))), float); si = np.clip(np.rint(tau).astype(int), 0, rec.T - 1)
    arm = c["moved_arms"][0]
    p_syn = np.array([M[:3, 3] for M in r.tcp_traj(r.split(c["state"]), arm)]); p_src = np.array([M[:3, 3] for M in r.tcp_traj(r.split(rec.state), arm)])
    s_syn = np.linalg.norm(np.diff(p_syn, axis=0), axis=1) * fps
    s_src = np.linalg.norm(np.diff(p_src, axis=0), axis=1) * fps; s_src_at = s_src[np.clip(np.floor(tau[:-1]).astype(int), 0, len(s_src) - 1)]
    ik = 1000 * c["ik_err"][:, 0]; uv = urdf_vel(ctx.cfg["robot"]["urdf"])
    # render (same exposure-time sampling as sfagen render_stage; copied frames where the scene is the source's)
    R = Renderer(rec, "cuda:0", ctx.cfg.get("render", {})); fr = []
    for i, j, q, gg, objs in candidate_frames_tw(rec, c):
        img = R.render(j, q, gg, objs)[0]; src = np.ascontiguousarray(rec.F[si[min(i, len(si) - 1)]]).copy(); syn = np.ascontiguousarray(img).copy()
        k = min(i, len(vr) - 1); kk = min(i, len(ar) - 1); bad_v, bad_a = vr[k].max() > 1.25, ar[kk].max() > 1.5
        for im, txt in ((src, f"source demo {e}  frame {si[min(i, len(si) - 1)]}"), (syn, f"synthetic  frame {i}")):
            cv2.rectangle(im, (0, 0), (im.shape[1], 30), (0, 0, 0), -1); cv2.putText(im, txt, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        cv2.rectangle(syn, (0, syn.shape[0] - 50), (syn.shape[1], syn.shape[0]), (0, 0, 0), -1)
        cv2.putText(syn, f"joint speed {vr[k].max():.2f}x  accel {ar[kk].max():.2f}x", (6, syn.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (255, 80, 80) if (bad_v or bad_a) else (120, 255, 120), 1)
        cv2.putText(syn, f"IK err {ik[min(i, len(ik) - 1)]:.1f} mm   tool {100 * s_syn[k]:.0f} cm/s (src {100 * s_src_at[k]:.0f})", (6, syn.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        fr.append(np.concatenate([src, syn], 1))
    vid = OUT / "media" / f"{T}_{n}.mp4"; mp4(fr, fps, vid)
    fig, ax = plt.subplots(4, 1, figsize=(9, 8.5), sharex=True)
    ax[0].plot(vr.max(1), c="#dc2626", lw=1.2, label="worst joint"); ax[0].plot(vr[:, jv], c="#7c3aed", lw=.9, ls="--", label=names[jv])
    ax[0].axhline(1.25, c="k", lw=1, label="gate 1.25x"); ax[0].set_ylabel("joint speed /\nsource max")
    ax[1].plot(ar.max(1), c="#dc2626", lw=1.2, label="worst joint"); ax[1].plot(ar[:, ja], c="#7c3aed", lw=.9, ls="--", label=names[ja])
    ax[1].axhline(1.5, c="k", lw=1, label="gate 1.5x"); ax[1].set_ylabel("joint accel /\nsource max"); ax[1].set_yscale("log")
    ax[2].plot(ik, c="#0891b2", lw=1.2); ax[2].axhline(ck.cfg["ik_pos_mm"], c="k", lw=1, ls=":", label=f"hold gate {ck.cfg['ik_pos_mm']} mm")
    ax[2].axhline(ck.cfg["ik_blend_pos_mm"], c="k", lw=1, label=f"blend gate {ck.cfg['ik_blend_pos_mm']} mm"); ax[2].set_ylabel("IK error (mm)"); ax[2].set_yscale("symlog", linthresh=1)
    ax[3].plot(100 * s_syn, c="#dc2626", lw=1.2, label="synthetic"); ax[3].plot(100 * s_src_at, c="#2563eb", lw=1, ls="--", label="source, same moment")
    ax[3].set_ylabel(f"tool speed {arm}\n(cm/s)"); ax[3].set_xlabel("synthetic frame")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=7, loc="upper right")
    for a in ax[:3]:
        a.axvspan(*np.flatnonzero(c["edited"])[[0, -1]], color="#f59e0b", alpha=.08, lw=0)
    card = dict(label=label, group=g, source=e, key=key, target=[round(float(x), 3) for x in target], shift_cm=round(100 * float(np.linalg.norm(v["shift_m"][:2])), 1),
                reasons=v["fast_rejection_reasons"], vr=round(float(vr.max()), 2), ar=round(float(ar.max()), 2), joint_v=names[jv], joint_a=names[ja],
                src_max_v=round(float(env["speed"][jv]), 2), urdf_v=uv.get(names[jv]), peak_v=round(float(vs[:, jv].max()), 2),
                ik_max=round(float(ik.max()), 1), length=len(c["state"]), src_length=rec.T,
                tool_peak=round(100 * float(s_syn.max()), 1), tool_src_peak=round(100 * float(s_src.max()), 1), video=f"media/{vid.name}", plot=png(fig))
    del R, rec, ck; gc.collect(); shutil.rmtree(tmp)
    return card


res = {}
for T in TASKS:
    em = empty_cells(T); rows = rejected(T, em)
    res[T] = dict(empty=len(em), cells=len(A.arena_cells(T)), rejected=len(rows),
                  reasons=collections.Counter("+".join(r[3]["fast_rejection_reasons"]) for r in rows).most_common(),
                  examples=[run_example(T, *r[:3], r[3], r[4], lab, n) for n, (lab, r) in enumerate(pick(rows))])
    print(T, res[T]["empty"], res[T]["rejected"], [x["key"] for x in res[T]["examples"]], flush=True)
(OUT / "summary.json").write_text(json.dumps({t: {k: v for k, v in d.items() if k != "examples"} | {"examples": [{k: v for k, v in x.items() if k != "plot"} for x in d["examples"]]} for t, d in res.items()}, indent=1))

REASON = {"speed": "joint speed", "accel": "joint accel", "ik": "IK error while holding", "ik_blend": "IK error in blend"}
cards = []
for T, d in res.items():
    rs = "".join(f"<li>{n} × {html.escape(' + '.join(REASON.get(x, x) for x in k.split('+')))}</li>" for k, n in d["reasons"])
    ex = ""
    for i, x in enumerate(d["examples"]):
        tag = f"{T[:3].upper()}-{i + 1}"
        ex += f"""<article class=ex><h3><span class=tag>{tag}</span> {html.escape(x['label'])}</h3>
<video controls loop muted playsinline preload=metadata src="{x['video']}"></video>
<dl><dt>source demo / group</dt><dd>{x['source']} / {x['group']} · {x['key']} · target {x['target']} (moved {x['shift_cm']} cm)</dd>
<dt>rejected for</dt><dd>{html.escape(', '.join(REASON.get(r, r) for r in x['reasons']))}</dd>
<dt>worst joint speed</dt><dd><b>{x['vr']}×</b> source max ({x['joint_v']}: peak {x['peak_v']} rad/s vs source max {x['src_max_v']} rad/s; URDF velocity limit {x['urdf_v']} rad/s)</dd>
<dt>worst joint acceleration</dt><dd><b>{x['ar']}×</b> source max ({x['joint_a']})</dd>
<dt>IK error, max</dt><dd>{x['ik_max']} mm</dd>
<dt>tool speed peak</dt><dd>{x['tool_peak']} cm/s (source {x['tool_src_peak']} cm/s)</dd>
<dt>length</dt><dd>{x['length']} frames (source {x['src_length']})</dd></dl>
<img alt="per-frame joint speed, acceleration, IK error and tool speed" src="data:image/png;base64,{x['plot']}"></article>"""
    cards.append(f"""<section class=card><h2>{T}</h2><p class=mute>{d['empty']} of {d['cells']} spawn-area cells empty · {d['rejected']} candidates aimed at them were rejected by the speed/acceleration gate:</p><ul>{rs}</ul>{ex or '<p>No speed/acceleration rejection aimed at an empty cell.</p>'}</section>""")

page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>R12 Speed Rejections</title><style>
:root{{--bg:#f5f6f8;--fg:#1a2130;--mute:#5d6779;--card:#fff;--line:#d9dee7;--acc:#b91c1c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#12161d;--fg:#e4e8ef;--mute:#9ba5b6;--card:#1b212b;--line:#323b49;--acc:#f87171;color-scheme:dark}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif;margin:0;padding:24px max(16px,env(safe-area-inset-right)) 48px max(16px,env(safe-area-inset-left))}}
main{{max-width:1150px;margin:auto;display:grid;gap:20px}} .card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;min-width:0}}
h1{{margin:0;font-size:1.5rem}} h2{{margin:0 0 6px}} h3{{margin:14px 0 8px;font-size:1.02rem}} .mute{{color:var(--mute)}}
.tag{{background:var(--acc);color:#fff;border-radius:5px;padding:1px 7px;font-size:.85rem;margin-right:4px}}
video,img{{width:100%;max-width:100%;border-radius:6px;background:#000}} img{{background:#fff}} .ex{{border-top:1px solid var(--line);padding-top:6px}}
dl{{display:grid;grid-template-columns:max-content 1fr;gap:2px 14px;font-size:.92rem}} dt{{color:var(--mute)}} dd{{margin:0;min-width:0;overflow-wrap:anywhere}}
@media (max-width:600px){{dl{{grid-template-columns:1fr}}}}
</style></head><body><main><header><h1>R12: rejected for joint speed / acceleration</h1>
<p class=mute>Candidates aimed at spawn-area cells that stayed empty in R12 (Aloha, same speed, longer allowed, no move cap). Gate: every joint's speed ≤ 1.25× and acceleration ≤ 1.5× the largest value in this group's source demos.
Videos play at the dataset rate (real time): left the source demo at the same moment, right the synthetic candidate. Orange band in the plots: frames the pipeline edited. Tell me by tag (e.g. HAN-1) which motions you would accept.</p></header>
{''.join(cards)}</main></body></html>"""
(OUT / "index.html").write_text(page); print(OUT / "index.html")
