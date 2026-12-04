"""R12 failure viewer (read-only): what the R08 collision certificate measured when it rejected RoboTwin candidates in
r12_cert_check.py, compared with the same pairs in the real source demos.

Per task:
  * for every pair involving an object: closest approach in the 10 source demos (all frames, and outside the frames
    where the certificate excuses the holding hand), against the 20 mm margin;
  * the rejected synthetic candidates' reported clearance per failing pair;
  * up to 2 examples: source | synthetic video (closest points of the failing pair drawn in red when below the margin)
    and the pair's true per-frame distance in the synthetic episode and the source demo.
Same configs, policy and source-derived robot-pair margins as the certificate run.
Usage: r12_fail_viz.py RUN_DIR CERT_DIR OUT_DIR WORKERS TASK [TASK ...]   (CERT_DIR = .../source_margins)"""
import base64, collections, gc, html, io, json, pickle, shutil, subprocess, sys, tempfile
from multiprocessing import Pool
from pathlib import Path

import cv2, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent; SF = HERE.parents[1] / "sfagen"
sys.path.insert(0, str(SF)); sys.path.insert(0, str(HERE))
import r11_arena as A  # noqa: E402
RUN, CERT, OUT = (Path(a).resolve() for a in sys.argv[1:4])


def ctx_for(T, g, tmp):
    from sfagen.context import Context
    work = tmp / f"{T}_{g}"
    if not work.exists():
        work.mkdir(parents=True); shutil.copytree(RUN / T / g / "cache", work / "cache")
        for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
            shutil.copy2(RUN / T / g / f, work / f)
    return Context(str(CERT / "configs" / f"{T}_{g}.yaml"), str(work))


def gate(ctx, rec, T, g):
    """Same SweptClearance as the certificate run (source-derived robot-pair margins)."""
    from sfagen.swept import SweptClearance
    sw = SweptClearance(ctx.robot, ctx.cfg["checks"]["swept_clearance"], rec.objects)
    src_min = json.loads((CERT / "configs" / f"{T}_{g}_source_min.json").read_text())
    for k, (i, j) in enumerate(sw.geometry.pairs):
        key = f"{sw.names[i]} | {sw.names[j]}"
        if key in src_min:
            sw.margins[k] = max(min(sw.margins[k], src_min[key] - 0.001), 0.0)
    return sw


def allowed(sw, rec, tau):
    """Pairs the certificate excuses per frame (holding hand vs its object inside the grasp window), as in check()."""
    win = sw.contact_windows(rec) if sw.approach_window else {}; out = []
    n0 = sw.geometry.cm.ngeoms - len(sw.objects)
    for src in tau:
        a = set()
        for k, obj in enumerate(sw.objects):
            for h, (hand, lo, hi) in enumerate(obj["holder"]):
                lo, hi = win.get((k, h), (lo, hi))
                if hand in sw.finger and lo - 15 <= src <= hi + 15:
                    a.update((i, n0 + k) for i in sw.finger[hand])
        out.append(a)
    return out


def series(sw, Q, poses, idx):
    """True per-frame distance (m) of pairs idx and the closest points of each."""
    import pinocchio as pin
    g = sw.geometry; D = np.zeros((len(Q), len(idx))); W = np.zeros((len(Q), len(idx), 2, 3))
    for t in range(len(Q)):
        sw._pose_bounds(Q[t], poses(t))
        for c, k in enumerate(idx):
            r = pin.computeDistance(g.cm, g.cd, int(k)); D[t, c] = r.min_distance
            p1, p2 = (r.getNearestPoint1(), r.getNearestPoint2()) if hasattr(r, "getNearestPoint1") else r.nearest_points
            W[t, c] = [np.asarray(p1), np.asarray(p2)]
    return D, W


def mp4(frames, fps):
    h, w = frames[0].shape[:2]; f = Path(tempfile.mktemp(suffix=".mp4"))
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-movflags", "+faststart", str(f)], input=np.stack(frames).tobytes())
    p.check_returncode(); b = base64.b64encode(f.read_bytes()).decode(); f.unlink(); return b


def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=90, bbox_inches="tight"); plt.close(fig); return base64.b64encode(b.getvalue()).decode()


def task_job(T):
    done = OUT / "parts" / f"{T}.pkl"  # per-task result: a restart skips finished tasks
    if done.exists() and "--redo-examples" not in sys.argv:
        return pickle.loads(done.read_bytes())
    r = _task_job(T, pickle.loads(done.read_bytes())[1]["source_min"] if done.exists() else None); done.parent.mkdir(exist_ok=True); done.write_bytes(pickle.dumps(r)); return r


BOX_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def draw_boxes(im, cam, sw, poses, hot):
    """Outline every object's collision box exactly as the certificate places it (orange; the failing object thick)."""
    n0 = sw.geometry.cm.ngeoms - len(sw.objects)
    for k, p in enumerate(poses):
        ext = sw.geometry.halves[n0 + k]; R, c = p[:3, :3], p[:3, 3] + p[:3, :3] @ sw.payload_center[k]
        corners = np.array([c + R @ (ext * [(-1) ** (i & 1), (-1) ** (i >> 1 & 1), (-1) ** (i >> 2 & 1)]) for i in range(8)])
        uv, z = cam.project(corners)
        if (z <= 0).any():
            continue
        for a, b in BOX_EDGES:
            cv2.line(im, tuple(int(x) for x in uv[a]), tuple(int(x) for x in uv[b]), (255, 140, 0), 3 if k in hot else 1, cv2.LINE_AA)


def _task_job(T, smin=None):
    from sfagen.recon import Recon
    tmp = Path(tempfile.mkdtemp(prefix="r12viz_")); cands = [r for r in json.loads((CERT / "candidates.json").read_text()) if r["task"] == T]
    groups = sorted({r["group"] for r in cands if not r["group"].endswith("_fill")}) or sorted({r["group"] for r in cands})
    # 1) source demos: closest approach of every object pair (all frames / frames the certificate does not excuse)
    redo = smin is not None; smin = smin or {}
    for g in ([] if redo else groups):
        ctx = ctx_for(T, g, tmp)
        for e in ctx.episodes():
            rec = Recon(ctx, e, "cpu"); sw = gate(ctx, rec, T, g)
            idx = [int(k) for k in sw.object_pairs]; Q = sw._configurations(rec.state)
            D, _ = series(sw, Q, lambda t: [rec.obj_pose(x, t) for x in range(len(sw.objects))], idx)
            al = allowed(sw, rec, np.arange(len(Q)))
            for c, k in enumerate(idx):
                i, j = sw.geometry.pairs[k]; key = f"{sw.names[i]} | {sw.names[j]}"
                ok = np.array([(int(i), int(j)) not in a for a in al])
                s = smin.setdefault(key, dict(all_mm=np.inf, not_excused_mm=np.inf, episodes=0))
                s["all_mm"] = min(s["all_mm"], 1000 * D[:, c].min()); s["episodes"] += 1
                if ok.any():
                    s["not_excused_mm"] = min(s["not_excused_mm"], 1000 * D[ok, c].min())
            del rec, sw; gc.collect()  # sw caches rec (contact windows): free both before the next Recon
    # 2) examples: most common failing pair (median clearance) + the deepest failure
    fails = [r for r in cands if not r["certified"]]; ex = []
    if fails:
        top = collections.Counter(tuple(r["fail_pair"]) for r in fails).most_common(1)[0][0]
        f1 = sorted((r for r in fails if tuple(r["fail_pair"]) == top), key=lambda r: r["fail_clearance_mm"])
        ex = [f1[len(f1) // 2]]
        deep = min(fails, key=lambda r: r["fail_clearance_mm"])
        if deep is not ex[0] and deep["fail_clearance_mm"] < ex[0]["fail_clearance_mm"] - 3:
            ex.append(deep)
    cards = []
    for r in ex:
        g, e, key = r["group"], r["source"], r["key"]; ctx = ctx_for(T, g, tmp); rec = Recon(ctx, e, "cpu"); sw = gate(ctx, rec, T, g)
        z = np.load(RUN / T / g / "candidates" / f"ep{e}" / f"{key}.npz")
        c = dict(state=z["state"].astype(np.float64), action=z["action"].astype(np.float64),
                 objects=z["objects"] if z["objects"].size else np.zeros((0,)), tau=z["tau"] if "tau" in z.files else np.arange(len(z["state"])))
        v = sw.check(rec, c); f = v.get("failure") or {}
        names = f.get("pair", r["fail_pair"]); k = next(p for p, (i, j) in enumerate(sw.geometry.pairs) if [sw.names[i], sw.names[j]] == list(names))
        Qc = sw._configurations(c["state"]); P = np.asarray(c["objects"], float).reshape(len(sw.objects), len(Qc), 4, 4)
        Dc, Wc = series(sw, Qc, lambda t: list(P[:, t]), [k])
        Qs = sw._configurations(rec.state); Ds, Ws = series(sw, Qs, lambda t: [rec.obj_pose(x, t) for x in range(len(sw.objects))], [k])
        tau = np.asarray(c["tau"], float); si = np.clip(np.rint(tau).astype(int), 0, len(Qs) - 1); m = 1000 * sw.margins[k]
        exc_c = [tuple(sw.geometry.pairs[k]) in a for a in allowed(sw, rec, tau)]
        body = np.load(RUN / T / g / "body" / f"{e}_{key}.npy", mmap_mode="r"); cam = ctx.cam; fr = []
        hot = {sw.names.index(x) - (sw.geometry.cm.ngeoms - len(sw.objects)) for x in names if x.startswith("object:")}
        for t in range(min(len(body), len(Qc))):
            panels = []
            for img, D, W, lab in ((rec.F[si[t]], Ds[si[t], 0], Ws[si[t], 0], f"source demo {e}  frame {si[t]}"),
                                   (np.asarray(body[t]), Dc[t, 0], Wc[t, 0], f"synthetic  frame {t}")):
                im = np.ascontiguousarray(img).copy(); bad = 1000 * D < m
                draw_boxes(im, cam, sw, [rec.obj_pose(x, si[t]) for x in range(len(sw.objects))] if lab.startswith("source") else list(P[:, t]), hot)
                uv, zz = cam.project(W)
                if (zz > 0).all():
                    a, b = (tuple(int(x) for x in p) for p in uv)
                    cv2.line(im, a, b, (255, 0, 0) if bad else (0, 200, 0), 3); cv2.circle(im, a, 5, (255, 255, 0), -1); cv2.circle(im, b, 5, (255, 255, 0), -1)
                cv2.rectangle(im, (0, 0), (im.shape[1], 54), (0, 0, 0), -1)
                cv2.putText(im, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                cv2.putText(im, f"{1000 * D:5.1f} mm  (margin {m:.0f} mm)", (8, 46), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 80, 80) if bad else (120, 255, 120), 2)
                panels.append(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2)))
            fr.append(np.concatenate(panels, 1))
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(1000 * Dc[:, 0], c="#dc2626", lw=1.6, label="synthetic (true distance)")
        ax.plot(1000 * Ds[si, 0], c="#2563eb", lw=1.2, ls="--", label=f"source demo {e} (same moment)")
        ax.axhline(m, c="k", lw=1, label=f"margin {m:.0f} mm")
        for t, x in enumerate(exc_c):
            if x: ax.axvspan(t - .5, t + .5, color="#22c55e", alpha=.12, lw=0)
        if f.get("interval"): ax.axvspan(f["interval"][0] - .5, f["interval"][1] + .5, color="#f59e0b", alpha=.6, lw=0, label=f"rejected interval ({f.get('stream')} stream)")
        ax.set_ylim(min(-5, 1000 * Dc.min() - 5), max(80, m * 3)); ax.set_xlabel("synthetic frame"); ax.set_ylabel("mm"); ax.grid(alpha=.3)
        ax.legend(fontsize=7, loc="upper right"); ax.set_title(f"{names[0]}  vs  {names[1]}", fontsize=10)
        cards.append(dict(group=g, source=e, key=key, pair=names, stream=f.get("stream"), interval=f.get("interval"), margin_mm=m,
                          reported_mm=None if not f else 1000 * f.get("sample_clearance_m", np.nan), min_syn_mm=float(1000 * Dc.min()),
                          min_src_mm=float(1000 * Ds.min()), video=mp4(fr, ctx.src.fps), plot=png(fig), pos=r["pos"]))
        del rec, sw; gc.collect()
    shutil.rmtree(tmp)
    return T, dict(n=len(cands), certified=sum(r["certified"] for r in cands), fails=collections.Counter(" | ".join(r["fail_pair"]) for r in fails),
                   fail_mm={" | ".join(p): sorted(r["fail_clearance_mm"] for r in fails if tuple(r["fail_pair"]) == p) for p in {tuple(r["fail_pair"]) for r in fails}},
                   source_min=smin, examples=cards)


def page(res):
    S = []
    for T, d in res:
        rows = ""
        for key, s in sorted(d["source_min"].items(), key=lambda kv: kv[1]["not_excused_mm"]):
            nf = d["fails"].get(key, 0); mm = d["fail_mm"].get(key, [])
            if s["not_excused_mm"] > 60 and not nf:
                continue
            cls = "bad" if s["not_excused_mm"] < 20 else ""
            rows += (f"<tr><td>{html.escape(key)}</td><td class={cls}>{s['not_excused_mm']:.1f}</td><td>{s['all_mm']:.1f}</td><td>{nf}</td>"
                     f"<td>{'' if not mm else f'{mm[0]:.1f} / {np.median(mm):.1f} / {mm[-1]:.1f}'}</td></tr>")
        ex = ""
        for c in d["examples"]:
            ex += (f"<div class=ex><h3>source {c['source']}, {html.escape(c['key'])} (group {c['group']}), object at ({c['pos'][0]:.2f}, {c['pos'][1]:.2f}) m</h3>"
                   f"<p class=mute>Rejected: <b>{html.escape(c['pair'][0])}</b> vs <b>{html.escape(c['pair'][1])}</b>, {c['stream']} stream, frames {c['interval']}, "
                   f"certificate clearance {c['reported_mm']:.1f} mm &lt; margin {c['margin_mm']:.0f} mm. True closest distance over the episode: synthetic "
                   f"{c['min_syn_mm']:.1f} mm, source demo {c['min_src_mm']:.1f} mm.</p>"
                   f"<video controls loop muted playsinline src='data:video/mp4;base64,{c['video']}'></video>"
                   f"<img alt='distance over time' src='data:image/png;base64,{c['plot']}'></div>")
        S.append(f"<section class=card><h2>{T}</h2><p><b>{d['certified']} / {d['n']}</b> v04-passing episodes pass the certificate.</p>"
                 f"<div class=tw><table><tr><th>pair (involving an object)</th><th>real demos: closest, not excused (mm)</th><th>real demos: closest, all frames (mm)</th>"
                 f"<th>synthetic rejected on this pair</th><th>their clearance min / median / max (mm)</th></tr>{rows}</table></div>{ex}</section>")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>R12 Collision Failures</title><style>
:root{{--bg:#f6f7f9;--fg:#1b2230;--mute:#5c6678;--card:#fff;--line:#d8dde6;--bad:#b91c1c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#12161d;--fg:#e4e8ef;--mute:#9aa4b5;--card:#1b212b;--line:#323b49;--bad:#f87171;color-scheme:dark}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif;margin:0;padding:24px max(16px,env(safe-area-inset-right)) 48px max(16px,env(safe-area-inset-left))}}
main{{max-width:1150px;margin:auto;display:grid;gap:20px}} .card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;min-width:0}}
h1{{margin:0;font-size:1.5rem}} h2{{margin:0 0 6px}} h3{{font-size:1rem;margin:14px 0 4px}} .mute{{color:var(--mute)}} .bad{{color:var(--bad);font-weight:600}}
video,img{{max-width:100%;display:block;margin:8px 0;border-radius:6px;background:#fff}} .tw{{overflow-x:auto}} table{{border-collapse:collapse;font-size:.88rem}}
td,th{{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}} td:first-child,th:first-child{{text-align:left}}
</style></head><body><main><header><h1>Why the collision certificate rejects RoboTwin episodes</h1>
<p class=mute>The certificate (R08/v05, frozen) checks every pair of robot links and objects along the whole trajectory, including between frames.
A pair is rejected if it comes closer than its margin. Robot link pairs here use the source-derived margin (the closer of 20 mm and the
closest the real demos came, minus 1 mm). <b>Every pair involving an object still uses a fixed 20 mm</b>, except the holding hand and its own
object inside the grasp window (green in the plots), which is excused. Positions are not changed by this page; it only re-measures the rejected
episodes and the 10 real source demos of each task.</p>
<p class=mute>Videos: left = real source demo at the same moment, right = synthetic episode. <b>Orange boxes = the object collision boxes the
certificate uses</b> (thick = the object in the failing pair), placed exactly as in the check. The line joins the closest points of the failing pair:
red when below the margin. Plot: true per-frame distance of that pair (synthetic red, source dashed blue); orange = the interval the certificate
rejected (its bound also accounts for motion between frames, so it can reject slightly above the plotted distance).</p></header>
{(OUT / "findings.html").read_text() if (OUT / "findings.html").exists() else ""}
{''.join(S)}</main></body></html>"""


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(int(sys.argv[4]), maxtasksperchild=1) as pool:
        res = pool.map(task_job, [a for a in sys.argv[5:] if not a.startswith("--")], chunksize=1)
    (OUT / "index.html").write_text(page(res))
    (OUT / "summary.json").write_text(json.dumps([[T, {k: v for k, v in d.items() if k != "examples"} | {"examples": [{k: v for k, v in c.items() if k not in ("video", "plot")} for c in d["examples"]]}] for T, d in res], indent=1, default=float))
    print(OUT / "index.html")
