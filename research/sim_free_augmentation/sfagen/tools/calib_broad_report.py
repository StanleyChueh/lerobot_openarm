"""Figures, overlays, videos and failure diagnostics for the 50-task RoboTwin camera-calibration test (calibgen_all50).
Reads only finished outputs (results.json from calibgen_all50/summarize.py, each task's rig_calib.json / calibration.json,
its setup config and source demos); never changes a calibration. The truth camera is used only for drawing/diagnosis.
  diag   (GPU) per task: error split (rotation deg / depth along the view axis mm / sideways mm), robot visibility at the
         truth camera, overlay frame (truth blue, fitted orange, guess grey dashed), video for chosen tasks -> diag.json
  figs   (CPU) paper figures (PDF + PNG) + report.html from results.json + diag.json
When B/latest.json exists (tools/calib_latest.py: newest result per task over the reruns), diag and figs use it, and report.html
shows only that latest state; the broad test and fix history go to report/history.html.
Usage: python tools/calib_broad_report.py BROAD_DIR {diag|figs} [--videos task,task] [--device cuda:0]"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
TRUTH = HERE.parent / "simbench/results/r13/aloha_camera_truth.json"
REUSED = {"handover_block", "move_can_pot", "place_empty_cup"}            # v8 runs with identical code (PROTOCOL.md)
BLUE, ORANGE, GREY = (224, 125, 37), (48, 114, 244), (150, 150, 150)      # BGR: truth, fitted, guess
STATUS = {"PASS": ("#0aac23", "o", "pass"), "SLOW": ("#fbb315", "s", "slow (>600 s)"), "FLAGGED": ("#f18a59", "^", "flagged failure"),
          "SILENT": ("#dc3c3d", "X", "silent failure (>3 mm, no flag)"), "CRASH": ("#8a8a8a", "D", "crash")}


def results(B):
    f = B / "latest.json"; return json.loads((f if f.exists() else B / "results.json").read_text())


def task_paths(B, t, latest=None):
    if latest and latest.get("dir"):
        return Path(latest["dir"]), task_paths(B, t)[1]   # the task's own setup config; out dir of the newest result
    if t in REUSED:
        G = B.parent / "calibgen"; o = G / f"o8_aloha_{t}"; return o, sorted(glob.glob(str(G / f"aloha_{t}/cfg_*.yaml")))
    return B / f"out_{t}", sorted(glob.glob(str(B / f"setup_{t}/cfg_*.yaml")))


def err_split(cam, T):
    """fitted vs truth camera: rotation angle (deg), centre offset along the truth view axis and sideways (mm)."""
    ang = np.degrees(np.arccos(np.clip((np.trace(T.R.T @ cam.R) - 1) / 2, -1, 1)))
    d = cam.t - T.t; ax = T.R[:, 2]; along = float(d @ ax)
    return {"rot_deg": float(ang), "depth_mm": 1000 * along, "side_mm": 1000 * float(np.linalg.norm(d - along * ax))}


def diag(B, videos, dev):
    import cv2, torch
    from sfagen.camera import Camera
    from sfagen.context import Context
    from sfagen import mesh
    from sfagen.recon import interp_rows
    res = results(B); T = Camera({"intrinsics": json.loads(TRUTH.read_text())["intrinsics"], "extrinsics": json.loads(TRUTH.read_text())})
    out = B / "report"; (out / "overlays").mkdir(parents=True, exist_ok=True); (out / "videos").mkdir(exist_ok=True)
    G = robot = None; D = {}
    for r in res["tasks"]:
        t = r["task"]; o, cfgs = task_paths(B, t, r)
        if "final_mm" not in r or not cfgs:
            continue
        x = Context(cfgs[0], str(o / "diag_tmp"), robot=robot); robot = robot or x.robot
        if G is None:
            G = mesh.Geometry(robot, device=dev, spacing=0.003); arm = torch.tensor([s != "B" for s in G.side] + [False], device=dev)
        cal = json.loads((o / "calibration.json").read_text()); rc = json.loads((o / "rig_calib.json").read_text())
        cams = {"truth": T, "fitted": x.cam0.perturbed(cal["params7"]), "guess": x.cam0, "coarse": x.cam0.perturbed(rc["coarse"]["params7"]) if "params7" in rc.get("coarse", {}) else None}
        e = x.src.episode_ids[0]; ep = x.src.load(e, cams=[x.src.body]); F = ep.frames[x.src.body]; sp = robot.split(ep.state); n = len(F)
        assert F.shape[1:3] == (T.H, T.W), f"{t}: frames {F.shape} vs camera {T.W}x{T.H}"
        lag = x.cfg.get("reconstruction", {}).get("lag_default", 0.0)
        W_of = lambda j: G.world(G.placements({s: interp_rows(sp[s], np.array([j + lag]))[0] for s in robot.arms},   # noqa: E731
                                              {s: float(interp_rows(sp["g" + s][:, None], np.array([j + lag]))[0, 0]) for s in robot.arms if "g" + s in sp}))
        mask = lambda W, c: (arm[(lab := mesh.splat(W, G.gid, c, foot=1, dev=dev)[1]).clamp(min=0)] & (lab >= 0)).cpu().numpy().astype(np.uint8)   # noqa: E731
        # visibility at the truth camera, 8 frames: share of arm points inside the image, arm area share of the image
        vis_in, area, uni = [], [], np.zeros((T.H, T.W), bool)
        for j in np.linspace(5, n - 6, 8).astype(int):
            Wj = W_of(j); P = Wj[torch.tensor([s != "B" for s in G.side], device=dev)[G.gid]].cpu().numpy()[::20]
            u, z = T.project(P); ok = (z > 0) & (u[:, 0] >= 0) & (u[:, 0] < T.W) & (u[:, 1] >= 0) & (u[:, 1] < T.H); vis_in.append(ok.mean()); mj = mask(Wj, T); area.append(mj.mean()); uni |= mj > 0
        # overlay on the calmest mid-demo frame (least joint motion), so the lag choice barely matters
        v = np.r_[0, np.linalg.norm(np.diff(ep.state, axis=0), axis=1)]; lo, hi = int(0.2 * n), int(0.8 * n); j = lo + int(np.argmin(v[lo:hi]))
        Wj = W_of(j); img = cv2.cvtColor(F[j], cv2.COLOR_RGB2BGR).copy()
        for name, col, dash in (("guess", GREY, True), ("truth", BLUE, False), ("fitted", ORANGE, False)):
            cs, _ = cv2.findContours(mask(Wj, cams[name]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cs:
                pts = c[:, 0]
                for k in range(0, len(pts), 8 if dash else 1):
                    seg = pts[k:k + (4 if dash else 2)]
                    if len(seg) > 1: cv2.polylines(img, [seg], False, col, 1 if dash else 2, cv2.LINE_AA)
        # table-plane error made visible: grid points as the true camera sees them -> where the calibrated camera puts them (x10)
        g = np.stack(np.meshgrid(np.linspace(.45, .95, 11), np.linspace(-.35, .35, 15), [0.74]), -1).reshape(-1, 3)
        ut, zt = T.project(g); keep = (zt > 0) & (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H)
        for i in np.flatnonzero(keep):
            P = cams["fitted"].backproject_plane(ut[i:i + 1], g[i, 2])[0]; ue, _ = T.project(P[None]); d = ue[0] - ut[i]
            a0 = tuple(np.round(ut[i]).astype(int)); a1 = tuple(np.round(ut[i] + 10 * d).astype(int))
            cv2.circle(img, a0, 2, (25, 25, 25), -1, cv2.LINE_AA); cv2.arrowedLine(img, a0, a1, (61, 60, 220), 1, cv2.LINE_AA, tipLength=0.3)
        cv2.imwrite(str(out / "overlays" / f"{t}.png"), img)
        D[t] = {**err_split(cams["fitted"], T), "coarse_px": rc.get("coarse", {}).get("px"), "coarse_err": err_split(cams["coarse"], T) if cams["coarse"] else None,
                "arm_in_image": float(np.mean(vis_in)), "arm_area": float(np.mean(area)), "arm_union": float(uni.mean()),
                "arm_bbox": float(((np.ptp(np.flatnonzero(uni.any(0))) + 1) * (np.ptp(np.flatnonzero(uni.any(1))) + 1)) / (T.W * T.H)) if uni.any() else 0.0, "overlay_frame": int(j), "episode": int(e), "lag_frames": lag,
                "seconds": rc["seconds"], "rounds": [{k: rr.get(k) for k in ("round", "px_before", "px", "agreement", "heldout_own_px")} for rr in rc.get("rounds", [])]}
        if t in videos:
            import av
            fn = out / "videos" / f"{t}.mp4"; ct = av.open(str(fn), "w"); s = ct.add_stream("libx264", rate=25); s.width, s.height, s.pix_fmt = T.W, T.H, "yuv420p"
            for jj in range(n):
                Wv = W_of(jj); im = cv2.cvtColor(F[jj], cv2.COLOR_RGB2BGR).copy()
                for name, col in (("truth", BLUE), ("fitted", ORANGE)):
                    cs, _ = cv2.findContours(mask(Wv, cams[name]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, col, 2, cv2.LINE_AA)
                cv2.putText(im, f"{t}  blue: true camera  orange: calibrated ({r['final_mm']} mm)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                for p in s.encode(av.VideoFrame.from_ndarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), format="rgb24")): ct.mux(p)
            for p in s.encode(): ct.mux(p)
            ct.close()
        print(t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in D[t].items() if k in ("rot_deg", "depth_mm", "side_mm", "arm_in_image", "arm_area", "coarse_px")}, flush=True)
    (out / "diag.json").write_text(json.dumps(D, indent=1))


def figs(B):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "grid.color": "#e7e7e7", "pdf.fonttype": 42})
    out = B / "report"; out.mkdir(exist_ok=True); R = results(B); D = json.loads((out / "diag.json").read_text()) if (out / "diag.json").exists() else {}
    rows = [r for r in R["tasks"] if "final_mm" in r]; rows.sort(key=lambda r: r["final_mm"]); save = lambda f, n: [f.savefig(out / f"{n}.{x}", dpi=200, bbox_inches="tight") for x in ("pdf", "png")]   # noqa: E731
    leg = lambda ax, keys: ax.legend(handles=[plt.Line2D([], [], ls="", marker=STATUS[k][1], color=STATUS[k][0], ms=6, label=STATUS[k][2]) for k in keys], frameon=False, loc="upper left")   # noqa: E731
    keys = [k for k in STATUS if any(r["outcome"] == k for r in rows)]
    # 1. error per task (sorted, log) + ECDF
    f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [2.2, 1]})
    for i, r in enumerate(rows):
        a.plot(i, r["final_mm"], STATUS[r["outcome"]][1], color=STATUS[r["outcome"]][0], ms=6, mec="white", mew=0.6)
    a.axhline(3, color="#191919", lw=0.8, ls="--"); a.text(0, 3.3, "3 mm standard", fontsize=7, color="#666666")
    a.set_yscale("log"); a.set_xticks(range(len(rows))); a.set_xticklabels([r["task"] for r in rows], rotation=90, fontsize=5.5); a.set_ylabel("table-plane error (mm)"); a.grid(axis="y", lw=0.5); leg(a, keys)
    v = np.sort([r["final_mm"] for r in rows]); b.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color="#257de0", lw=2); b.axvline(3, color="#191919", lw=0.8, ls="--")
    b.set_xscale("log"); b.set_xlabel("table-plane error (mm)"); b.set_ylabel("share of tasks ≤ error"); b.grid(lw=0.5)
    save(f, "fig_error_distribution"); plt.close(f)
    # 2. wall time per task by stage
    f, a = plt.subplots(figsize=(7.2, 2.4)); rt = sorted(rows, key=lambda r: r["seconds"])
    for i, r in enumerate(rt):
        s = D.get(r["task"], {}).get("seconds") or {}; c, tot = s.get("coarse", 0), r["seconds"]
        a.bar(i, c, color="#257de0", width=0.7); a.bar(i, tot - c, bottom=c, color="#f47230", width=0.7)
    a.axhline(600, color="#191919", lw=0.8, ls="--"); a.text(0, 610, "10 min standard", fontsize=7, color="#666666")
    a.set_xticks(range(len(rt))); a.set_xticklabels([r["task"] for r in rt], rotation=90, fontsize=5.5); a.set_ylabel("calibration wall time (s)")
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#257de0", label="coarse search"), plt.Rectangle((0, 0), 1, 1, color="#f47230", label="screen + refine rounds")], frameon=False, loc="upper left")
    save(f, "fig_time"); plt.close(f)
    # 3. failure-flag signals vs true error
    f, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, k, thr, lab in ((axs[0], "held_out_px", 2.0, "held-out contour error (px)"), (axs[1], "agreement", 0.25, "final mask agreement rate")):
        for r in rows:
            ax.plot(r[k], r["final_mm"], STATUS[r["outcome"]][1], color=STATUS[r["outcome"]][0], ms=6, mec="white", mew=0.6)
        ax.axvline(thr, color="#191919", lw=0.8, ls=":"); ax.axhline(3, color="#191919", lw=0.8, ls="--"); ax.set_yscale("log"); ax.set_xlabel(lab); ax.set_ylabel("table-plane error (mm)"); ax.grid(lw=0.5)
    leg(axs[0], keys); save(f, "fig_flag_signals"); plt.close(f)
    # 4. what the error is made of + visibility (needs diag)
    if D:
        from scipy.stats import spearmanr
        f, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True); rr = [r for r in rows if r["task"] in D and r["outcome"] != "FLAGGED"]
        for ax, k, lab in ((axs[0], "rot_deg", "rotation error (deg)"), (axs[1], "side_mm", "camera offset sideways (mm)"), (axs[2], "depth_mm", "offset along view axis (mm)"), (axs[3], "arm_bbox", "image share spanned by arm")):
            x = [abs(D[r["task"]].get(k, np.nan)) for r in rr]
            for xi, r in zip(x, rr):
                ax.plot(xi, r["final_mm"], STATUS[r["outcome"]][1], color=STATUS[r["outcome"]][0], ms=5, mec="white", mew=0.6)
            ax.axhline(3, color="#191919", lw=0.8, ls="--"); ax.set_xlabel(lab, fontsize=7); ax.grid(lw=0.5)
            ax.set_title(f"Spearman ρ = {spearmanr(x, [r['final_mm'] for r in rr], nan_policy='omit')[0]:+.2f}", fontsize=7)
        axs[0].set_ylabel("table-plane error (mm)")
        f.text(0.5, -0.16, "flagged tasks omitted from these axes", ha="center", fontsize=6.5, color="#666666")
        save(f, "fig_error_sources"); plt.close(f)
    # 5. overlay montage: 3 best passes + every non-pass
    import cv2
    pick = [r for r in rows if r["outcome"] == "PASS"][:3] + [r for r in rows if r["outcome"] != "PASS"]
    ims = [(r, cv2.imread(str(out / "overlays" / f"{r['task']}.png"))) for r in pick if (out / "overlays" / f"{r['task']}.png").exists()]
    if ims:
        nc = 4; nr = -(-len(ims) // nc); f, axs = plt.subplots(nr, nc, figsize=(7.2, 1.62 * nr + 0.3)); f.subplots_adjust(wspace=0.04, hspace=0.32)
        for ax in np.atleast_1d(axs).ravel(): ax.axis("off")
        for ax, (r, im) in zip(np.atleast_1d(axs).ravel(), ims):
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(f"{r['task']}\n{r['final_mm']} mm · {STATUS[r['outcome']][2].split(' (')[0]}", fontsize=6, pad=2)
        f.text(0.5, -0.01, "blue: true camera · orange: calibrated camera · grey dashed: starting guess (8°, 8 cm off) · red arrows: table-plane error ×10", ha="center", fontsize=7, color="#666666")
        save(f, "fig_overlays"); plt.close(f)
    # 6. HTML report (local file, relative links): latest state only; history in history.html
    s = R["summary"]; latest = (B / "latest.json").exists()
    cell = lambda r, k: r.get(k, "")   # noqa: E731
    dg = lambda t, k, nd: round(D[t][k], nd) if t in D and k in D[t] else ""   # noqa: E731
    tr = "".join(f"<tr><td>{r['task']}</td><td><span class='dot' style='color:{STATUS[r['outcome']][0]}'>●</span> {r['outcome']}</td><td>{r.get('final_mm', r.get('stage', ''))}</td><td>{cell(r, 'seconds')}</td>"
                 f"<td>{cell(r, 'held_out_px')}</td><td>{cell(r, 'agreement')}</td><td>{dg(r['task'], 'rot_deg', 2)}</td><td>{dg(r['task'], 'depth_mm', 1)}</td>"
                 f"<td>{dg(r['task'], 'side_mm', 1)}</td><td>{dg(r['task'], 'arm_in_image', 2)}</td><td>{cell(r, 'run')}</td><td>{cell(r, 'date')}</td></tr>"
                 for r in sorted(R["tasks"], key=lambda r: (list(STATUS).index(r["outcome"]) * -1, r["task"])))
    vids = "".join(f"<figure><video src='videos/{p.name}' controls loop muted width='480'></video><figcaption>{p.stem}</figcaption></figure>" for p in sorted((out / "videos").glob("*.mp4")))
    css = "body{font:14px/1.5 system-ui,sans-serif;max-width:1000px;margin:auto;padding:16px;color:#191919;background:#fff}img{max-width:100%}table{border-collapse:collapse;font-size:12px}td,th{border-bottom:1px solid #e7e7e7;padding:3px 8px;text-align:left}figure{display:inline-block;margin:6px}h2{margin-top:28px}.dot{font-size:14px}"
    runs = {}
    for r in R["tasks"]: runs[r.get("run", "broad test (v8)")] = runs.get(r.get("run", "broad test (v8)"), 0) + 1
    current = (out / "current_notes.html").read_text() if (out / "current_notes.html").exists() else ""
    rig = "".join((out / f).read_text() for f in ("rig_unseen.html", "rig.html") if (out / f).exists())
    if rig: rig += "<p>The per-task results below are the ablation: one camera per task from that task's own demos.</p>"   # tools/calib_rig_summary.py (the method since 2026-12-04)
    counts = "".join(f"<tr><td><span class='dot' style='color:{STATUS[k][0]}'>●</span> {k}</td><td>{v} / {s['n']}</td><td>{round(100 * v / s['n'])} % ({round(100 * s['wilson95'][k][0])}–{round(100 * s['wilson95'][k][1])} %)</td></tr>" for k, v in s['counts'].items())
    (out / "report.html").write_text(f"""<!doctype html><meta charset=utf-8><title>RoboTwin calibration: 50 tasks</title><style>{css}</style>
<h1>Camera self-calibration on all 50 RoboTwin tasks (Aloha)</h1>
<p><b>Updated {s.get('updated', '')}.</b> Each task shows its newest result only.
Standard: table-plane error ≤ 3 mm and ≤ 600 s per task, from a guess 8° / 8 cm off; failures must be flagged (held-out contour &gt; 2 px,
agreement &lt; 0.25 or not converged). Rules fixed before results: <code>PROTOCOL.md</code>.</p>
{rig}{"<h2>Per-task calibration (ablation)</h2>" if rig else "<h2>Status</h2>"}<table><tr><th>outcome</th><th>tasks</th><th>share (Wilson 95 %)</th></tr>{counts}</table>
<p>Error: median {s['median_mm']} mm, p90 {s['p90_mm']} mm · time: median {s['median_s']} s, p90 {s['p90_s']} s · false alarms: {s['false_alarms']}.<br>
Where the results come from: {", ".join(f"{k}: {v} tasks" for k, v in runs.items())}. The broad-test tasks have not been rerun on the newest code yet;
the full 50-task rerun on the final code and unseen episodes (10–19) come after all tasks pass. These are development tasks (seen while fixing).</p>
{current}
<h2>All tasks</h2><div style='overflow-x:auto'><table><tr><th>task</th><th>outcome</th><th>mm</th><th>s</th><th>held-out px</th><th>agreement</th><th>rot °</th><th>depth mm</th><th>side mm</th><th>arm in image</th><th>result from</th><th>finished</th></tr>{tr}</table></div>
<h2>Error per task</h2><img src="fig_error_distribution.png"><h2>Time per task</h2><img src="fig_time.png">
<h2>Can the pipeline tell it failed?</h2><img src="fig_flag_signals.png"><h2>What the error is made of</h2><img src="fig_error_sources.png">
<h2>Overlays</h2><img src="fig_overlays.png"><h2>Videos</h2>{vids}
{"<p>Earlier versions, the broad-test failure analysis and every fix attempt (including the ones that did not work): <a href='history.html'>history.html</a>.</p>" if latest else ""}""")
    if latest:   # history: the broad test as run, the fix log, the broad-test analysis (text only; figures above are the latest)
        R0 = json.loads((B / "results.json").read_text()); s0 = R0["summary"]
        c0 = "".join(f"<tr><td>{k}</td><td>{v} / {s0['n']}</td></tr>" for k, v in s0['counts'].items())
        t0 = "".join(f"<tr><td>{r['task']}</td><td>{r['outcome']}</td><td>{r.get('final_mm', r.get('stage', ''))}</td><td>{r.get('seconds', '')}</td><td>{r.get('held_out_px', '')}</td><td>{r.get('agreement', '')}</td></tr>" for r in sorted(R0["tasks"], key=lambda r: r["task"]))
        prog = (out / "progress.html").read_text() if (out / "progress.html").exists() else ""
        reasons = (out / "reasons.html").read_text() if (out / "reasons.html").exists() else ""
        (out / "history.html").write_text(f"""<!doctype html><meta charset=utf-8><title>RoboTwin calibration: history</title><style>{css}</style>
<h1>Calibration test: history</h1><p><a href='report.html'>← latest status</a></p>
<h2>Broad test (v8 code, run 2026-12-04 morning)</h2><table>{c0}</table><p>median {s0['median_mm']} mm, p90 {s0['p90_mm']} mm · median {s0['median_s']} s</p>
{prog}<h2>Broad-test failure analysis (written 2026-12-04 midday, before any fix)</h2>{reasons}
<h2>Broad test, all tasks</h2><table><tr><th>task</th><th>outcome</th><th>mm</th><th>s</th><th>held-out px</th><th>agreement</th></tr>{t0}</table>""")
    print(out / "report.html")


if __name__ == "__main__":
    B = Path(sys.argv[1]).resolve(); a = sys.argv[2:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d   # noqa: E731
    if "diag" in a: diag(B, set(filter(None, opt("--videos", "").split(","))), opt("--device", "cuda:0"))
    if "figs" in a: figs(B)
