"""R08: compare OpenArm Pringles synthetic sets v03 (v03r2 loose, 138), v04 (R04 N=100) and v05 (R08 general clearance).

Applies the same frozen R08 certificate (configs/r08/general/openarm_pringles.yaml) to every version's selected candidate
arrays, measures the modeled body clearance, object-position spread, rear-left density and render distortion, and saves
side-by-side body-camera frames at each version's closest body approach near the rear-left eval starts.
Usage: r08_compare_versions.py OUT_DIR [WORKERS]   (read-only on the runs; Recon caches are copied to a temp dir)"""
import json, shutil, sys, tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

WT = Path(__file__).resolve().parents[4]; SB = WT / "research/sim_free_augmentation/simbench"; SF = SB.parent / "sfagen"
sys.path.insert(0, str(SF))
RUNS = WT / "artifacts/simbench_runs"; V3 = Path.home() / "Stanley_ws/lerobot_openarm/artifacts/sfagen_v03r2_run/loose_copied"
CFG = SB / "configs/r08/general/openarm_pringles.yaml"
VERSIONS = {"v03": (V3, None), "v04": (RUNS / "r04_openarm/all", RUNS / "r04_openarm/selection.json"),
            "v05": (RUNS / "r08_general_v05b/all", RUNS / "r08_general_v05b/selection.json")}
cfg = yaml.safe_load(CFG.read_text())
SRC = {int(k): np.array(v) for k, v in cfg["variations"]["object_targets"]["source_positions_xy_m"].items()}
EVAL = np.array(json.loads((SF / "results/v02/planned_targets.json").read_text())["eval_xy_m"])
REGIONS = [("front-right", 0, 4), ("rear-right", 4, 8), ("rear-left", 8, 11), ("front-left", 11, 16), ("middle", 16, 20)]
REAR_LEFT = np.array(json.loads((SB / "results/r08/stage1/stage1_metrics.json").read_text())["rear_left_starts_xy_m"])


def episodes(name):
    run, sel = VERSIONS[name]
    if sel is None:
        prov = json.loads((run / "dataset/meta/sfa_provenance.json").read_text())["episodes"]
        rows = [dict(source=p["source_real_episode"], key=p["variation"], family=p["family"], shift=p["shift_m"][:2]) for p in prov]
    else:
        if not sel.exists():
            return []
        rows = [dict(source=r["source"], key=r["key"], family=r["family"], pos=r.get("pos"), dir=str(sel.parent / r.get("group", "all")))
                for r in json.loads(sel.read_text())["selection"]]
    for r in rows:
        if r.get("pos") is None:
            r["pos"] = (SRC[r["source"]] + (np.array(r["shift"]) if r["family"] == "object_workspace" else 0)).tolist()
        d = Path(r.pop("dir", run))  # multi-group runs (v05: all + extra) keep candidates per group
        r["version"], r["npz"], r["body"] = name, str(d / f"candidates/ep{r['source']}/{r['key']}.npz"), str(d / f"body/{r['source']}_{r['key']}")
    return rows


def check_source(job):
    e, rows, cache = job
    from sfagen.context import Context
    from sfagen.recon import Recon
    from sfagen.swept import SweptClearance, pair_margins
    from sfagen.clearance import Clearance
    from sfagen.distortion import score_file
    ctx = Context(CFG, cache)
    rec = Recon(ctx, e, "cpu")
    policy = ctx.cfg["checks"]["swept_clearance"]
    sw = SweptClearance(ctx.robot, policy, rec.objects)
    body = Clearance(ctx.robot)
    m = pair_margins(body, policy)
    body.groups["body"] = np.array([k for k in body.groups["body"] if m[k] >= policy["free_m"]], int)
    out = []
    for r in rows:
        z = np.load(r["npz"])
        c = dict(state=z["state"].astype(np.float64), action=z["action"].astype(np.float64),
                 objects=z["objects"] if z["objects"].size else np.zeros((0,)), tau=z["tau"] if "tau" in z.files else np.arange(len(z["state"])))
        v = sw.check(rec, c)
        f = v.get("failure") or {}
        d = np.minimum(body.series(z["state"].astype(np.float32))[0][:, 0], body.series(z["action"].astype(np.float32))[0][:, 0])
        edited = np.asarray(z["edited"], bool) if "edited" in z.files else np.ones(len(d), bool)
        js = Path(r["body"] + ".json")
        out.append({**{k: r[k] for k in ("version", "source", "key", "family", "pos", "body")}, "certified": bool(v.get("pass_")),
                    "fail_pair": f.get("pair"), "fail_stream": f.get("stream"), "fail_interval": f.get("interval"),
                    "fail_clearance_mm": None if not f else 1000 * f.get("sample_clearance_m", float("nan")),
                    "body_min_mm": float(1000 * d.min()), "body_min_edited_mm": float(1000 * d[edited].min()) if edited.any() else None,
                    "body_min_frame": int(d.argmin()),
                    "body_min_edited_frame": int(np.flatnonzero(edited)[d[edited].argmin()]) if edited.any() else None, "distortion": score_file(js) if js.exists() else None})
    return out


def density(points, at):
    return np.array([(np.linalg.norm(points - p, axis=1) < .04).sum() for p in at])


def main():
    out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    rows = [r for v in VERSIONS for r in episodes(v)]
    tmp = Path(tempfile.mkdtemp(prefix="r08cmp_"))
    shutil.copytree(VERSIONS["v04"][0] / "cache", tmp / "cache")
    for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
        shutil.copy(VERSIONS["v04"][0] / f, tmp / f)
    jobs = [(e, [r for r in rows if r["source"] == e], str(tmp)) for e in sorted(SRC)]
    with Pool(workers) as pool:
        res = [r for part in pool.map(check_source, jobs) for r in part]
    shutil.rmtree(tmp)
    (out / "episodes.json").write_text(json.dumps(res, indent=1))
    src = np.array([SRC[e] for e in sorted(SRC)])
    summary, versions = {}, [v for v in VERSIONS if any(r["version"] == v for r in res)]
    for v in versions:
        R = [r for r in res if r["version"] == v]
        P = np.array([r["pos"] for r in R]); T = np.vstack([src, P])
        near = [r for r in R if np.min(np.linalg.norm(REAR_LEFT - r["pos"], axis=1)) <= .04]
        dist = [r["distortion"] for r in R if r["distortion"] is not None]
        cats = {}
        for r in R:
            if not r["certified"]:
                p = r["fail_pair"] or ["?"]
                k = "object" if any("object:" in x for x in p) else "body" if any("body_link0" in x for x in p) else \
                    "inter-arm" if len({("left" in x) for x in p}) == 2 else "self"
                cats[k] = cats.get(k, 0) + 1
        summary[v] = dict(synthetic=len(R), certified=sum(r["certified"] for r in R), uncertified_by_pair=cats,
                          body_contact_0mm=sum(r["body_min_mm"] <= 0 for r in R), body_below_20mm=sum(r["body_min_mm"] < 20 for r in R),
                          body_contact_0mm_edited_rows=sum(r["body_min_edited_mm"] is not None and r["body_min_edited_mm"] <= 0 for r in R),
                          rear_left_counts=[int(x) for x in density(T, REAR_LEFT)],
                          rear_left_synthetic=len(near), rear_left_synthetic_certified=sum(r["certified"] for r in near),
                          regions={n: float(np.mean(density(T, EVAL[a:b]))) for n, a, b in REGIONS},
                          cells_3cm=len({tuple(np.round(np.array(p) / .03).astype(int)) for p in P}),
                          sources_used=len({r["source"] for r in R}), distortion_p95=float(np.percentile(dist, 95)) if dist else None)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lat = np.array(cfg["variations"]["object_targets"]["positions_xy_m"])
    fig, ax = plt.subplots(2, len(versions), figsize=(5.6 * len(versions), 12.5), squeeze=False)
    vmax = max(density(np.vstack([src, [r["pos"] for r in res if r["version"] == v]]), lat).max() for v in versions)
    for j, v in enumerate(versions):
        R = [r for r in res if r["version"] == v]; P = np.array([r["pos"] for r in R]); ok = np.array([r["certified"] for r in R])
        a = ax[0, j]
        a.scatter(lat[:, 1], lat[:, 0], s=6, c="#ddd", label="target grid")
        jit = np.random.default_rng(0).normal(0, .004, P.shape)
        a.scatter(P[ok, 1] + jit[ok, 1], P[ok, 0] + jit[ok, 0], s=22, c="#2a9d8f", label=f"synthetic, R08-certified ({ok.sum()})")
        a.scatter(P[~ok, 1] + jit[~ok, 1], P[~ok, 0] + jit[~ok, 0], s=22, c="#e63946", marker="x", label=f"synthetic, fails R08 ({(~ok).sum()})")
        a.scatter(src[:, 1], src[:, 0], s=170, marker="*", c="gold", edgecolors="k", label="10 real source demos", zorder=5)
        a.scatter(EVAL[:20, 1], EVAL[:20, 0], s=40, facecolors="none", edgecolors="#555", label="eval starts")
        for i, (px, py) in enumerate(REAR_LEFT):
            a.add_patch(plt.Circle((py, px), .04, fill=False, ec="#7b2cbf", lw=2, label="rear-left eval starts, 4 cm" if i == 0 else None))
        a.set_aspect("equal")
        a.set_title(f"{v}: {len(R)} synthetic + 10 real"); a.invert_xaxis(); a.set_xlabel("robot y (m)  (left ->)"); a.set_ylabel("robot x (m)  (rear = small x)")
        a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
        b = ax[1, j]
        dd = density(np.vstack([src, P]), lat)
        sc = b.scatter(lat[:, 1], lat[:, 0], c=dd, s=150, marker="s", cmap="viridis", vmin=0, vmax=vmax)
        b.scatter(src[:, 1], src[:, 0], s=120, marker="*", c="gold", edgecolors="k")
        b.set_title(f"{v}: training episodes within 4 cm"); b.invert_xaxis(); b.set_aspect("equal"); b.set_xlabel("robot y (m)"); b.set_ylabel("robot x (m)")
        fig.colorbar(sc, ax=b)
    fig.tight_layout(); fig.savefig(out / "distribution.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(1, len(versions), figsize=(6.4 * len(versions), 5.6), squeeze=False)
    for j, v in enumerate(versions):
        R = [r for r in res if r["version"] == v]
        R = [r for r in R if r["body_min_edited_frame"] is not None]
        r = min(R, key=lambda r: (round(float(np.min(np.linalg.norm(REAR_LEFT - r["pos"], axis=1))), 2), r["body_min_edited_mm"]))
        frames = np.load(r["body"] + ".npy", mmap_mode="r")
        ax[0, j].imshow(frames[min(r["body_min_edited_frame"], len(frames) - 1)]); ax[0, j].axis("off")
        ax[0, j].set_title(f"{v}: synthetic target nearest rear-left {np.round(r['pos'], 3).tolist()} (src {r['source']})\n"
                           f"closest generated frame {r['body_min_edited_frame']}: modeled arm-to-body {r['body_min_edited_mm']:.1f} mm; "
                           f"R08 {'certified' if r['certified'] else 'FAILS'}", fontsize=9,
                           color="#2a9d8f" if r["certified"] else "#e63946")
    fig.tight_layout(); fig.savefig(out / "rear_left_side_by_side.png", dpi=100); plt.close(fig)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
