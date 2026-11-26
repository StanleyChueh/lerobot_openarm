"""Can start positions of the v00 / v04 training sets and of their real-robot evaluations, as dots on the body camera.

Every episode is measured the same way: the yellow lid detector of sfagen/tools/rollout_report.py on body-camera frame 0,
back-projected to the lid plane with the calibrated Pringles body camera. Background = median of the 10 real demos'
first frames (removes the can). Also writes OUT.json: per-episode positions and each eval start's nearest training
position (real only, real + synthetic).
Columns: real-only model (10 source demos), v00 model (10 real + 65 synthetic), v04 model (10 real + 100 synthetic).
Usage: r09_eval_distribution.py OUT_PREFIX TRAIN_V00 EVAL_REAL EVAL_V00 TRAIN_V04 EVAL_V04   (local LeRobot v3 dataset roots)"""
import json, sys
from pathlib import Path

import av, numpy as np, pandas as pd, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

SF = Path(__file__).resolve().parents[2] / "sfagen"; sys.path.insert(0, str(SF)); sys.path.insert(0, str(SF / "tools"))
from sfagen.camera import Camera  # noqa: E402
from rollout_report import lid  # noqa: E402

BODY = "observation.images.body_cam"
EVAL_REPO = dict(real="eval ..._real_smolvla_10_v00_...", v00="eval ..._real_and_sim_10_3cam_async_...", v04="eval ..._real_and_sim_10_3cam_v04_async_...")
cfg = yaml.safe_load((SF / "configs/openarm_pringles_handover.yaml").read_text())
cam = Camera(cfg["camera"]).perturbed(json.loads((SF / "results/pringles/calibration.json").read_text())["params7"])
ZLID = json.loads((SF / "results/pringles/table_height.json").read_text())["z"] + 0.23


def frame0(root, e):
    eps = pd.read_parquet(sorted((root / "meta/episodes").rglob("*.parquet")))
    r = eps[eps.episode_index == e].iloc[0]
    ci, fi, t0 = int(r[f"videos/{BODY}/chunk_index"]), int(r[f"videos/{BODY}/file_index"]), float(r[f"videos/{BODY}/from_timestamp"])
    with av.open(str(root / f"videos/{BODY}/chunk-{ci:03d}/file-{fi:03d}.mp4")) as f:
        s = f.streams.video[0]; f.seek(int(max(0.0, t0 - 1.0) / s.time_base), stream=s)
        for fr in f.decode(s):
            if float(fr.pts * s.time_base) >= t0 - 0.5 / 30:
                return fr.to_ndarray(format="rgb24")
    raise ValueError(f"{root.name} ep {e}: no frame 0")


def measure(root):
    root = Path(root); eps = pd.read_parquet(sorted((root / "meta/episodes").rglob("*.parquet")))
    prov = root / "meta/sfa_provenance.json"
    df = pd.read_parquet(sorted((root / "data").rglob("*.parquet")), columns=["episode_index", "is_synthetic"]) \
        if "is_synthetic" in json.loads((root / "meta/info.json").read_text())["features"] else None
    if df is not None:  # per-frame flag of the mixed export (provenance export_episode_index is synthetic-only numbering)
        syn = {int(k): bool(v) for k, v in df.groupby("episode_index")["is_synthetic"].first().items()}
    else:
        syn = {int(p["episode_index"]): bool(p.get("synthetic")) for p in json.loads(prov.read_text())["episodes"]} if prov.exists() else {}
    rows, frames = [], {}
    for e in sorted(int(x) for x in eps.episode_index):
        img = frame0(root, e); det = lid(img)
        uv = None if det is None else det[0]
        xy = None if uv is None else cam.backproject_plane(np.atleast_2d(uv), ZLID)[0][:2]
        rows.append(dict(episode=e, synthetic=syn.get(e, False), uv=None if uv is None else uv.tolist(),
                         xy_cm=None if xy is None else (100 * xy).round(2).tolist()))
        frames[e] = img
    return rows, frames


def main():
    out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
    names = ["train_v00", "eval_real", "eval_v00", "train_v04", "eval_v04"]
    data = {n: measure(r) for n, r in zip(names, sys.argv[2:7])}
    for n, (rows, _) in data.items():
        miss = [r["episode"] for r in rows if r["uv"] is None]
        print(n, len(rows), "episodes;", sum(r["synthetic"] for r in rows), "synthetic; lid not found:", miss)
    real0 = [data["train_v00"][1][r["episode"]] for r in data["train_v00"][0] if not r["synthetic"]]
    plate = np.median(np.stack(real0), axis=0).astype(np.uint8)
    pts = lambda rows, f: np.array([r[k] for r in rows if f(r) for k in ["xy_cm"] if r[k] is not None]).reshape(-1, 2)  # noqa: E731
    uvs = lambda rows, f: np.array([r["uv"] for r in rows if f(r) and r["uv"] is not None]).reshape(-1, 2)  # noqa: E731
    report = dict(method="lid detector on body frame 0, back-projected to z_lid", z_lid_m=ZLID, datasets={})
    fig, ax = plt.subplots(2, 3, figsize=(24, 12.5))
    for t in ax[1, 1:]:
        t.sharex(ax[1, 0]); t.sharey(ax[1, 0])  # same top-view scale in every column
    cols = [("real", "train_v00", True, "real-only model: 10 source demos"),
            ("v00", "train_v00", False, "v00 model: 10 real + 65 synthetic"),
            ("v04", "train_v04", False, "v04 model: 10 real + 100 synthetic")]
    for j, (v, trn, real_only, name) in enumerate(cols):
        tr = [r for r in data[trn][0] if not (real_only and r["synthetic"])]; ev = data[f"eval_{v}"][0]
        isreal, issyn, alle = (lambda r: not r["synthetic"]), (lambda r: r["synthetic"]), (lambda r: True)
        R, S, E = pts(tr, isreal), pts(tr, issyn), pts(ev, alle)
        nn = lambda P: [round(float(np.min(np.linalg.norm(P - p, axis=1))), 2) for p in E]  # noqa: E731
        nr, na = nn(R), nn(np.r_[R, S]) if len(S) else nn(R)
        report["datasets"][v] = dict(train=tr, eval=ev, eval_nn_real_cm=nr, eval_nn_real_plus_syn_cm=na)
        lab = dict(R=f"real demos ({len(R)})", S=f"synthetic ({len(S)})", E=f"eval starts ({len(E)})")
        a = ax[0, j]; a.imshow(plate); a.set_xlim(0, cam.W); a.set_ylim(cam.H, 0); a.axis("off")
        u = uvs(tr, issyn)
        if len(u):
            a.scatter(u[:, 0], u[:, 1], s=22, c="#1f77b4", edgecolors="w", linewidths=.4, alpha=.85, label=lab["S"])
        u = uvs(tr, isreal); a.scatter(u[:, 0], u[:, 1], marker="*", s=260, c="#ff7f0e", edgecolors="k", linewidths=.8, label=lab["R"], zorder=4)
        u = uvs(ev, alle); a.scatter(u[:, 0], u[:, 1], marker="X", s=90, c="#d62728", edgecolors="w", linewidths=.8, label=lab["E"], zorder=5)
        for r in ev:
            if r["uv"] is not None:
                a.annotate(str(r["episode"]), r["uv"], xytext=(5, -10), textcoords="offset points", fontsize=7, color="w",
                           bbox=dict(boxstyle="round,pad=.1", fc=(.6, 0, 0, .6), ec="none"))
        a.legend(loc="lower left", fontsize=9)
        a.set_title(f"{name}\nand its {len(E)} eval starts ({EVAL_REPO[v]})\n"
                    f"eval start -> nearest training position: median {np.median(na):.1f} cm, max {max(na):.1f}, "
                    f"{sum(x > 3 for x in na)}/{len(na)} > 3 cm", fontsize=10)
        t = ax[1, j]
        if len(S):
            t.scatter(S[:, 1], S[:, 0], s=18, c="#1f77b4", alpha=.75, label=lab["S"])
        t.scatter(R[:, 1], R[:, 0], marker="*", s=220, c="#ff7f0e", edgecolors="k", label=lab["R"], zorder=4)
        t.scatter(E[:, 1], E[:, 0], marker="X", s=80, c="#d62728", edgecolors="w", label=lab["E"], zorder=5)
        t.set_aspect("equal"); t.grid(alpha=.3); t.legend(fontsize=8, loc="upper left")
        t.set_xlabel("robot y (cm), left ->"); t.set_ylabel("robot x (cm), away from robot ->")
        t.set_title(f"{name}: top view (same positions)", fontsize=10)
    ax[1, 0].invert_xaxis()  # once: x axes are shared
    fig.tight_layout(); fig.savefig(f"{out}.png", dpi=110); plt.close(fig)
    Path(f"{out}.json").write_text(json.dumps(report, indent=1))
    print(f"{out}.png")


if __name__ == "__main__":
    main()
