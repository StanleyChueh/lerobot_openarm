"""Object-position distribution drawn on the body-camera view, for any sfagen task / robot.

Real source demos (stars, labelled by demo id), selected synthetic episodes (dots coloured by the source demo they were
made from, with a line back to that source), and proposed targets where no candidate passed (grey x). Positions are the
moved object's base centre at its source height (recon cache), projected with the run's calibrated body camera onto
the source episode's background plate. Second panel: the same in robot-frame top view. Also writes OUT.json with every
dot (pixel, xy, source, family, why) for interactive reports.
Usage: camera_distribution.py RUN_DIR CONFIG OUT_PREFIX [SELECTION_JSON] [PLATE_EPISODE]
RUN_DIR holds group dirs (each with candidates/ and cache/) and selection.json (or pass SELECTION_JSON)."""
import collections, json, sys
from pathlib import Path

import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfagen"))
from sfagen.context import Context  # noqa: E402

MOVED = ("object_workspace", "object_position")


def load(run, config, selection=None):
    groups = sorted(p for p in run.iterdir() if p.is_dir() and (p / "candidates").exists() and not p.name.endswith("_export"))
    ctx = Context(config, groups[0])
    obj = ctx.cfg.get("variations", {}).get("object_targets", {}).get("object")
    src = {}
    for f in sorted((groups[0] / "cache").glob("recon_ep*.npz")):
        objs = json.loads(str(np.load(f, allow_pickle=True)["objects"]))
        o = next((x for x in objs if x["name"] == obj), objs[0]) if objs else None
        if o is not None:
            src[int(f.stem[8:])] = np.array(o["table"])[:3, 3]
    sel = json.loads(Path(selection or run / "selection.json").read_text())["selection"]
    tried = collections.defaultdict(bool)
    for g in groups:
        for cj in (g / "candidates").glob("ep*/checks.json"):
            e = int(cj.parent.name[2:])
            ot = json.loads((cj.parent / "generation_manifest.json").read_text())["config"].get("variations", {}).get("object_targets") or {}
            for k, v in json.loads(cj.read_text()).items():
                if e not in src:
                    continue
                if "shift_m" in v and v.get("family") in MOVED:
                    xy = src[e][:2] + np.asarray(v["shift_m"][:2])
                elif "_target_" in k and isinstance(ot.get("positions_xy_m"), list):  # failed in planning: no shift stored
                    xy = np.asarray(ot["positions_xy_m"][int(k.split("_target_")[1][:3])], float)
                else:
                    continue
                tried[tuple(np.round(xy, 3))] |= bool(v["pass"])
    return ctx, src, sel, tried


def main():
    run, config, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    selection = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    ctx, src, sel, tried = load(run, config, selection)
    plate_e = int(sys.argv[5]) if len(sys.argv) > 5 else sorted(src)[0]
    groups = sorted(p for p in run.iterdir() if p.is_dir() and (p / "cache").exists() and not p.name.endswith("_export"))
    plate = ctx.src.load(plate_e, cams=[ctx.src.body]).frames[ctx.src.body][0]  # real first frame (object at demo spot)
    cam = ctx.cam
    z = float(np.median([p[2] for p in src.values()]))
    P3 = lambda xy, zz=z: np.c_[np.atleast_2d(xy), np.full(len(np.atleast_2d(xy)), zz)]  # noqa: E731
    ids = sorted(src); col = {e: plt.cm.tab10(i % 10) for i, e in enumerate(ids)}
    dots = []
    for r in sel:
        xy = np.asarray(r["pos"], float); s = r["source"]
        uv = cam.project(P3(xy, src[s][2]))[0][0]
        dots.append(dict(source=s, family=r["family"], key=r["key"], xy=xy.tolist(), uv=uv.tolist(), shift_cm=r.get("shift_cm"),
                         score=r.get("score"), why=r.get("why")))
    blocked = np.array([k for k, ok in tried.items() if not ok]) if any(not ok for ok in tried.values()) else np.zeros((0, 2))
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw=dict(width_ratios=[1.45, 1]))
    a = ax[0]; a.imshow(plate); a.set_xlim(0, cam.W); a.set_ylim(cam.H, 0); a.axis("off")
    if len(blocked):
        b = cam.project(P3(blocked))[0]; a.scatter(b[:, 0], b[:, 1], marker="x", s=22, c="#bbbbbb", lw=1.2, label=f"proposed, no safe episode ({len(blocked)})")
    for d in dots:
        su = cam.project(P3(src[d["source"]][:2], src[d["source"]][2]))[0][0]
        if d["family"] in MOVED:
            a.plot([su[0], d["uv"][0]], [su[1], d["uv"][1]], c=col[d["source"]], lw=.7, alpha=.55)
            a.scatter(*d["uv"], s=30, color=col[d["source"]], edgecolors="k", linewidths=.4)
    n_same = collections.Counter(d["source"] for d in dots if d["family"] not in MOVED)
    for e in ids:
        u = cam.project(P3(src[e][:2], src[e][2]))[0][0]
        a.scatter(*u, marker="*", s=300, color=col[e], edgecolors="k", linewidths=1, zorder=5)
        a.annotate(str(e), u, xytext=(5, -9), textcoords="offset points", fontsize=8, color="w",
                   bbox=dict(boxstyle="round,pad=.12", fc=(0, 0, 0, .55), ec="none"))
    moved = sum(d["family"] in MOVED for d in dots)
    a.set_title(f"Body camera (real frame of demo {plate_e}): {len(ids)} real demos = stars, {moved} synthetic with the object moved = dots\n"
                f"linked to the demo they were made from; {len(dots) - moved} more synthetic keep the object at the demo spot "
                f"({', '.join(f'demo {e}: {n}' for e, n in sorted(n_same.items()))})", fontsize=9)
    if len(blocked):
        a.legend(loc="lower left", fontsize=8)
    t = ax[1]
    if len(blocked):
        t.scatter(blocked[:, 1], blocked[:, 0], marker="x", s=22, c="#bbbbbb", lw=1.2)
    for d in dots:
        if d["family"] in MOVED:
            s = src[d["source"]]
            t.plot([s[1], d["xy"][1]], [s[0], d["xy"][0]], c=col[d["source"]], lw=.7, alpha=.55)
            t.scatter(d["xy"][1], d["xy"][0], s=26, color=col[d["source"]], edgecolors="k", linewidths=.4)
    for e in ids:
        t.scatter(src[e][1], src[e][0], marker="*", s=260, color=col[e], edgecolors="k", zorder=5)
        t.annotate(str(e), (src[e][1], src[e][0]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    t.set_aspect("equal"); t.invert_xaxis(); t.set_xlabel("robot y (m), left ->"); t.set_ylabel("robot x (m), away from robot ->")
    t.set_title("Top view (same dots)", fontsize=10); t.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(f"{out}.png", dpi=110); plt.close(fig)
    Path(f"{out}.json").write_text(json.dumps(dict(plate_episode=plate_e, image_size=[cam.W, cam.H],
        sources={e: dict(xyz=src[e].tolist(), uv=cam.project(P3(src[e][:2], src[e][2]))[0][0].tolist()) for e in ids},
        blocked_xy=blocked.tolist(), blocked_uv=cam.project(P3(blocked))[0].tolist() if len(blocked) else [], dots=dots), indent=1))
    print(f"{out}.png", len(dots), "dots", len(blocked), "blocked targets")


if __name__ == "__main__":
    main()
