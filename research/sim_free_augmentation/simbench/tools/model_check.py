"""Check every real state and save per-frame nearest pairs and RGB overlays at closest frames."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfagen"))
from sfagen.context import Context
from sfagen.clearance import Clearance


def overlay(ctx, sp, frame, image, geometry):
    from sfagen.mesh import splat
    q = {a: sp[a][frame] for a in ctx.robot.arms}
    g = {a: sp["g" + a][frame] for a in ctx.robot.arms if "g" + a in sp}
    points = geometry.world(geometry.placements(q, g))
    _, labels, _ = splat(points, geometry.gid, ctx.cam, dev=geometry.dev)
    owners = np.asarray(geometry.side + ["background"])[labels.cpu().numpy()]
    out = image.copy()
    for side in ["B", *ctx.robot.arms]:
        mask = (owners == side).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = (255, 160, 20) if side == "B" else (0, 235, 255) if side == ctx.robot.arms[0] else (255, 110, 200)
        cv2.drawContours(out, [c for c in contours if cv2.contourArea(c) >= 9], -1, color, 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("output", type=Path)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--lags", type=Path, help="JSON mapping from episode ID to the frozen video-to-state lag in frames")
    args = ap.parse_args()
    lags = json.loads(args.lags.read_text()) if args.lags else None
    from sfagen.mesh import Geometry
    ctx = Context(args.config, args.work_dir)
    checker = Clearance(ctx.robot)
    geometry = Geometry(ctx.robot, device="cpu", spacing=.002)
    groups = [k for k, v in checker.groups.items() if len(v)]
    pairs = [[checker.cm.geometryObjects[int(i)].name for i in p] for p in checker.pairs]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for ep in ctx.episodes():
        S, _ = ctx.src.arrays(ep)
        d, ids = checker.series(S, groups)
        np.savez_compressed(out / f"ep{ep}.npz", distance_m=d, pair_index=ids)
        images = ctx.src.decode(ctx.src.body, ep)
        sp = ctx.robot.split(S)
        row = {}
        for j, group in enumerate(groups):
            t = int(d[:, j].argmin())
            row[group] = dict(min_m=float(d[t, j]), frame=t, pair=pairs[ids[t, j]], contact_frames=int((d[:, j] <= 0).sum()))
            lag = float(lags[str(ep)]) if lags else 0.0
            video_frame = int(np.clip(np.rint(t - lag), 0, len(images) - 1))
            row[group].update(rgb_frame=video_frame, lag_frames=lag)
            im = overlay(ctx, sp, t, images[video_frame], geometry)
            cv2.imwrite(str(out / f"ep{ep}_{group}_f{t}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        summary[ep] = dict(frames=len(S), groups=row, collision_frames=int((d <= 0).any(1).sum()))
        print(ep, row, flush=True)
    report = dict(source=ctx.cfg["source"], groups=groups, pairs=pairs, episodes=summary,
                  invariant=bool(summary and groups and all(v["collision_frames"] == 0 for v in summary.values())))
    (out / "model_check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
