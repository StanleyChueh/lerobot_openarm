"""R14 pilot frame sheets (read-only): source vs R12 vs pilot-fitted vs pilot-recorded rendered body frames at the same
world target, at frame 0 (robot not moved yet), the approach knot and 3 frames before the grasp.
Target choice per source episode (fixed rule, before looking): among targets passing in the recorded pilot, the one with
the largest shift and the one with the median shift; the other runs use their passing candidate nearest in world x/y.
Usage: r14_pilot_sheet.py OUT_DIR TASK GROUP EP [EP ...]"""
import json, sys
from pathlib import Path

import cv2, numpy as np, yaml

HERE = Path(__file__).resolve().parent; SB = HERE.parent; SF = SB.parent / "sfagen"; RUNS = SB.parents[2] / "artifacts/simbench_runs"
sys.path.insert(0, str(SF))
from sfagen.data import Source  # noqa: E402

OUT = Path(sys.argv[1]); task, grp = sys.argv[2], sys.argv[3]; eps = [int(e) for e in sys.argv[4:]]; OUT.mkdir(parents=True, exist_ok=True)
RUN = {"R12": RUNS / "r12_robotwin_same_speed", "fitted": RUNS / "r14_pilot_fitted", "recorded": RUNS / "r14_pilot_recorded"}
src = Source(yaml.safe_load((SB / "configs/r14pilot_recorded" / f"{task}_{grp}.yaml").read_text())["source"])


def gdir(run):
    return run / task / grp


def label(im, s):
    im = im.copy(); cv2.putText(im, s, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3); cv2.putText(im, s, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return im


rows_meta = []
for e in eps:
    F = src.decode(src.body, e)
    P = {n: json.loads((gdir(r) / "candidates" / f"ep{e}/checks.json").read_text()) for n, r in RUN.items()}
    P = {n: {k: v for k, v in d.items() if v.get("pass")} for n, d in P.items()}
    rec = sorted(P["recorded"].items(), key=lambda kv: -np.hypot(*kv[1]["shift_m"][:2]))
    for pick, (tid, c) in (("largest shift", rec[0]), ("median shift", rec[len(rec) // 2])):
        tgt = np.array(c["marks"]["target_xy_m"]); meta = dict(episode=e, pick=pick, target_xy_m=tgt.tolist(), runs={})
        grid = []
        m0 = c["marks"]; fr_src = [0, m0["t_approach"], max(m0["t_grasp"] - 3, 0)]
        grid.append([label(F[f], f"source ep{e} f{f}") for f in fr_src])
        crops = []
        for n in ("R12", "fitted", "recorded"):
            k, cc = min(P[n].items(), key=lambda kv: np.hypot(*(np.array(kv[1]["marks"]["target_xy_m"]) - tgt)))
            dist = float(np.hypot(*(np.array(cc["marks"]["target_xy_m"]) - tgt))); m = cc["marks"]
            V = np.load(gdir(RUN[n]) / "body" / f"{e}_{k}.npy", mmap_mode="r")
            fo = [0, m["t_approach_out"], max(m["t_grasp_out"] - 3, 0)]
            grid.append([label(np.asarray(V[f]), f"{n} {k[-3:]} f{f}") for f in fo])
            dif = np.abs(np.asarray(V[0]).astype(int) - F[0].astype(int)).max(-1) > 30
            meta["runs"][n] = dict(candidate=k, target_dist_m=round(dist, 3), changed_px_f0=int(dif.sum()))
            crops.append((n, np.asarray(V[0]), dif))
        # zoom on frame 0 around everything any run changed (where the moved object and its label landed)
        ys, xs = np.nonzero(np.any([d for _, _, d in crops], 0))
        y0, y1, x0, x1 = (max(ys.min() - 20, 0), min(ys.max() + 20, 480), max(xs.min() - 20, 0), min(xs.max() + 20, 640)) if len(ys) else (0, 480, 0, 640)
        z = [label(F[0][y0:y1, x0:x1], "source f0")] + [label(im[y0:y1, x0:x1], f"{n} f0") for n, im, _ in crops]
        s = min(1.0, 1200 / sum(a.shape[1] for a in z))
        z = np.concatenate([cv2.resize(a, (int(a.shape[1] * s), int(a.shape[0] * s))) for a in z], 1)
        sheet = np.concatenate([np.concatenate([cv2.resize(a, (320, 240)) for a in r], 1) for r in grid], 0)
        tag = f"ep{e}_{'max' if pick.startswith('largest') else 'med'}"
        cv2.imwrite(str(OUT / f"{tag}_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(OUT / f"{tag}_zoom.jpg"), cv2.cvtColor(z, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta["files"] = [f"{tag}_sheet.jpg", f"{tag}_zoom.jpg"]; rows_meta.append(meta); print(json.dumps(meta), flush=True)
(OUT / "sheets.json").write_text(json.dumps(rows_meta, indent=1))
