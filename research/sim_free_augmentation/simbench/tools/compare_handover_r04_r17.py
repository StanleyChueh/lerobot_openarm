"""Compare two published handover_block datasets (CPU, read-only): R04 (Hub v3.0 1436e39, local copy robotwin_sfagen_v1r4)
vs R17 (Hub v3.0 b7f60596, local copy robotwin_sfagen_r17). Same 10 source demos (byte-identical), 100 synthetic each.
Writes OUT/compare.json and figures: dots on the head camera, shift histogram, per-source counts, frame sheets.
Image metrics on frame 0 (block already moved, arm still at its source pose), red-block colour masks:
  artifact_px   frame-0 pixels differing > 40 from the source away from both block places (holes, smears; arm not moved yet)
  ghost_px      reddish pixels inside the SOURCE block's frame-0 footprint (dilated 3 px) that are not part of the synthetic
                block's own component = leftovers of the block at its old place (0 when the new block covers the old spot)
  area_ratio    synthetic block pixel area / source block pixel area (1 = same apparent size; perspective changes it a little)
Usage: compare_handover_r04_r17.py OUT_DIR"""
import collections, json, sys
from pathlib import Path
import cv2, numpy as np
SB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(SB.parent / "sfagen")); sys.path.insert(0, str(SB / "tools"))
from sfagen.camera import Camera  # noqa: E402
import review_episodes as rv  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
WT = SB.parents[2]; D = WT / "artifacts/simbench_data"; RUNS = WT / "artifacts/simbench_runs"
SETS = {"R04": D / "robotwin_sfagen_v1r4/handover_block", "R17": D / "robotwin_sfagen_r17/handover_block"}
import os  # noqa: E402
SETS.update({k: D / v for k, v in json.loads(os.environ.get("COMPARE_SETS", "{}")).items()})  # e.g. {"R17": "robotwin_sfagen_r17t/handover_block"}
CAM = "observation.images.cam_high"; res = {}
truth = json.loads((SB / "results/r13/aloha_camera_truth.json").read_text()); T = Camera({"intrinsics": truth["intrinsics"], "extrinsics": truth})
src = rv.meta(SETS["R17"] / "source")


def cam_err(cam):  # r16_rig_refine metric: median reprojection of a table-height grid vs the recorded camera, in px
    g = np.stack(np.meshgrid(np.linspace(.45, .95, 11), np.linspace(-.35, .35, 15), np.linspace(.74, .90, 3)), -1).reshape(-1, 3)
    ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H); u, _ = cam.project(g)
    e = np.linalg.norm(u - ut, axis=1)[vis]; return round(float(np.median(e)), 2), round(float(e.max()), 2)


def red(img, faint=False):
    r, g, b = (img[..., i].astype(int) for i in range(3))
    return (r - np.maximum(g, b) > 30) & (r > 120) if faint else (r > 140) & (g < 90) & (b < 90)


def block_metrics(syn_f0, src_f0):
    s_m = red(src_f0); n_s = int(s_m.sum())
    lab_n, lab = cv2.connectedComponents(red(syn_f0).astype(np.uint8))
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1 if lab_n > 1 else 0
    newblk = cv2.dilate((lab == big).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    old = cv2.dilate(s_m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ghost = red(syn_f0, faint=True) & old & ~newblk
    # artifacts: frame 0 differs from the source away from both block places (the arm has not moved yet in frame 0)
    away = ~(cv2.dilate((old | newblk).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
    diff = np.abs(syn_f0.astype(int) - src_f0.astype(int)).max(2) > 40
    return {"ghost_px": int(ghost.sum()), "artifact_px": int((diff & away).sum()), "area_ratio": round(float((lab == big).sum() / max(n_s, 1)), 3), "src_px": n_s}


src0 = {e: rv.frames(src, e, CAM, (640, 480))[0] for e in range(10)}
for name, root in SETS.items():
    prov = json.loads((root / "synthetic/meta/sfa_provenance.json").read_text()); cfg = prov["config"]
    eps = json.loads((root / "synthetic/meta/sfa_provenance_merged.json").read_text())["episodes"]
    sp = {int(k): np.asarray(v, float) for k, v in cfg["variations"]["object_targets"]["source_positions_xy_m"].items()}
    cam = Camera(cfg["camera"]).perturbed(prov["camera_calibration"]["params7"])
    syn = rv.meta(root / "synthetic"); rows = []
    for ep in eps:
        e, s = ep["episode_index"], ep["source_real_episode"]; d = np.asarray(ep["shift_m"][:2])
        pos = sp[s] + d if ep["family"] == "object_workspace" else sp[s]
        f0 = rv.frames(syn, e, CAM, (640, 480))[0]
        rows.append({"episode": e, "source": s, "family": ep["family"], "shift_cm": round(100 * float(np.hypot(*d)), 2),
                     "pos": [round(float(x), 4) for x in pos], "frames": ep["n_frames"], "edited_frames": int(np.sum(ep.get("frames_edited", 0))) if isinstance(ep.get("frames_edited"), list) else ep.get("frames_edited"),
                     **block_metrics(f0, src0[s])})
    P = np.array([r["pos"] for r in rows]); nn = np.sort(np.linalg.norm(P[:, None] - P[None], axis=2), 1)[:, 1]
    cells = {tuple(np.round(p / .03).astype(int)) for p in P}
    af = np.array([r["artifact_px"] for r in rows]); sh = np.array([r["shift_cm"] for r in rows]); gh = np.array([r["ghost_px"] for r in rows]); ar = np.array([r["area_ratio"] for r in rows])
    res[name] = {"camera_err_px_median_max": cam_err(cam), "object_proxy": cfg["objects"]["block"]["proxy"], "object_fit": cfg.get("reconstruction", {}).get("object_proxy"),
                 "swept_certificate": "swept_clearance" in cfg.get("checks", {}), "texture_bank": bool(cfg.get("render", {}).get("robot_texture")),
                 "families": dict(collections.Counter(r["family"] for r in rows)), "per_source": dict(sorted(collections.Counter(r["source"] for r in rows).items())),
                 "shift_cm": {"median": round(float(np.median(sh)), 2), "p90": round(float(np.percentile(sh, 90)), 2), "max": round(float(sh.max()), 2)},
                 "cells_3cm": len(cells), "nn_spacing_cm": {"median": round(100 * float(np.median(nn)), 2), "cv": round(float(nn.std() / nn.mean()), 3)},
                 "ghost_px": {"median": float(np.median(gh)), "p90": float(np.percentile(gh, 90)), "episodes_over_50px": int((gh > 50).sum())},
                 "artifact_px": {"median": float(np.median(af)), "p90": float(np.percentile(af, 90)), "episodes_over_200px": int((af > 200).sum())},
                 "area_ratio": {"median": round(float(np.median(ar)), 3), "p10": round(float(np.percentile(ar, 10)), 3), "p90": round(float(np.percentile(ar, 90)), 3)},
                 "source_positions": {int(k): v.tolist() for k, v in sp.items()}, "episodes": rows}
    print(name, {k: v for k, v in res[name].items() if k not in ("episodes", "source_positions")}, flush=True)

# object box dims per source demo: pre-R17 proxy (R17 baseline measurement) vs R17 v3.8 fit, both vs RoboTwin truth 6x6x20 cm
base = json.loads((RUNS / "r17_object/baseline.json").read_text())["handover_block"]
fit = {}
for p in sorted((RUNS / "r17_object_v38").glob("dev_handover_block_p*.json")):
    fit.update(json.loads(p.read_text())["handover_block"])
res["object_dims_cm"] = {e: {"proxy": [round(x, 1) for x in base[e][0]["dims_cm"]], "fit": [round(x, 1) for x in fit[e][0]["dims_cm"]],
                             "truth": base[e][0]["true_dims_cm"], "proxy_centre_err_cm": round(base[e][0]["centre_err_cm"], 2),
                             "fit_centre_err_cm": round(fit[e][0]["centre_err_cm"], 2)} for e in sorted(fit, key=int) if e in base}

# dots on the recorded head camera (frame 0 of source demo 0), at table height
img = src0[0].copy(); z = 0.736
for name, col in (("R04", (230, 60, 50)), ("R17", (40, 110, 255))):
    P = np.array([r["pos"] for r in res[name]["episodes"]]); uv, _ = T.project(np.c_[P, np.full(len(P), z)])
    for u, v in uv:
        cv2.circle(img, (int(u) + (-3 if name == "R04" else 3), int(v)), 5, col, -1, cv2.LINE_AA)
S = np.array(list(res["R17"]["source_positions"].values())); uv, _ = T.project(np.c_[S, np.full(len(S), z)])
for u, v in uv:
    cv2.drawMarker(img, (int(u), int(v)), (0, 0, 0), cv2.MARKER_STAR, 16, 2)
cv2.imwrite(str(OUT / "dots_on_camera.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

# frame sheets: per source demo 1,4,8, the R04 and R17 episodes with the most similar target; frames at 0 %, 30 %, 60 % of the episode
rows_out = []
for s in (1, 4, 8):
    a = [r for r in res["R04"]["episodes"] if r["source"] == s and r["family"] == "object_workspace"]
    b = [r for r in res["R17"]["episodes"] if r["source"] == s]
    i, j = min(((x, y) for x in a for y in b), key=lambda t: np.hypot(*(np.array(t[0]["pos"]) - t[1]["pos"])))
    line = []
    for lab, ds, e, n in (("source", src, s, None), ("R04", rv.meta(SETS["R04"] / "synthetic"), i["episode"], i["shift_cm"]), ("R17", rv.meta(SETS["R17"] / "synthetic"), j["episode"], j["shift_cm"])):
        F = rv.frames(ds, e, CAM, (320, 240)); tiles = [F[int(k * (len(F) - 1))].copy() for k in (0, .3, .6)]
        tiles[0] = rv.label(tiles[0], f"{lab} demo {s}" if n is None else f"{lab} ep {e}: moved {n:.1f} cm")
        line.append(np.hstack(tiles))
    rows_out.append(np.vstack(line)); res.setdefault("sheet_pairs", []).append({"source": s, "R04": i["episode"], "R17": j["episode"]})
for k, sheet in enumerate(rows_out):
    cv2.imwrite(str(OUT / f"sheet_source{(1, 4, 8)[k]}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
(OUT / "compare.json").write_text(json.dumps(res, indent=1, default=str))
