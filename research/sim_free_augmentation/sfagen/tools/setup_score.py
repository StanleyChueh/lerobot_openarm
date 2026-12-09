"""Score the complete task setup (artifacts/simbench_runs/setup_all50/PROTOCOL.md), read-only on the reconstruction caches.
Gates per task: G1 complete, G2 object found (segmented + box fit ok), G3 TCP at grasp inside box footprint + 2 cm,
G4 box extents 0.5-50 cm, G5 setup wall time (config + rig calibration share + table + preflight + recon) <= 600 s,
G6 R17 block truth where it exists. Writes S/results.json and S/sheets/<task>.jpg (frame 0 + projected boxes per demo).
Usage: setup_score.py S RIG_RESULTS_JSON TRUTH_JSON TASK [TASK ...]"""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402

GROW, LO, HI, BUDGET, TOL = 0.02, 0.005, 0.50, 600.0, 0.015


def box_corners(T, d):
    x, y, h = d[0] / 2, d[1] / 2, d[2]
    P = np.array([[sx * x, sy * y, z, 1] for sx in (-1, 1) for sy in (-1, 1) for z in (0, h)])
    return (T @ P.T).T[:, :3]


def finger_vertices(rec, arm, t):
    """world hull vertices of the finger geometries of `arm` (children of its configured finger joints): arm at state frame t,
    fingers at the gripper value commanded while holding (min over the next 60 frames), placed like Recon.tcp (+ per-frame fix)."""
    g = {arm: float(np.min(rec.grip_v[arm][int(t):int(t) + 60]))} if arm in rec.grip_v else None   # G3c: fingers as commanded while holding
    R = rec.robot; R.fk(rec.q_at(t), g); fj = {R.m.getJointId(n) for n in (R.grip[arm] or {}).get("finger_joints", [])}
    V = [P for (n, s, P), g in zip(R.link_points(), R.vis.geometryObjects) if g.parentJoint in fj]
    V = np.concatenate(V) if V else np.zeros((0, 3)); F = rec._fix(arm, t)
    return V @ F[:3, :3].T + F[:3, 3]


def draw(img, uv, col):
    E = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    for a, b in E:
        cv2.line(img, tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[b]), col, 2)


def score_task(S, task, share, truth):
    O = S / f"setup_{task}"; res = {"task": task, "demos": [], "fail": []}
    stages = (O / "stages.txt").read_text().split("\n") if (O / "stages.txt").exists() else []
    bad = [s for s in stages if s.strip() and not s.endswith(" 0")]
    times = json.loads((O / "times.json").read_text()) if (O / "times.json").exists() else None
    if times is None or bad:
        res["fail"].append(f"G1 stage failed: {bad or 'not finished'}")
    tiles = []
    for cf in sorted(O.glob("cfg_*.yaml")):
        ctx = Context(str(cf))
        for e in ctx.episodes():
            row = {"config": cf.stem, "episode": e, "objects": []}; res["demos"].append(row)
            if not (ctx.cache_dir / f"recon_ep{e}.npz").exists():
                res["fail"].append(f"G1 {cf.stem} ep{e}: no reconstruction"); continue
            rec = Recon(ctx, e, "cuda:0"); img = rec.F[0].copy()
            if img.shape[-1] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            for ko, o in enumerate(rec.objects):
                n = o["name"]; d = [float(x) for x in o["dims"]]; T = np.asarray(o["table"])
                src = rec.info.get("objects", {}).get(n, {}).get("source"); fi = rec.info.get("object_fit", {}).get(n, {}); fs = fi.get("status")
                tcp = rec.tcp(o["arm"], o["grasp_frame"])[:3, 3]; p = np.linalg.inv(T) @ np.r_[tcp, 1]
                inside = len(d) == 3 and abs(p[0]) <= d[0] / 2 + GROW and abs(p[1]) <= d[1] / 2 + GROW
                fv = finger_vertices(rec, o["arm"], o["grasp_frame"]); fb = (np.linalg.inv(T) @ np.c_[fv, np.ones(len(fv))].T).T[:, :3]
                gap = np.maximum(np.c_[np.abs(fb[:, 0]) - d[0] / 2, np.abs(fb[:, 1]) - d[1] / 2, np.maximum(-fb[:, 2], fb[:, 2] - d[2])], 0) if len(d) == 3 else None
                fgap = float(np.linalg.norm(gap, axis=1).min()) if gap is not None and len(gap) else float("inf")
                r = {"name": n, "proxy": o.get("proxy"), "dims_cm": [round(100 * x, 1) for x in d], "segmentation": src, "fit_status": fs,
                     "tcp_in_box_frame_cm": [round(100 * float(x), 1) for x in p[:3]], "g2": src != "tcp_fallback" and fs == "ok" and bool(fi.get("frame0")), "frame0": fi.get("frame0"), "g3_v1_tcp": bool(inside), "finger_gap_cm": round(100 * fgap, 2), "g3": fgap <= GROW,
                     "g4": len(d) == 3 and all(LO <= x <= HI for x in d)}
                cc = rec.info.get("contact_complete", {}).get(n, {})
                if cc.get("applied"):                    # R28: G3 of the box before growth (the grown box contains the contact by construction)
                    Tb, db = np.asarray(cc["table_before"]), cc["dims_before"]; vb_ = (np.linalg.inv(Tb) @ np.c_[fv, np.ones(len(fv))].T).T[:, :3]
                    gb = np.maximum(np.c_[np.abs(vb_[:, 0]) - db[0] / 2, np.abs(vb_[:, 1]) - db[1] / 2, np.maximum(-vb_[:, 2], vb_[:, 2] - db[2])], 0)
                    r["r28_grow_cm"] = cc["grow_cm"]; r["finger_gap_before_growth_cm"] = round(100 * float(np.linalg.norm(gb, axis=1).min()), 2)
                for arm_x, fr_x, kind_x in o.get("extra_grasps", []):   # R24: every grasp of the object, at the box pose of that frame
                    Tx = np.linalg.inv(rec.obj_pose(ko, fr_x + 3)); fx = rec.tcp(arm_x, fr_x)[:3, 3]
                    fv_x = finger_vertices(rec, arm_x, fr_x); vb = (Tx @ np.c_[fv_x, np.ones(len(fv_x))].T).T[:, :3]
                    gx = np.maximum(np.c_[np.abs(vb[:, 0]) - d[0] / 2, np.abs(vb[:, 1]) - d[1] / 2, np.maximum(-vb[:, 2], vb[:, 2] - d[2])], 0)
                    gx = float(np.linalg.norm(gx, axis=1).min()) if len(gx) else float("inf")
                    r.setdefault("extra_grasps", []).append({"arm": arm_x, "frame": int(fr_x), "kind": kind_x, "finger_gap_cm": round(100 * gx, 2)})
                    r["g3"] = r["g3"] and gx <= GROW
                    uv, _ = rec.cam.project(fx[None]); cv2.circle(img, tuple(int(v) for v in uv[0]), 5, (255, 255, 0), -1)
                if truth is not None and str(e) in truth:
                    tb = [t for t in truth[str(e)] if "xy" in t]
                    t = min(tb, key=lambda t: np.linalg.norm(np.array(t["xy"]) - tcp[:2])); a, b = sorted(d[:2]), sorted(t["dims"][:2])
                    r["truth"] = {"centre_cm": round(100 * float(np.linalg.norm(T[:2, 3] - np.array(t["xy"]))), 2),
                                  "footprint_cm": [round(100 * (a[0] - b[0]), 2), round(100 * (a[1] - b[1]), 2)], "height_cm": round(100 * (d[2] - t["dims"][2]), 2)}
                    r["g6"] = r["truth"]["centre_cm"] <= 100 * TOL and max(map(abs, r["truth"]["footprint_cm"])) <= 100 * TOL and abs(r["truth"]["height_cm"]) <= 100 * TOL
                if not r["g3_v1_tcp"]:
                    res.setdefault("g3_v1_tcp_fail", []).append(f"{cf.stem} ep{e} {n}: tcp {r['tcp_in_box_frame_cm']} dims {r['dims_cm']}")
                for g in ("g2", "g3", "g4", "g6"):
                    if r.get(g) is False:
                        res["fail"].append(f"{g.upper()} {cf.stem} ep{e} {n}: dims {r['dims_cm']} seg {src} fit {fs} tcp {r['tcp_in_box_frame_cm']} {r.get('truth', '')}")
                row["objects"].append(r)
                if len(d) == 3:
                    uv, _ = rec.cam.project(box_corners(T, d)); draw(img, uv, (0, 255, 0) if r["g2"] and r["g3"] and r["g4"] else (0, 0, 255))
                uv, _ = rec.cam.project(tcp[None]); cv2.circle(img, tuple(int(v) for v in uv[0]), 5, (255, 0, 255), -1)
            row["lag"] = rec.info.get("lag")
            cv2.putText(img, f"{cf.stem} ep{e}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(cv2.resize(img, (320, 240))); del rec
    if tiles:
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        (S / "sheets").mkdir(exist_ok=True)
        cv2.imwrite(str(S / "sheets" / f"{task}.jpg"), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    if times:
        par = times.get("preflight_recon_wall_s")   # v2 driver: preflight runs alongside the reconstruction
        tot = times["autoconfig_s"] + share + times["table_s"] + (par if par is not None else times["preflight_s"] + times["recon_s"])
        res["seconds"] = {**{k: round(v, 1) for k, v in times.items() if k.endswith("_s")}, "rig_calibration_share_s": share, "total_s": round(tot, 1)}
        if tot > BUDGET:
            res["fail"].append(f"G5 setup {tot:.0f} s > {BUDGET:.0f} s")
    res["pass"] = not res["fail"]
    return res


if __name__ == "__main__":
    S, rig, truth = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), json.loads(Path(sys.argv[3]).read_text())
    pool = {t: p for p, r in rig["pools"].items() if p.startswith("pool") for t in r["tasks"]}
    out = S / "results.json"; allr = json.loads(out.read_text()) if out.exists() else {}
    for t in sys.argv[4:]:
        allr[t] = score_task(S, t, rig["pools"][pool[t]]["s_per_task"], truth.get(t)); r = allr[t]
        print(t, "PASS" if r["pass"] else "FAIL", r.get("seconds", {}).get("total_s"), r["fail"][:4], flush=True)
    out.write_text(json.dumps(allr, indent=1))
