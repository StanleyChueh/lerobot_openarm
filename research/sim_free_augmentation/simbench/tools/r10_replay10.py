"""All real demos replayed in the 3D model, original vs rail-fixed gripper, with the body camera. One local HTML page.

Per demo and frame (observation.state = measured joints): mesh placements (shared, both models have the same kinematics),
and per model the closest right-arm <-> body pair (distance + witness points) and the signed depth of the right gripper
inside the body column (r09_column_depth.py rule). Body camera: the first frame, and the frame of the deepest model
contact with the rail-fixed model's right arm projected on top (calibrated body camera of the run).
Usage: r10_replay10.py ORIGINAL.yaml RAILFIX.yaml WORK_DIR OUT.html"""
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pinocchio as pin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "sfagen"))
from r09_explainer_data import decimate  # noqa: E402
from sfagen.context import Context  # noqa: E402

orig_cfg, fix_cfg, work, out = sys.argv[1:5]
C = {"original": Context(orig_cfg, work), "railfix": Context(fix_cfg, work)}
names = [g.name for g in C["railfix"].robot.col.geometryObjects]
assert names == [g.name for g in C["original"].robot.col.geometryObjects]
body = names.index("openarm_body_link0_0")
right = [i for i, n in enumerate(names) if n.startswith("openarm_right_") and not any(k in n for k in ("link0", "link1", "link2"))]
grip = [i for i, n in enumerate(names) if n.startswith("openarm_right_") and ("hand" in n or "finger" in n)]


def tri(g):
    return np.array([[t[0], t[1], t[2]] for t in (g.geometry.tri_indices(j) for j in range(g.geometry.num_tris))], int)


M = {}
for tag, ctx in C.items():
    r = ctx.robot; gm = r.col.copy(); gm.removeAllCollisionPairs()
    for i in right:
        gm.addCollisionPair(pin.CollisionPair(body, i))
    G = r.col.geometryObjects; V = {i: np.asarray(G[i].geometry.vertices()) for i in grip + [body]}
    col = V[body][(V[body][:, 2] > .30) & (V[body][:, 2] < .60)]; lo, hi = col.min(0), col.max(0); lo[2], hi[2] = .30, .60
    M[tag] = dict(r=r, gm=gm, gd=pin.GeometryData(gm), V=V, lo=lo, hi=hi)

# meshes: rail-fixed model complete; original model only where it differs (the hands)
meshes, diff = [], []
for tag in ("railfix", "original"):
    for i, g in enumerate(C[tag].robot.col.geometryObjects):
        V, F = np.asarray(g.geometry.vertices()), tri(g)
        if tag == "original" and "hand" not in g.name:
            continue
        if "hand" not in g.name and "finger" not in g.name:
            V, F = decimate(V, F)
        (meshes if tag == "railfix" else diff).append(dict(name=g.name, i=i, v=np.round(V, 5).ravel().tolist(), f=F.ravel().tolist()))

ctx = C["railfix"]; cam = ctx.cam; src = ctx.src
EP = []
for e in ctx.episodes():
    S = np.asarray(src.arrays(e)[0]); sp = M["railfix"]["r"].split(S)
    poses, per = [], {k: dict(dist=[], part=[], wit=[], depth=[]) for k in M}
    for t in range(len(S)):
        for tag, m in M.items():
            r, gm, gd = m["r"], m["gm"], m["gd"]
            q = r.q_full({s: sp[s][t] for s in r.arms}, {s: sp["g" + s][t] for s in r.arms})
            pin.updateGeometryPlacements(r.m, r.d, gm, gd, q)
            d, k = min((pin.computeDistance(gm, gd, k).min_distance, k) for k in range(len(gm.collisionPairs)))
            res = gd.distanceResults[k]
            Mb = gd.oMg[body]; P = np.vstack([m["V"][i] @ gd.oMg[i].rotation.T + gd.oMg[i].translation for i in grip]); pb = (P - Mb.translation) @ Mb.rotation
            ins = np.all((pb > m["lo"]) & (pb < m["hi"]), 1)
            depth = np.where(ins, -np.min(np.minimum(pb - m["lo"], m["hi"] - pb), 1), np.linalg.norm(np.maximum(0, np.maximum(m["lo"] - pb, pb - m["hi"])), axis=1)).min()
            p = per[tag]; p["dist"].append(round(1e3 * d, 1)); p["part"].append(names[gm.collisionPairs[k].second]); p["depth"].append(round(1e3 * depth, 1))
            p["wit"].append(np.round(np.r_[res.getNearestPoint1(), res.getNearestPoint2()], 4).tolist())
            if tag == "railfix":
                poses.append([np.r_[np.round(1e4 * M_.translation), np.round(pin.Quaternion(M_.rotation).coeffs(), 4)].tolist() for M_ in gd.oMg])
    # body camera: first frame + the deepest frame of the rail-fixed model with its right arm projected
    tk = int(np.argmin(per["railfix"]["depth"]))
    frames = src.decode(src.body, e)
    r, gm, gd = M["railfix"]["r"], M["railfix"]["gm"], M["railfix"]["gd"]
    q = r.q_full({s: sp[s][tk] for s in r.arms}, {s: sp["g" + s][tk] for s in r.arms}); pin.updateGeometryPlacements(r.m, r.d, gm, gd, q)
    img = cv2.cvtColor(frames[tk], cv2.COLOR_RGB2BGR); raw = img.copy(); over = img.copy(); edge = np.zeros(img.shape[:2], np.uint8); gedge = edge.copy()
    for i, g in enumerate(gm.geometryObjects):
        n = g.name
        if not (n.startswith("openarm_right_") and any(k in n for k in ("link5", "link6", "link7", "hand", "finger"))):
            continue
        W = np.asarray(g.geometry.vertices()) @ gd.oMg[i].rotation.T + gd.oMg[i].translation; uv, z = cam.project(W)
        F = tri(g); F = F[(z[F] > 0).all(1)]
        polys = [np.round(uv[f]).astype(np.int32) for f in F]
        g_ = "hand" in n or "finger" in n
        color = (255, 170, 40) if g_ else (40, 150, 255)  # BGR: gripper blue, forearm orange
        cv2.fillPoly(over, polys, color); cv2.fillPoly(gedge if g_ else edge, polys, 255)
    img = cv2.addWeighted(over, .45, img, .55, 0)
    for m_, c_ in ((edge, (40, 150, 255)), (gedge, (255, 170, 40))):
        cnts, _ = cv2.findContours(m_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(img, cnts, -1, c_, 2)
    ys, xs = np.nonzero(gedge)
    if len(xs):  # zoom: real image | model outline on it, around the projected gripper
        x0, x1 = max(0, xs.min() - 70), min(img.shape[1], xs.max() + 70); y0, y1 = max(0, ys.min() - 90), min(img.shape[0], ys.max() + 50)
        z = lambda a: cv2.resize(a[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # noqa: E731
        zoom = np.hstack([z(raw), np.full((2 * (y1 - y0), 6, 3), 255, np.uint8), z(img)])
    else:
        zoom = img
    speed = float(np.abs(sp["R"][min(tk + 1, len(S) - 1)] - sp["R"][max(tk - 1, 0)]).max() * src.fps / 2)  # rad/s, fastest right joint
    enc = lambda im: base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]).decode()  # noqa: E731
    EP.append(dict(episode=int(e), n=len(S), poses=poses, m=per, deep=tk, img0=enc(cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR)), img_deep=enc(img), img_zoom=enc(zoom), speed=round(speed, 2)))
    print(e, len(S), "deepest railfix", min(per["railfix"]["depth"]), "@", tk, "original", min(per["original"]["depth"]), flush=True)

D = dict(names=names, meshes=meshes, diff=diff, episodes=EP, source=f'{src.cfg["repo_id"]}@{src.cfg["revision"][:8]}' if hasattr(src, "cfg") else "real_10_v00",
         calib=ctx.calib.get("params7") if ctx.calib else None)
page = (HERE / "r10_replay10_template.html").read_text().replace("__DATA__", json.dumps(D, separators=(",", ":")))
Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(page); print(out, len(page) // 1024, "KB")
