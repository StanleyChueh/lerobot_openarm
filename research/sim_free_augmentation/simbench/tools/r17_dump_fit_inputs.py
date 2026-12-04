"""R17 debug (read-only): rebuild Recon with the fit config and save, per box object, everything sfagen.object_fit.fit sees
(masks, kinematic object poses, camera, frame-0 'what disappears' mask, frame 0 and its after-grasp reference image), so the
fit can be studied offline on CPU in seconds. Usage: r17_dump_fit_inputs.py RUN_DIR TASK EP OUT_PKL  (env R17_ROBOT)"""
import os, pickle, sys
from pathlib import Path
import numpy as np, yaml
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen import recon as R, object_fit  # noqa: E402

run, task, e, outp = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
import shutil  # noqa: E402
W = Path(outp).with_suffix(""); (W / "cache").mkdir(parents=True, exist_ok=True)    # private work dir: SAM2 caches linked, no recon cache
src = run / task / "work"
for f in src.iterdir():
    if f.is_file():
        shutil.copy2(f, W / f.name)
for f in (src / "cache").glob(f"sam2_*_ep{e}.npz"):
    (W / "cache" / f.name).unlink(missing_ok=True); (W / "cache" / f.name).symlink_to(f)
c = yaml.safe_load((run / task / "fit.yaml").read_text()); c["work_dir"] = str(W); (W / "fit.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
ctx = Context(str(W / "fit.yaml"))
if task.startswith("stack"):            # same per-demo objects as r17_object_eval.py
    ev = ctx.robot.gripper_events(ctx.src.arrays(e)[1]); cl = sorted((t, s) for s, d in ev.items() for t in d["closes"])
    proto = next(iter(ctx.cfg["objects"].values()))["proxy"]; ctx.cfg["objects"] = {}
    for i, (tc, s) in enumerate(cl):
        ctx.cfg["objects"][f"block_{i}"] = {"grasped_by": s, "grasp_index": sum(1 for x, y in cl if y == s and x < tc), "proxy": dict(proto)}
refs, snaps, orig_fit, orig_ref = {}, [], object_fit.fit, R.Recon._after_ref


def ref_hook(self, t_from, dil=15, step=2, t_to=None):
    out = orig_ref(self, t_from, dil, step, t_to); refs[(t_from, t_to)] = out; return out


def fit_hook(rec, k, obj_ok, cfg=None, mask0=None, **kw):
    if not snaps:                                   # first call = before any box is changed: save every object once
        T = rec.T; pk = lambda a: np.packbits(np.asarray(a) > 0, axis=-1)  # noqa: E731
        rd = []
        for j in range(T):                          # robot-only depth (object proxies are added offline from their poses)
            q = {s_: rec.gv[s_][j] for s_ in rec.arms}; g = {s_: float(rec.grip_v[s_][j]) for s_ in rec.grip_v}
            rd.append(R.mesh.splat(rec.G.world(rec.G.placements(q, g)), rec.G.gid, rec.cam, dev=rec.dev)[0].cpu().numpy().astype(np.float16))
        snaps.append({"objects": [{kk: o[kk] for kk in ("table", "arm", "grasp_frame", "holder", "name", "dims", "proxy") if kk in o} for o in rec.objects],
                      "obj_ok": {i: np.asarray(v) for i, v in rec.obj_ok.items()}, "mask0": {o["name"]: rec._fg0.get(o["name"]) for o in rec.objects},
                      "pose": [np.stack([rec.obj_pose(i, j + rec.lag) for j in range(T)]) for i in range(len(rec.objects))],
                      "tcp_grasp": [rec.tcp(o["arm"], o["grasp_frame"]) for o in rec.objects], "cfg": cfg,
                      "masks": {n: pk(rec.masks[n]) for n in list(rec.arms) + [f"obj{i}" for i in range(len(rec.objects))]}, "robot_depth": np.stack(rd),
                      "cam": rec.cam, "z_table": float(rec.z_table), "W": rec.W, "H": rec.H, "lag": rec.lag, "T": T, "arms": list(rec.arms),
                      "F0": rec.F[0].copy(), "Fs": {j: rec.F[j].copy() for j in range(0, T, 10)}})
    return orig_fit(rec, k, obj_ok, cfg, mask0, **kw)


orig_wv = R.Recon.wrist_views; wrist = {}


def wv_hook(self, k, T_est, dims, **kw):
    out = orig_wv(self, k, T_est, dims, **kw); rows = []
    for cam, ob, j, ts in out:                    # robot-only depth in each wrist view (other proxies are added offline)
        q = self.q_at(ts); g = {s_: float(R.interp_rows(self.sp["g" + s_][:, None], np.array([ts]))[0, 0]) for s_ in self.grip_v}
        rd = R.mesh.splat(self.G.world(self.G.placements(q, g)), self.G.gid, cam, dev=self.dev)[0].cpu().numpy().astype(np.float16)
        rows.append((cam, ob, j, ts, rd))
    wrist[k] = rows; return out


R.Recon._after_ref = ref_hook; object_fit.fit = fit_hook; R.Recon.wrist_views = wv_hook
rec = R.Recon(ctx, e, "cuda:0")
snap = snaps[0]; snap["refs"] = refs; snap["wrist"] = wrist; snap["fit_info"] = rec.info.get("object_fit", {})      # final pipeline result (all passes)
pickle.dump(snap, open(outp, "wb")); print("saved; pipeline fit", {n: [round(100 * x, 1) for x in v["dims"]] for n, v in snap["fit_info"].items() if v.get("dims")})
