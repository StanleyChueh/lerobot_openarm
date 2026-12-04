"""Do joint-acceleration spikes follow object jumps? Per rendered example: object (rendered) and TCP steps per frame,
accel peaks, holder windows, IK error, start-of-episode arm offset. Read-only."""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np
SB = Path.home() / "Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/simbench"; SF = SB.parents[0] / "sfagen"
sys.path.insert(0, str(SF)); CFG = SB / "configs/robotwin/r12"
RUN = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/r12_robotwin_same_speed"
from sfagen.context import Context; from sfagen.recon import Recon; from sfagen.checks import Checker
from sfagen.generate import load_candidate; from sfagen.render import candidate_frames_tw; from sfagen.timing import source_time_at
summ = json.loads((SB / "results/r12/speed_rejections/summary.json").read_text()); out = {}
for T, d in summ.items():
    for n, x in enumerate(d["examples"]):
        g, e, key = x["group"], x["source"], x["key"]; tmp = Path(tempfile.mkdtemp()); w = tmp / "w"; w.mkdir()
        shutil.copytree(RUN / T / g / "cache", w / "cache"); (w / "candidates").symlink_to(RUN / T / g / "candidates")
        for f in ("calibration.json", "table_height.json", "lowest_arm.json"): shutil.copy2(RUN / T / g / f, w / f)
        ctx = Context(str(CFG / f"{T}_{g}.yaml"), str(w)); env = Checker(ctx).envelope(ctx.episodes()); rec = Recon(ctx, e, "cuda:0")
        c = load_candidate(ctx, rec, key); r = rec.robot; fps = ctx.src.fps; arm = c["moved_arms"][0]
        k = [o["name"] for o in rec.objects].index(json.loads((RUN / T / g / f"candidates/ep{e}/checks.json").read_text())[key]["object"])
        idx = [i for s in r.arms for i in r.sidx[s]]; a = np.abs(np.diff(c["action"][:, idx], 2, axis=0)) * fps ** 2 / np.maximum(env["accel"], 1e-9)
        obj, tcp, st = [], [], []
        for i, j, q, gg, objs in candidate_frames_tw(rec, c):
            r.fk(q, gg); tcp.append(r.frame(r.tcp[arm])[:3, 3]); obj.append(objs[k][:3, 3]); st.append(float(source_time_at(rec, c, i)))
        obj, tcp = np.array(obj), np.array(tcp); ostep = 1000 * np.linalg.norm(np.diff(obj, axis=0), axis=1); tstep = 1000 * np.linalg.norm(np.diff(tcp, axis=0), axis=1)
        src_tcp = np.array([M[:3, 3] for M in r.tcp_traj(r.split(rec.state), arm)]); src_obj = np.array([rec.obj_pose(k, t)[:3, 3] for t in range(rec.T)])
        src_ostep = 1000 * np.linalg.norm(np.diff(src_obj, axis=0), axis=1)
        hold = [(h, round(float(a0), 1), round(float(b0), 1)) for h, a0, b0 in rec.objects[k]["holder"]]
        ap = np.argsort(a.max(1))[::-1][:4]; op = np.argsort(ostep)[::-1][:4]
        out[f"{T}_{n}"] = dict(key=key, marks=c.get("marks") or json.loads((RUN / T / g / f"candidates/ep{e}/checks.json").read_text())[key]["marks"], holder_source_time=hold,
            accel_peaks=[(int(f), round(float(a.max(1)[f]), 1), round(st[min(f, len(st) - 1)], 1)) for f in ap],
            obj_step_peaks_mm=[(int(f), round(float(ostep[f]), 1), round(st[f], 1)) for f in op], src_obj_step_max_mm=round(float(src_ostep.max()), 1),
            tcp_step_max_mm=round(float(tstep.max()), 1), src_tcp_step_max_mm=round(float(1000 * np.linalg.norm(np.diff(src_tcp, axis=0), axis=1).max()), 1),
            tcp_obj_dist_mm_at_peak_obj_step=round(float(1000 * np.linalg.norm(tcp[op[0]] - obj[op[0]])), 1),
            ik_mm_max=round(float(1000 * c["ik_err"][:, 0].max()), 1), ik_peak_frame=int(c["ik_err"][:, 0].argmax()),
            frame0_tcp_offset_mm=round(float(1000 * np.linalg.norm(tcp[0] - src_tcp[0])), 1), frame0_obj_shift_mm=round(float(1000 * np.linalg.norm(obj[0] - src_obj[0])), 1),
            joint0_diff_rad=round(float(np.abs(c["state"][0, idx] - rec.state[0, idx]).max()), 4))
        print(f"{T}_{n}", json.dumps(out[f"{T}_{n}"]), flush=True); del rec; shutil.rmtree(tmp)
(Path(sys.argv[1])).write_text(json.dumps(out, indent=1))
