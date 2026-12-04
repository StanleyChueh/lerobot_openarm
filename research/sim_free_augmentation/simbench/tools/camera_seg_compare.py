"""Does the camera matter for segmentation? OpenArm Pringles (real_10_v00@cebdee98), the pipeline's own SAM2 arm
segmentation (sfagen.segment.segment_arms, arm_prompt "select", keyframe every 15, links 0-2 excluded; config r16_openarm),
prompted from three body cameras: the user's URDF camera mount only, the Isaac-fitted mount, and the R16 pipeline
calibration. Scored on the hand-clicked R06 gold frames (12 frames, episodes 0/3/5/8): per arm recall, precision, IoU
with the gold mask outside the 'ignore' band. Raw SAM2 output (before the pipeline's mask repair, which also uses the
camera). Lightweight recon object: frames + recorded joints + camera + lag (no plate, objects or box fit).
usage: python -I camera_seg_compare.py OUT_DIR [EPISODES=0,3,5,8]"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pinocchio as pin
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen.segment import segment_arms  # noqa: E402
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); EPS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,3,5,8").split(",")]
RUNS = Path("/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs"); GOLD = SB / "simbench/results/r06/gold"
ctx = Context(SB / "simbench/configs/r16_openarm/openarm_pringles_from_tracks.yaml", OUT / "work"); rc = ctx.cfg["reconstruction"]
b = json.loads((SB / "simbench/results/isaac_replay_video/urdf_camera/urdf_bodycam_pose.json").read_text())
urdf = ctx.cam0.copy(); urdf.t = np.array(b["position_m"]); w, x, y, z = b["quat_wxyz"]; urdf.R = pin.Quaternion(w, x, y, z).toRotationMatrix()
CAMS = {"urdf_only": urdf, "isaac_fitted": ctx.cam0,
        "r16_pipeline": ctx.cam0.perturbed(json.loads((RUNS / "r16_openarm_tracks/openarm_pringles/calibration.json").read_text())["params7"])}
frames = json.loads((GOLD / "frames.json").read_text()); dev = "cuda:0"
R = {"cameras": {k: dict(position_m=c.t.round(4).tolist(), quat_wxyz=pin.Quaternion(c.R).coeffs()[[3, 0, 1, 2]].round(5).tolist()) for k, c in CAMS.items()}, "frames": []}
for e in EPS:
    lag = float(np.load(RUNS / f"r10_railfix_v06/all/cache/recon_ep{e}.npz", allow_pickle=True)["lag"])
    rec = Recon.__new__(Recon); rec.ctx, rec.e, rec.dev, rec.robot = ctx, e, dev, ctx.robot
    ep = ctx.src.load(e, cams=[ctx.src.body]); rec.F = ep.frames[ctx.src.body]; rec.T = len(rec.F); rec.H, rec.W = rec.F.shape[1:3]
    rec.state, rec.action = ep.state, ep.action; rec.sp = rec.robot.split(rec.state); rec.arms = rec.robot.arms; rec.objects = []; rec.lag = lag; rec._video_states()
    gold_here = [k for k, v in frames.items() if k.startswith("openarm_") and v["episode"] == e]
    for cname, cam in CAMS.items():
        rec.cam = cam; f = OUT / f"masks_ep{e}_{cname}.npz"
        if not f.exists():
            sam, meta = segment_arms(rec, dev, rc.get("sam2_keyframe_every", 15), tuple(rc.get("sam2_exclude_links", [])), cut=rc.get("prompt_object_cut", "none"),
                                     objects=False, arm_prompt_kind=rc.get("arm_prompt", "select"))
            np.savez_compressed(f, **{s: sam[s] for s in rec.arms})
        M = np.load(f)
        for g in gold_here:
            t = frames[g]["frame"]; G = np.load(GOLD / f"{g}.npz"); ign = G["ignore"]
            row = dict(gold=g, camera=cname, frame=t)
            for s in rec.arms:
                gm, pm = G[f"arm_{s}"] & ~ign, (M[s][t] > 0) & ~ign
                tp = (gm & pm).sum(); row[s] = dict(recall=round(float(tp / max(gm.sum(), 1)), 3), precision=round(float(tp / max(pm.sum(), 1)), 3),
                                                     iou=round(float(tp / max((gm | pm).sum(), 1)), 3), gold_px=int(gm.sum()), mask_px=int(pm.sum()))
            R["frames"].append(row); print(g, cname, {s: row[s]["iou"] for s in rec.arms}, flush=True)
    for g in gold_here:  # overlay sheet: gold contour (yellow) + each camera's SAM2 masks (blue right, green left)
        t = frames[g]["frame"]; G = np.load(GOLD / f"{g}.npz"); tiles = []
        for cn in CAMS:
            Mc = np.load(OUT / f"masks_ep{e}_{cn}.npz"); im = rec.F[t].astype(np.float32).copy()
            for s_, col in (("R", (47, 94, 168)), ("L", (47, 158, 68))):
                m = Mc[s_][t] > 0; im[m] = 0.45 * im[m] + 0.55 * np.array(col)
            im = im.astype(np.uint8)
            for s_ in rec.arms:
                cs, _ = cv2.findContours(G[f"arm_{s_}"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (255, 230, 0), 2, cv2.LINE_AA)
            bar = np.full((30, rec.W, 3), 255, np.uint8); cv2.putText(bar, f"{g} | camera: {cn}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (29, 36, 51), 2, cv2.LINE_AA)
            tiles.append(np.vstack([bar, im]))
        (OUT / "sheets").mkdir(exist_ok=True); cv2.imwrite(str(OUT / "sheets" / f"{g}.jpg"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
json.dump(R, open(OUT / "camera_seg_compare.json", "w"), indent=1)
