"""R15 status page media (read-only on runs): robot outline drawn with the recorded (green), start/--search (red) and
refined (blue) cameras on a source body frame, per task; source | synthetic body-camera clips from R12 exports.
Usage: r15_status_media.py OUT_DIR      (writes OUT_DIR/cam_*.jpg, OUT_DIR/clip_*.mp4, OUT_DIR/media.json)"""
import json, subprocess, sys
from pathlib import Path

import cv2, numpy as np

HERE = Path(__file__).resolve().parent; SB = HERE.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402
from sfagen.data import Source  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
RUNS = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs"
TRUTH = {"aloha": SB / "results/r13/aloha_camera_truth.json", "franka": SB / "results/r13/franka_camera_truth.json"}
COL = {"truth": (40, 200, 60), "start": (230, 50, 50), "refined": (40, 110, 255)}  # RGB


def outline(img, ctx, cam, S, col, th):
    sp = ctx.robot.split(S[None]); ctx.robot.fk({s: sp[s][0] for s in ctx.robot.arms}, {s: sp["g" + s][0] for s in ctx.robot.arms if "g" + s in sp})
    for _n, _s, P in ctx.robot.link_points():
        uv, z = cam.project(P)
        if (z > 0).all() and len(uv) >= 3:
            cv2.polylines(img, [cv2.convexHull(uv.astype(np.float32)).astype(np.int32)], True, col, th, cv2.LINE_AA)


def cam_overlay(name, work):
    cfg = SB / ("configs/r15b" if work.parent.name == "r15b_refine" else "configs/r15") / f"{name}.yaml"
    ctx = Context(str(cfg), str(work)); s = json.loads((RUNS / "r15_refine" / name / "calibration_search.json").read_text())  # R12's --search camera, also for r15b
    start = ctx.cam0.perturbed(s["params7"]) if s.get("adopted", True) else ctx.cam0
    e = ctx.episodes()[0]; S, _ = ctx.src.arrays(e); fr = ctx.src.decode(ctx.src.body, e)
    def seen(k):  # link points of the refined camera inside the image: pick the frame where the arms show most
        sp = ctx.robot.split(S[k][None]); ctx.robot.fk({a: sp[a][0] for a in ctx.robot.arms})
        uv = np.concatenate([ctx.cam.project(P)[0] for *_x, P in ctx.robot.link_points()])
        return int(((uv[:, 0] > 0) & (uv[:, 0] < ctx.cam.W) & (uv[:, 1] > 0) & (uv[:, 1] < ctx.cam.H)).sum())
    k = max(range(0, len(S), max(1, len(S) // 20)), key=seen); img = np.ascontiguousarray(fr[k]); img = (0.75 * img + 0.25 * 255).astype(np.uint8)  # lighten so lines read
    tj = TRUTH.get(name.split("_")[0])
    cams = ([("truth", Camera({"intrinsics": json.loads(tj.read_text())["intrinsics"], "extrinsics": json.loads(tj.read_text())}))] if tj else []) + [("start", start), ("refined", ctx.cam)]
    for lab, c in cams:
        outline(img, ctx, c, S[k], COL[lab], 5 if lab == "truth" else 2)  # truth wide underneath, estimates thin on top
    p = OUT / f"cam_{name}.jpg"; cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return p.name


def clip(task, var, n_eps=1):
    exp = RUNS / "r12_robotwin_same_speed" / task / f"{var}_export" / "dataset"; prov = json.loads((exp / "meta/sfa_provenance.json").read_text())
    src = Source(prov["config"]["source"]); syn = Source({**prov["config"]["source"], "root": str(exp), "wrist_cameras": []})
    cam = src.body; out = []
    for ep in sorted(prov["episodes"], key=lambda q: -np.linalg.norm(q["shift_m"][:2]))[:n_eps]:  # most-moved episode
        a = src.decode(cam, ep["source_real_episode"]); b = syn.decode(cam, ep["export_episode_index"]); n = max(len(a), len(b))
        pad = lambda v: np.concatenate([v, np.repeat(v[-1:], n - len(v), 0)])  # noqa: E731  (hold last frame)
        a, b = pad(a), pad(b)
        for t in range(n):
            fa, fb = cv2.resize(a[t], (320, 240)), cv2.resize(b[t], (320, 240))
            for f, txt in ((fa, f"source demo {ep['source_real_episode']}"), (fb, "synthetic")):
                for c, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):  # outlined so it reads on white sim backgrounds
                    cv2.putText(f, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, th, cv2.LINE_AA)
            out.append(np.hstack([fa, fb]))
        shift = 100 * np.linalg.norm(ep["shift_m"][:2])
    p = OUT / f"clip_{task}.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x240", "-r", str(src.fps), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart", str(p)], input=np.stack(out).tobytes(), check=True)
    return {"file": p.name, "source_episode": ep["source_real_episode"], "len_src": len(src.arrays(ep["source_real_episode"])[0]), "len_syn": len(syn.arrays(ep["export_episode_index"])[0]), "shift_cm": shift, "fps": src.fps}


media = {"cams": {}, "clips": {}}
r15b = {p.name for p in (RUNS / "r15b_refine").iterdir() if (p / "r15_result.json").exists()}
for w in sorted((RUNS / "r15_refine").iterdir()):
    if (w / "r15_result.json").exists():
        work = RUNS / "r15b_refine" / w.name if w.name in r15b else w
        media["cams"][w.name] = cam_overlay(w.name, work); print("cam", w.name, flush=True)
for task, var in (("place_empty_cup", "L"), ("stack_blocks_two", "LL"), ("handover_block", "L")):
    media["clips"][task] = clip(task, var); print("clip", task, flush=True)
(OUT / "media.json").write_text(json.dumps(media, indent=1))

# R12 coverage images (dots on the body camera), re-used from results/r12/distribution/index.html
import base64, re  # noqa: E402
for t, b64 in re.findall(r'<img alt="(\w+) distribution" src="data:image/png;base64,([^"]+)"', (SB / "results/r12/distribution/index.html").read_text()):
    (OUT / f"dots_{t}.png").write_bytes(base64.b64decode(b64)); media.setdefault("dots", {})[t] = f"dots_{t}.png"
(OUT / "media.json").write_text(json.dumps(media, indent=1))
