"""R16 showcase media (read-only on runs; CPU only): before/after evidence for the three R16 fixes.
  outline_*.mp4  whole source episode with the robot outline drawn by each camera (recorded = green, old = red, new = blue)
  grid_cameras.jpg  one frame per task (7 Aloha + 5 Franka): old pipeline camera vs rig camera
  tracks_franka.mp4  KLT point tracks on Franka place_empty_cup + the camera solved from them (R16 --tracks)
  render_before_after.mp4  R12 pipeline (old camera, no texture bank) vs R16 (refined camera + texture bank), handover ep 9
  holes.jpg  worst-miss frames of the R16 render (remaining gripper holes)
Usage: r16_showcase_media.py OUT_DIR   -> OUT_DIR/*, OUT_DIR/media.json"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402
from sfagen.track_calib import tracks  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
RUNS = Path.home() / "Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs"; CF = SB / "configs"
TRUTH = {"aloha": SB / "results/r13/aloha_camera_truth.json", "franka": SB / "results/r13/franka_camera_truth.json"}
RIG = {"aloha": RUNS / "r16_rig_refine/calibration.json", "franka": RUNS / "r16_rig_franka/refine/calibration.json"}
GREEN, RED, BLUE, ORANGE = (40, 200, 60), (230, 50, 50), (40, 110, 255), (240, 150, 20)
ALOHA = ["handover_block", "move_can_pot", "pick_dual_bottles", "place_container_plate", "place_empty_cup", "stack_blocks_three", "stack_blocks_two"]
FRANKA = ["place_empty_cup", "move_can_pot", "place_container_plate", "stack_blocks_two", "stack_blocks_three"]
media = {}


def truth(rig):
    tj = json.loads(TRUTH[rig].read_text()); return Camera({"intrinsics": tj["intrinsics"], "extrinsics": tj})


def calib_cam(ctx, f):
    d = json.loads(Path(f).read_text()); return ctx.cam0.perturbed(d["params7"]) if d.get("adopted", True) else ctx.cam0


def err(cam, T):  # same metric as r16_rig_refine.py: median reprojection of a table-height grid vs the recorded camera
    g = np.stack(np.meshgrid(np.linspace(0.45, 0.95, 11), np.linspace(-0.35, 0.35, 15), np.linspace(0.74, 0.90, 3)), -1).reshape(-1, 3)
    ut, _ = T.project(g); vis = (ut[:, 0] >= 0) & (ut[:, 0] < T.W) & (ut[:, 1] >= 0) & (ut[:, 1] < T.H); u, _ = cam.project(g)
    return float(np.median(np.linalg.norm(u - ut, axis=1)[vis]))


def config(rig, t):
    if rig == "aloha":
        return CF / f"r15/aloha_{t}.yaml"
    return CF / ("r15/franka_place_empty_cup.yaml" if t == "place_empty_cup" else f"r16_rule/franka_{t}.yaml")


def old_calib(rig, t):  # the R12 rule: the task's own --search camera
    n = f"{rig}_{t}"; p = RUNS / "r15_refine" / n / "calibration_search.json"
    return p if p.exists() else RUNS / "r16_rule" / n / "calibration_search.json"


def draw(img, ctx, cam, s, col, th, k=1.0):  # k: image was resized by k after the camera's resolution
    sp = ctx.robot.split(s[None]); ctx.robot.fk({a: sp[a][0] for a in ctx.robot.arms}, {a: sp["g" + a][0] for a in ctx.robot.arms if "g" + a in sp})
    for *_x, P in ctx.robot.link_points():
        uv, z = cam.project(P)
        if (z > 0).all() and len(uv) >= 3:
            cv2.polylines(img, [cv2.convexHull((uv * k).astype(np.float32)).astype(np.int32)], True, col, th, cv2.LINE_AA)


def label(img, txt, xy, col=(255, 255, 255), s=0.5):
    for c, th in (((0, 0, 0), 3), (col, 1)):
        cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, s, c, th, cv2.LINE_AA)


def legend(img, items):
    x = 8
    for txt, col in items:
        cv2.rectangle(img, (x, img.shape[0] - 22), (x + 14, img.shape[0] - 8), col, -1); label(img, txt, (x + 19, img.shape[0] - 10), s=0.45)
        x += 26 + 8 * len(txt)


def scale(img, w=640):
    return cv2.resize(img, (w, int(round(w * img.shape[0] / img.shape[1] / 2)) * 2), interpolation=cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_LINEAR)


def mp4(frames, path, fps):
    h, w = frames[0].shape[:2]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "27", "-movflags", "+faststart", str(path)], input=np.stack(frames).tobytes(), check=True)
    return path.name


def lighten(f):
    return (0.72 * f + 0.28 * 255).astype(np.uint8)


def outline_video(name, ctx, cams, title, ep=0):
    """cams: [(legend text, colour, Camera, thickness)] drawn on every frame of one source episode."""
    S, _ = ctx.src.arrays(ep); F = ctx.src.decode(ctx.src.body, ep); out = []
    for k in range(len(S)):
        big = np.ascontiguousarray(scale(lighten(F[k]))); sx = big.shape[1] / F.shape[2]
        for _t, col, cam, th in cams:
            draw(big, ctx, cam, S[k], col, th, sx)
        label(big, f"{title}   frame {k}/{len(S) - 1}", (8, 20)); legend(big, [(t, c) for t, c, *_ in cams]); out.append(big)
    media[name] = {"file": mp4(out, OUT / f"{name}.mp4", ctx.src.fps), "frames": len(S), "fps": ctx.src.fps, "episode": ep}
    print("video", name, flush=True)


# ---- 1. outline videos: Aloha move_can_pot, Franka move_can_pot, OpenArm (no recorded camera)
for rig, t in (("aloha", "move_can_pot"), ("franka", "move_can_pot")):
    ctx = Context(str(config(rig, t))); T = truth(rig); old = calib_cam(ctx, old_calib(rig, t)); new = ctx.cam0.perturbed(json.loads(RIG[rig].read_text())["params7"])
    cams = [("recorded camera", GREEN, T, 4), (f"old: own --search {err(old, T):.0f} px", RED, old, 2), (f"R16 rig camera {err(new, T):.1f} px", BLUE, new, 2)]
    if rig == "franka":
        rule = calib_cam(ctx, RUNS / "r16_rule/franka_move_can_pot/calibration.json")
        cams.insert(2, (f"R16 per-task rule {err(rule, T):.0f} px", ORANGE, rule, 2))
    outline_video(f"outline_{rig}_{t}", ctx, cams, f"{rig} {t.replace('_', ' ')}"); del ctx
ctx = Context(str(CF / "r15/openarm_pringles.yaml"))
outline_video("outline_openarm_pringles", ctx, [("R15 refined camera", RED, calib_cam(ctx, RUNS / "r15_refine/openarm_pringles/calibration.json"), 2),
                                                ("R16 tracks camera", BLUE, calib_cam(ctx, RUNS / "r16_openarm_tracks/openarm_pringles/calibration.json"), 2)], "OpenArm real pringles (no recorded camera)")
del ctx

# ---- 2. one frame per task, old vs rig camera
tiles, rows = [], []
for rig, ts in (("aloha", ALOHA), ("franka", FRANKA)):
    T = truth(rig)
    for t in ts:
        ctx = Context(str(config(rig, t))); old = calib_cam(ctx, old_calib(rig, t)); new = ctx.cam0.perturbed(json.loads(RIG[rig].read_text())["params7"])
        S, _ = ctx.src.arrays(0); F = ctx.src.decode(ctx.src.body, 0)

        def seen(k):
            sp = ctx.robot.split(S[k][None]); ctx.robot.fk({a: sp[a][0] for a in ctx.robot.arms})
            uv = np.concatenate([T.project(P)[0] for *_x, P in ctx.robot.link_points()])
            return int(((uv[:, 0] > 0) & (uv[:, 0] < T.W) & (uv[:, 1] > 0) & (uv[:, 1] < T.H)).sum())
        k = max(range(0, len(S), max(1, len(S) // 20)), key=seen); img = np.ascontiguousarray(lighten(F[k]))
        for col, cam, th in ((GREEN, T, 4), (RED, old, 1), (BLUE, new, 1)):
            draw(img, ctx, cam, S[k], col, th)
        img = scale(img, 320); eo, en = err(old, T), err(new, T)
        label(img, f"{rig} {t.replace('_', ' ')}", (6, 16), s=0.42); label(img, f"old {eo:.0f} px", (6, img.shape[0] - 24), RED, 0.42)
        label(img, f"rig {en:.1f} px", (6, img.shape[0] - 8), BLUE, 0.42); tiles.append(img)
        rows.append({"rig": rig, "task": t, "old_px": eo, "rig_px": en, "old_rot_deg": float(np.degrees(Rot.from_matrix(old.R.T @ T.R).magnitude()))}); del ctx
        print("tile", rig, t, flush=True)
h = max(x.shape[0] for x in tiles); tiles = [np.pad(x, ((0, h - x.shape[0]), (0, 0), (0, 0)), constant_values=255) for x in tiles]
tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 4)
grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
cv2.imwrite(str(OUT / "grid_cameras.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 84]); media["grid"] = {"file": "grid_cameras.jpg", "rows": rows}

# ---- 3. tracks video: Franka place_empty_cup episode 0
ctx = Context(str(config("franka", "place_empty_cup"))); T = truth("franka")
S, _ = ctx.src.arrays(0); F = ctx.src.decode(ctx.src.body, 0); tr = tracks(F); tc = calib_cam(ctx, RUNS / "r16_tracks/franka_place_empty_cup/calibration_tracks.json")
old = calib_cam(ctx, old_calib("franka", "place_empty_cup")); vis, out = [], []
for k in range(len(S)):
    sp = ctx.robot.split(S[k][None]); ctx.robot.fk({a: sp[a][0] for a in ctx.robot.arms})
    uv = np.concatenate([T.project(P)[0] for *_x, P in ctx.robot.link_points()]); vis.append(float(((uv[:, 0] > 0) & (uv[:, 0] < T.W) & (uv[:, 1] > 0) & (uv[:, 1] < T.H)).mean()))
    img = np.ascontiguousarray(scale(lighten(F[k]))); s = img.shape[1] / F.shape[2]
    for col, cam, th in ((GREEN, T, 4), (RED, old, 2), (BLUE, tc, 2)):
        draw(img, ctx, cam, S[k], col, th, s)
    for fr, p in tr:
        j = np.searchsorted(fr, k)
        if j < len(fr) and fr[j] == k:
            q = (p[max(0, j - 8):j + 1] * s).astype(np.int32); cv2.polylines(img, [q], False, (255, 220, 0), 1, cv2.LINE_AA); cv2.circle(img, tuple(q[-1]), 2, (255, 220, 0), -1)
    label(img, f"Franka place empty cup  frame {k}  arm points in view {100 * vis[-1]:.0f}%", (8, 20))
    legend(img, [("recorded", GREEN), (f"old search {err(old, T):.0f} px", RED), (f"tracks camera {err(tc, T):.1f} px", BLUE), ("KLT point tracks", (255, 220, 0))]); out.append(img)
media["tracks"] = {"file": mp4(out, OUT / "tracks_franka.mp4", ctx.src.fps), "n_tracks": len(tr), "arm_in_view_frac": vis, "fps": ctx.src.fps}
print("tracks video", len(tr), flush=True); del ctx

# ---- 4. rendered synthetic episode: R12 pipeline vs R16, handover ep 9
TX = RUNS / "r16_texture"
ctx = Context(str(TX / "handover_ep9/cfg_tex0.yaml")); F = ctx.src.decode(ctx.src.body, 9)
runs = [("R12 pipeline: old camera (35 px), no texture bank", TX / "handover_ep9/work_tex0/body/9_block_target_099"),
        ("R16: refined camera (1.0 px) + texture bank", TX / "handover_ep9_refcam/check/work_tex1/body/9_block_target_029")]
rowsv, stats = [], {}
for lab, b in runs:
    A = np.load(f"{b}.npy", mmap_mode="r"); info = json.loads(Path(f"{b}.json").read_text()); fr = []
    miss = np.array([f.get("miss_px", 0) / max(1, f.get("tmask_px", 0)) for f in info]); stats[lab] = {"frames": len(info), "miss_mean": float(miss.mean())}
    for k, f in enumerate(info):
        a, s = scale(np.ascontiguousarray(F[f["source_frame"]]), 320), scale(np.ascontiguousarray(A[k]), 320)
        label(a, f"source demo 9, frame {f['source_frame']}", (6, 16), s=0.42); label(s, "synthetic", (6, 16), s=0.42)
        fr.append(np.hstack([a, s]))
    rowsv.append((lab, fr))
n = max(len(f) for _l, f in rowsv); V = []
for k in range(n):
    parts = []
    for lab, fr in rowsv:
        x = fr[min(k, len(fr) - 1)].copy(); bar = np.full((22, x.shape[1], 3), 245, np.uint8); cv2.putText(bar, lab, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
        parts += [bar, x]
    V.append(np.vstack(parts))
media["render"] = {"file": mp4(V, OUT / "render_before_after.mp4", 30), "stats": stats}

# ---- 5. remaining holes: the 3 worst-miss frames of the R16 render
b = runs[1][1]; A = np.load(f"{b}.npy", mmap_mode="r"); info = json.loads(Path(f"{b}.json").read_text())
miss = np.array([f.get("miss_px", 0) / max(1, f.get("tmask_px", 0)) for f in info]); ks = []
for k in np.argsort(-miss):
    if all(abs(k - j) > 15 for j in ks):
        ks.append(int(k))
    if len(ks) == 3:
        break
H = []
for k in sorted(ks):
    a, s = scale(np.ascontiguousarray(F[info[k]["source_frame"]]), 400), scale(np.ascontiguousarray(A[k]), 400)
    label(a, f"source f{info[k]['source_frame']}", (6, 18)); label(s, f"R16 synthetic f{k}: {100 * miss[k]:.0f}% of arm missing", (6, 18)); H.append(np.hstack([a, s]))
cv2.imwrite(str(OUT / "holes.jpg"), cv2.cvtColor(np.vstack(H), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
media["holes"] = {"file": "holes.jpg", "frames": ks, "miss": [float(miss[k]) for k in ks]}
(OUT / "media.json").write_text(json.dumps(media, indent=1)); print("done", flush=True)
