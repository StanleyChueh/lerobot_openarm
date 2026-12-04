"""R16 report media (read-only on runs): robot outline drawn with the recorded (green), old (red) and new (blue) camera on a
source body frame.  Usage: r16_media.py OUT_DIR NAME CONFIG TRUTH_JSON OLD_CALIB_JSON NEW_CALIB_JSON [FRAME_FRAC]"""
import json, sys
from pathlib import Path
import cv2, numpy as np
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.camera import Camera  # noqa: E402
from sfagen.context import Context  # noqa: E402

out, name, cfg, tj, old, new = Path(sys.argv[1]), *sys.argv[2:7]; out.mkdir(parents=True, exist_ok=True)
ctx = Context(cfg); tj = json.loads(Path(tj).read_text()) if tj != "-" else None   # "-": no recorded camera (real data)
T = Camera({"intrinsics": tj["intrinsics"], "extrinsics": tj}) if tj else None
cam = lambda f: ctx.cam0.perturbed(json.loads(Path(f).read_text())["params7"])  # noqa: E731
cams = ([((40, 200, 60), 5, T)] if T else []) + [((230, 50, 50), 2, cam(old)), ((40, 110, 255), 2, cam(new))]; T = T or cam(new)
e = ctx.episodes()[0]; S, _ = ctx.src.arrays(e); F = ctx.src.decode(ctx.src.body, e)


def seen(k):
    sp = ctx.robot.split(S[k][None]); ctx.robot.fk({a: sp[a][0] for a in ctx.robot.arms})
    uv = np.concatenate([T.project(P)[0] for *_x, P in ctx.robot.link_points()])
    return int(((uv[:, 0] > 0) & (uv[:, 0] < T.W) & (uv[:, 1] > 0) & (uv[:, 1] < T.H)).sum())


k = int(float(sys.argv[7]) * len(S)) if len(sys.argv) > 7 else max(range(0, len(S), max(1, len(S) // 20)), key=seen)
img = (0.75 * F[k] + 0.25 * 255).astype(np.uint8)
sp = ctx.robot.split(S[k][None]); ctx.robot.fk({a: sp[a][0] for a in ctx.robot.arms}, {a: sp["g" + a][0] for a in ctx.robot.arms if "g" + a in sp})
for col, th, c in cams:
    for *_x, P in ctx.robot.link_points():
        uv, z = c.project(P)
        if (z > 0).all():
            cv2.polylines(img, [cv2.convexHull(uv.astype(np.float32)).astype(np.int32)], True, col, th, cv2.LINE_AA)
if img.shape[1] < 640:
    img = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_LINEAR)
cv2.imwrite(str(out / f"cam_{name}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(out / f"cam_{name}.jpg")
