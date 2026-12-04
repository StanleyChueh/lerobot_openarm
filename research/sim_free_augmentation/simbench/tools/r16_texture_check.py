"""R16 texture bank check: render one candidate with render.robot_texture off / on (scratch work dirs, run dir untouched),
report the distortion diagnostics and write a source | off | on video.
Usage: r16_texture_check.py CONFIG GROUP_WORK_DIR EPISODE KEY OUT_DIR"""
import json, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, yaml
SB = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(SB.parent / "sfagen"))
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen import render_stage  # noqa: E402
from sfagen.distortion import frame_scores, score_file  # noqa: E402

cfg_in, src, e, key, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True); res = {}
for tex in (False, True):
    w = out / f"work_tex{int(tex)}"; shutil.rmtree(w, ignore_errors=True); (w / "candidates").mkdir(parents=True)
    shutil.copytree(src / "cache", w / "cache"); shutil.copytree(src / f"candidates/ep{e}", w / f"candidates/ep{e}")
    for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
        shutil.copy2(src / f, w / f)
    c = yaml.safe_load(cfg_in.read_text()); c["work_dir"] = str(w); c.setdefault("render", {})["robot_texture"] = tex
    cfg = out / f"cfg_tex{int(tex)}.yaml"; cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    ctx = Context(str(cfg)); rec = Recon(ctx, e, "cuda:0"); t0 = time.time()
    render_stage.run_episode(ctx, rec, "cuda:0", keys=[key]); dt = time.time() - t0
    info = json.loads((w / f"body/{e}_{key}.json").read_text()); fs = frame_scores(info)
    tm = np.array([f.get("tmask_px", 0) for f in info]); miss = np.array([f.get("miss_px", 0) for f in info])
    res[f"tex{int(tex)}"] = {"render_s": dt, "score_p95": score_file(w / f"body/{e}_{key}.json"), "miss_frac_all_frames": float(miss.sum() / max(1, tm.sum())),
                            "frames_miss_gt_25pct": int(((miss / np.maximum(tm, 1)) > 0.25).sum()), "frames": len(info),
                            "robot_atlas_px": int(sum(f.get("robot_atlas_px", 0) for f in info))}
    print(json.dumps(res[f"tex{int(tex)}"]), flush=True)
    if not tex:
        F0 = rec.F
(out / "texture_check.json").write_text(json.dumps(res, indent=1))
a = np.load(out / f"work_tex0/body/{e}_{key}.npy"); b = np.load(out / f"work_tex1/body/{e}_{key}.npy")
info = json.loads((out / f"work_tex0/body/{e}_{key}.json").read_text()); s = np.stack([F0[f["source_frame"]] for f in info])
V = np.concatenate([s, a, b], 2); h, w_ = V.shape[1:3]
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_}x{h}", "-r", "30", "-i", "-", "-vf", "scale=960:-2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(out / "source_off_on.mp4")], input=V.tobytes(), check=True)
