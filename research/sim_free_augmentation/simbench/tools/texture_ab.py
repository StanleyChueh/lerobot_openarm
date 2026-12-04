"""Texture bank off vs on, same rendered episodes (CPU, read-only on runs). Rendered head-camera frames (L/body/*.npy) of
pub_r17 (off) and pub_r17t (on) are compared frame by frame; only arm pixels the warp could not fill should differ.
  changed_px   pixels differing by > 30 (max channel) between off and on, per frame
  light_px     near-white pixels (all channels > 225) inside the changed region: in the off render these are the bright
               'holes' left on the dark gripper; the texture bank should replace them with arm colour
Writes OUT/texture_ab.json, OUT/ab_<ep>.jpg (off | on | change map at the frames with most change), OUT/ab_<ep>.mp4.
Usage: texture_ab.py OUT_DIR [N_EPISODES]"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
RUNS = Path(__file__).resolve().parents[4] / "artifacts/simbench_runs"
OFF, ON = RUNS / "pub_r17_aloha_handover_n100/L/body", RUNS / "pub_r17t_aloha_handover_n100/L/body"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); NE = int(sys.argv[2]) if len(sys.argv) > 2 else 999
eps = sorted(p.stem for p in ON.glob("*.fingerprint") if (OFF / f"{p.stem}.npy").exists())[:NE]; res = []  # fingerprint = render finished


def lab(img, t):
    cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA); return img


for k, e in enumerate(eps):
    a, b = np.load(OFF / f"{e}.npy", mmap_mode="r"), np.load(ON / f"{e}.npy", mmap_mode="r")
    ch, lt_off, lt_on = [], [], []
    for t in range(len(a)):
        d = np.abs(a[t].astype(np.int16) - b[t].astype(np.int16)).max(2) > 30
        ch.append(int(d.sum())); lt_off.append(int((d & (a[t] > 225).all(2)).sum())); lt_on.append(int((d & (b[t] > 225).all(2)).sum()))
    ch = np.array(ch); res.append({"episode": e, "frames": len(a), "frames_changed": int((ch > 50).sum()), "changed_px_median_on_changed_frames": float(np.median(ch[ch > 50])) if (ch > 50).any() else 0.0,
                                   "changed_px_max": int(ch.max()), "light_px_off": int(sum(lt_off)), "light_px_on": int(sum(lt_on))})
    if k < 4:  # pictures for the first four episodes: the 3 frames with most change
        ts = sorted(np.argsort(ch)[-3:]); rows = []
        for t in ts:
            d = (np.abs(a[t].astype(np.int16) - b[t].astype(np.int16)).max(2) > 30)
            heat = (b[t] * .35).astype(np.uint8); heat[d] = (255, 60, 200)
            rows.append(np.hstack([lab(a[t].copy(), f"texture OFF f{t}"), lab(b[t].copy(), "texture ON"), lab(heat, f"changed {int(d.sum())} px")]))
        cv2.imwrite(str(OUT / f"ab_{e}.jpg"), cv2.cvtColor(cv2.resize(np.vstack(rows), None, fx=.5, fy=.5), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x240", "-r", "30", "-i", "-", "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(OUT / f"ab_{e}.mp4")], stdin=subprocess.PIPE)
        for t in range(len(a)):
            enc.stdin.write(np.hstack([lab(cv2.resize(np.ascontiguousarray(a[t]), (320, 240)), "OFF"), lab(cv2.resize(np.ascontiguousarray(b[t]), (320, 240)), "ON")]).tobytes())
        enc.stdin.close(); assert enc.wait() == 0
    print(res[-1], flush=True)
lo, ln = sum(r["light_px_off"] for r in res), sum(r["light_px_on"] for r in res)
summary = {"episodes": len(res), "frames_changed_fraction": round(sum(r["frames_changed"] for r in res) / sum(r["frames"] for r in res), 3),
           "changed_px_median_on_changed_frames": float(np.median([r["changed_px_median_on_changed_frames"] for r in res])),
           "light_px_in_changed_region_off_vs_on": [lo, ln], "light_px_reduction": round(1 - ln / max(lo, 1), 3)}
(OUT / "texture_ab.json").write_text(json.dumps({"summary": summary, "episodes": res}, indent=1)); print(summary)
