# REP-1019 user review (copied from r66prev/review_clips.py; setup-flagged tasks show every episode): H.264 clips of 3 delivered episodes per task (spread over export groups) + the real source demo of
# the first one, cam_high, real speed. Usage: review_clips.py task... -> review_all/clips/<task>_<g><ep>.mp4, <task>_src<e>.mp4, clips.json
import sys, glob, json, subprocess, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; R = H / "run"; O = H / "review/clips"; O.mkdir(parents=True, exist_ok=True)
FULL = {"click_alarmclock", "grab_roller", "place_can_basket", "place_object_basket"}
idx = json.loads((O / "clips.json").read_text()) if (O / "clips.json").exists() else {}
def cut(src, a, b, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(src), "-an", "-c:v", "libx264",
                    "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
def vpath(root, e):
    k = "videos/observation.images.cam_high/"
    return root / f"videos/observation.images.cam_high/chunk-{int(e[k + 'chunk_index']):03d}/file-{int(e[k + 'file_index']):03d}.mp4", float(e[k + "from_timestamp"]), float(e[k + "to_timestamp"])
for t in sys.argv[1:]:
    eps = []
    for ex in sorted((R / t).glob("*_export")):
        ds = ex / "dataset"; pq = sorted(glob.glob(str(ds / "meta/episodes/*/*.parquet")))
        if not pq: continue
        m = pd.concat([pd.read_parquet(p) for p in pq]); prov = {p["export_episode_index"]: p for p in json.loads((ds / "meta/sfa_provenance.json").read_text())["episodes"]}
        root = Path(json.loads((ds / "meta/sfa_provenance.json").read_text())["config"]["source"]["root"])
        eps += [(ex.name[:-7], ds, root, r, prov[int(r.episode_index)]) for _, r in m.iterrows()]
    pick = eps if t in FULL else [eps[i * len(eps) // 3] for i in range(min(3, len(eps)))] if eps else []
    out = []
    for g, ds, root, r, p in pick:
        v, a, b = vpath(ds, r); f = f"{t}_{g}{int(r.episode_index)}.mp4"; cut(v, a, b, O / f); out.append({"file": f, "ep": f"{g}{int(r.episode_index)}", "sec": round(b - a, 1), "g": g, "src": int(p["source_real_episode"])})
    if pick:
        g, ds, root, r, p = pick[0]; sm = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))])
        se = sm[sm.episode_index == p["source_real_episode"]].iloc[0]; v, a, b = vpath(root, se); f = f"{t}_src{p['source_real_episode']}.mp4"
        cut(v, a, b, O / f); out.append({"file": f, "ep": f"real demo {p['source_real_episode']}", "sec": round(b - a, 1), "real": True})
    idx[t] = out; (O / "clips.json").write_text(json.dumps(idx, indent=1)); print(t, len(out), flush=True)
