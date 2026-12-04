"""Review clips (read-only on runs; CPU only): N synthetic episodes per run, each next to its source demo.
Picks N episodes from distinct source demos, spread over shift size (smallest to largest move).
Clip layout: top = source head camera | synthetic head camera; bottom = synthetic left wrist | right wrist.
Usage: review_episodes.py OUT_DIR N LABEL=RUN_DIR [LABEL=RUN_DIR ...]   (RUN_DIR has cfg.yaml + L_export/dataset)
       -> OUT_DIR/<label>_epK.mp4, OUT_DIR/clips.json"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, yaml


def meta(root):
    root = Path(root); info = json.loads((root / "meta/info.json").read_text())
    eps = pd.concat(pd.read_parquet(f) for f in sorted((root / "meta/episodes").glob("*/*.parquet"))).set_index("episode_index")
    return root, info, eps


def frames(ds, e, cam, size):
    root, info, eps = ds; r = eps.loc[e]; k = f"videos/{cam}/"
    p = root / info["video_path"].format(video_key=cam, chunk_index=int(r[k + "chunk_index"]), file_index=int(r[k + "file_index"]))
    t0, t1 = float(r[k + "from_timestamp"]), float(r[k + "to_timestamp"]); w, h = size
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.4f}", "-i", str(p), "-t", f"{t1 - t0:.4f}", "-vf", f"scale={w}:{h}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def label(img, txt):
    cv2.putText(img, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA); return img


def pad(a, n):  # hold the last frame so shorter clips line up with the longest one
    return np.concatenate([a, np.repeat(a[-1:], n - len(a), 0)]) if len(a) < n else a[:n]


def pick(prov, n):
    syn = sorted((p for p in prov if p["synthetic"]), key=lambda p: np.hypot(*p["shift_m"][:2]))
    out, seen = [], set()
    for q in np.linspace(0, len(syn) - 1, n):  # n evenly spaced shift quantiles; nearest episode from a source demo not used yet
        p = min((p for i, p in enumerate(syn) if p["source_real_episode"] not in seen), key=lambda p: abs(syn.index(p) - q))
        out.append(p); seen.add(p["source_real_episode"])
    return sorted(out, key=lambda p: np.hypot(*p["shift_m"][:2]))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); n = int(sys.argv[2]); cj = out / "clips.json"
    labels = [a.split("=", 1)[0] for a in sys.argv[3:]]  # re-running one label replaces only its clips
    clips = [c for c in (json.loads(cj.read_text()) if cj.exists() else []) if c["label"] not in labels]
    for arg in sys.argv[3:]:
        lab, run = arg.split("=", 1); run = Path(run); cfg = yaml.safe_load((run / "cfg.yaml").read_text())
        syn = meta(run / "L_export/dataset"); src = meta(cfg["source"]["root"]); fps = syn[1]["fps"]
        body = cfg["source"]["body_camera"]; wl, wr = cfg["source"]["wrist_cameras"][:2]; S = (320, 240)
        prov = json.loads((syn[0] / "meta/sfa_provenance.json").read_text())["episodes"]
        for p in pick(prov, n):
            e, se = p["export_episode_index"], p["source_real_episode"]; dx, dy = (100 * v for v in p["shift_m"][:2])
            A, B = frames(src, se, body, S), frames(syn, e, body, S); C, D = frames(syn, e, wl, S), frames(syn, e, wr, S)
            T = max(map(len, (A, B, C, D))); A, B, C, D = (pad(x, T).copy() for x in (A, B, C, D))
            f = out / f"{lab}_ep{e}.mp4"
            enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480", "-r", str(fps), "-i", "-",
                                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(f)], stdin=subprocess.PIPE)
            for t in range(T):
                top = np.hstack([label(A[t], f"SOURCE demo {se}"), label(B[t], f"SYNTHETIC ep {e}: moved {dx:+.1f},{dy:+.1f} cm")])
                bot = np.hstack([label(C[t], "synthetic left wrist"), label(D[t], "synthetic right wrist")])
                enc.stdin.write(np.vstack([top, bot]).tobytes())
            enc.stdin.close(); assert enc.wait() == 0, f
            clips.append({"label": lab, "file": f.name, "episode": int(e), "source_episode": int(se), "shift_cm": [round(dx, 1), round(dy, 1)],
                          "frames": int(p["n_frames"]), "source_frames": int(p["source_frames"]), "variation": p["variation"],
                          "task": str(syn[2].loc[e, "tasks"][0])})
            print(lab, e, "from", se, f"{dx:+.1f},{dy:+.1f} cm", T, "frames", flush=True)
    cj.write_text(json.dumps(clips, indent=1)); page(out, clips)


def page(out, clips):  # OUT_DIR/../index.html, videos referenced relatively
    rows = []
    for lab in dict.fromkeys(c["label"] for c in clips):
        cs = [c for c in clips if c["label"] == lab]
        rows.append(f"<h2>{lab}</h2><p class=m>{cs[0]['task']}</p><div class=g>" + "".join(
            f"<figure><video src='{out.name}/{c['file']}' controls loop muted playsinline preload=metadata></video><figcaption><b>ep {c['episode']}</b>"
            f" from source demo {c['source_episode']} · object moved {c['shift_cm'][0]:+.1f}, {c['shift_cm'][1]:+.1f} cm"
            f" · {c['frames']} frames (source {c['source_frames']})</figcaption></figure>" for c in cs) + "</div>")
    (out.parent / "index.html").write_text(f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Episode Review</title><style>
:root{{--bg:#f7f6f2;--fg:#1c1e21;--m:#626872;--line:#dad6cc}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141619;--fg:#e7e5e0;--m:#9ba1a9;--line:#30343a;color-scheme:dark}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px max(16px,env(safe-area-inset-left)) 60px max(16px,env(safe-area-inset-right))}}
.m{{color:var(--m)}}.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,460px),1fr));gap:18px}}
figure{{margin:0}}video{{width:100%;border:1px solid var(--line);border-radius:6px;background:#000}}figcaption{{font-size:13px;color:var(--m)}}
</style><h1>Synthetic episode review</h1>
<p class=m>Current pipeline (R16 rig camera, R17 v3.8 object box fit, select before render), local export only, nothing pushed.
Each clip: top-left = the real source demo, top-right = the synthetic episode (same camera), bottom = the synthetic wrist cameras.
Five episodes per task, spread from the smallest to the largest object move, each from a different source demo.</p>
<p class=m>Things to look at: does the object sit on the table at its new spot; does the gripper close on it; any ghost of the object at its old spot;
holes or smears on the arm; does the wrist view match the head view.</p>
{''.join(rows)}""")


if __name__ == "__main__":
    main()
