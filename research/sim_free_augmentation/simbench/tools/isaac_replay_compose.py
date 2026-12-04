"""Compose isaac_replay_video.py output with the real body-camera video into one MP4 per episode, plus key frames and
a local HTML page. Grid: [real body cam | Isaac overview, recorded joints] / [Isaac close-up, recorded joints | Isaac
close-up, PD replay]; red border = PhysX contact (recorded joints: separation < 0; PD: force > 0); timeline underneath.
Layout "bodycam" (optional 4th arg): [real body cam | Isaac body cam, recorded joints | 50/50 blend] / [Isaac body cam, PD |
close-up, recorded joints | close-up, PD].
Layout "camcompare" (5th arg = second RUN_DIR rendered with another body camera, e.g. the URDF camera):
[real | Isaac, fitted body cam | Isaac, URDF body cam] / [blend real+fitted | blend real+URDF | close-up, recorded joints].
usage (lerobot venv): python -I isaac_replay_compose.py RUN_DIR EPISODES OUT_DIR [bodycam|camcompare RUN_DIR2|synthetic PICKS_JSON]
Layout "synthetic": synthetic episodes (no real video): [Isaac body cam | column close-up | overview], recorded = synthetic state."""
import json, subprocess, sys, tempfile, shutil
from pathlib import Path
import cv2, numpy as np
SB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(SB / "sfagen"))
from sfagen.context import Context  # noqa: E402

RUN, EPS, OUT = Path(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
LAYOUT = sys.argv[4] if len(sys.argv) > 4 else "grid"; RUN2 = Path(sys.argv[5]) if len(sys.argv) > 5 and LAYOUT == "camcompare" else None
PICKS = json.loads(Path(sys.argv[5]).read_text()).get("picks", {}) if LAYOUT == "synthetic" else {}
ctx = Context(SB / "simbench/configs/r10/openarm_pringles_railfix.yaml", RUN / "work"); BODY = ctx.cfg["source"]["body_camera"]
INK, MUTED, RED, BLUE, ORANGE = (29, 36, 51), (91, 100, 117), (211, 51, 51), (47, 94, 168), (192, 99, 26)


def put(img, s, xy, sc=0.5, col=INK, th=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), th + 3, cv2.LINE_AA); cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)


def panel(img, title, sub, hit):
    im = cv2.resize(img, (480, 360)); bar = np.full((44, 480, 3), 255, np.uint8)
    put(bar, title, (8, 18), 0.52, INK, 1); put(bar, sub, (8, 37), 0.45, RED if hit else MUTED, 1)
    im = np.vstack([bar, im]); cv2.rectangle(im, (1, 1), (478, im.shape[0] - 2), RED if hit else (220, 224, 230), 4 if hit else 1); return im


def timeline(M, t, T, W=968):
    Hh = 90; im = np.full((Hh, W, 3), 255, np.uint8); x = lambda i: int(10 + (W - 20) * i / max(T - 1, 1))  # noqa: E731
    put(im, "recorded joints: gap to body (red = inside)", (10, 16), 0.42, MUTED); put(im, "PD replay: contact force", (10, 58), 0.42, MUTED)
    for i, r in enumerate(M["kinematic"]):
        s = r["sep_mm"]; c = RED if s is not None and s < 0 else ((240, 200, 0) if s is not None and s < 10 else (200, 230, 205))
        cv2.line(im, (x(i), 22), (x(i), 40), c, 2)
    for i, r in enumerate(M["pd"]):
        c = RED if r["force_N"] > 0 else (200, 230, 205); cv2.line(im, (x(i), 64), (x(i), 82), c, 2)
    cv2.line(im, (x(t), 18), (x(t), 86), INK, 2); return im


page = []
for E in EPS:
    M = json.loads((RUN / f"ep{E}_metrics.json").read_text())
    V = {f"{m}_{c}": np.load(RUN / f"ep{E}_{m}_{c}.npy", mmap_mode="r") for m in ("kinematic", "pd") for c in ("overview", "closeup", "bodycam") if (RUN / f"ep{E}_{m}_{c}.npy").exists()}
    V2 = np.load(RUN2 / f"ep{E}_kinematic_bodycam.npy", mmap_mode="r") if RUN2 else None
    real = ctx.src.decode(BODY, E) if LAYOUT != "synthetic" else np.zeros((len(M["kinematic"]), 480, 640, 3), np.uint8); T = min(len(real), len(M["kinematic"]), len(M["pd"])); tmp = Path(tempfile.mkdtemp())
    kin = [r["sep_mm"] for r in M["kinematic"][:T]]; pdr = M["pd"][:T]
    worst = int(np.argmin([s if s is not None else 1e9 for s in kin])); pen = [i for i, s in enumerate(kin) if s is not None and s < 0]
    S = dict(episode=E, frames=T, kin_min_sep_mm=min((s for s in kin if s is not None), default=None), kin_penetrating_frames=len(pen),
             kin_first_last=[pen[0], pen[-1]] if pen else None, pd_max_force_N=max(r["force_N"] for r in pdr), pd_force_frames=sum(r["force_N"] > 0 for r in pdr),
             pd_min_sep_mm=min((r["sep_mm"] for r in pdr if r["sep_mm"] is not None), default=None), pd_max_dev_deg=max(r["dev_deg"] for r in pdr), worst_frame=worst)
    for t in range(T):
        k, p = M["kinematic"][t], pdr[t]; kh = k["sep_mm"] is not None and k["sep_mm"] < 0; ph = p["force_N"] > 0
        ks = "no contact shape within reach" if k["sep_mm"] is None else f"gap {k['sep_mm']:+.1f} mm ({k['link']})"
        ps = f"force {p['force_N']:.0f} N, arm off recorded path {p['dev_deg']:.1f} deg" + (f", gap {p['sep_mm']:+.1f} mm" if p["sep_mm"] is not None else "")
        gap = np.full((404, 8, 3), 255, np.uint8)
        if LAYOUT == "synthetic":
            tag = PICKS.get(str(E), {}); lab = f"synthetic: {tag.get('tag', '')}, can at {tag.get('pos_cm', '')} cm"
            top = np.hstack([panel(np.asarray(V["kinematic_bodycam"][t]), f"ISAAC body camera, frame {t}", lab, kh), gap,
                             panel(np.asarray(V["kinematic_closeup"][t]), "ISAAC column close-up", ks, kh), gap,
                             panel(np.asarray(V["kinematic_overview"][t]), "ISAAC overview", ks, kh)])
            fr = np.vstack([top, timeline(M, t, T, top.shape[1])])
        elif LAYOUT == "camcompare":
            fb = np.asarray(V["kinematic_bodycam"][t]); ub = np.asarray(V2[t])
            bl = lambda x: (0.5 * real[t].astype(np.float32) + 0.5 * x).astype(np.uint8)  # noqa: E731
            top = np.hstack([panel(real[t], f"REAL body camera (demo {E}, frame {t})", "recorded joint angles drive both Isaac views", False), gap,
                             panel(fb, "ISAAC, FITTED body camera (current)", "mount fitted to real silhouettes; z 0.831 m", kh), gap,
                             panel(ub, "ISAAC, URDF body camera (your model)", "mount from URDF + RealSense in mesh; z 0.864 m", kh)])
            bot = np.hstack([panel(bl(fb), "blend: real + fitted camera", "", False), gap,
                             panel(bl(ub), "blend: real + URDF camera", "same recorded angles, camera from URDF", False), gap,
                             panel(np.asarray(V["kinematic_closeup"][t]), "ISAAC column close-up: recorded angles", ks, kh)])
            fr = np.vstack([top, np.full((8, top.shape[1], 3), 255, np.uint8), bot, timeline(M, t, T, top.shape[1])])
        elif LAYOUT == "bodycam":
            kb = np.asarray(V["kinematic_bodycam"][t]); blend = (0.5 * real[t].astype(np.float32) + 0.5 * kb).astype(np.uint8)
            top = np.hstack([panel(real[t], f"REAL body camera (demo {E}, frame {t})", "the real arm never touched the body", False), gap,
                             panel(kb, "ISAAC body camera: recorded angles", ks, kh), gap,
                             panel(blend, "50/50 blend: real + Isaac (same camera)", "aligned = sim arm is where the real arm is", False)])
            bot = np.hstack([panel(np.asarray(V["pd_bodycam"][t]), "ISAAC body camera: PD replay", ps, ph), gap,
                             panel(np.asarray(V["kinematic_closeup"][t]), "ISAAC column close-up: recorded angles", ks, kh), gap,
                             panel(np.asarray(V["pd_closeup"][t]), "ISAAC column close-up: PD replay", ps, ph)])
            fr = np.vstack([top, np.full((8, top.shape[1], 3), 255, np.uint8), bot, timeline(M, t, T, top.shape[1])])
        else:
            top = np.hstack([panel(real[t], f"REAL robot, body camera (demo {E}, frame {t})", "the real arm never touched the body", False), gap,
                             panel(np.asarray(V["kinematic_overview"][t]), "ISAAC: joints set to the recorded angles", ks, kh)])
            bot = np.hstack([panel(np.asarray(V["kinematic_closeup"][t]), "ISAAC close-up: recorded angles", ks, kh), gap,
                             panel(np.asarray(V["pd_closeup"][t]), "ISAAC close-up: PD replay of recorded actions", ps, ph)])
            fr = np.vstack([top, np.full((8, 968, 3), 255, np.uint8), bot, timeline(M, t, T)])
        cv2.imwrite(str(tmp / f"{t:04d}.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        if t == worst:
            cv2.imwrite(str(OUT / f"ep{E}_worst_frame.jpg"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", str(tmp / "%04d.png"), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                    str(OUT / f"ep{E}_replay.mp4")], check=True)
    shutil.rmtree(tmp); page.append(S); print(json.dumps(S), flush=True)
(OUT / "summary.json").write_text(json.dumps(dict(collision=M["collision"], usd=M["usd"], views=M["views"], episodes=page), indent=1))
