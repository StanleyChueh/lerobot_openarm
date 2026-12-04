"""Current sfagen pipeline in the SAME style as the v01 paper figure
(lerobot_openarm: research/sim_free_augmentation/sfagen_visual_guide/scripts/make_paper_flowchart.py; layout, colours and
sizes copied). CPU only: figure composition + FK of saved trajectories; nothing is planned, rendered or trained.
Case: RoboTwin Aloha handover_block, source demo 1 -> R12 export episode 15 (block moved 12.5 cm, 276 -> 359 frames).
Outputs current_pipeline.{svg,pdf,png}, current_pipeline_PROVENANCE.json."""
import hashlib, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

H = Path(__file__).resolve().parent; RES = H.parent; WT = H.parents[4]
sys.path.insert(0, str(H.parents[2] / "sfagen"))
INK, BLUE, TEAL, ORANGE = "#24364a", "#3465ae", "#187e75", "#c66435"
RUN = WT / "artifacts/simbench_runs/r12_robotwin_same_speed/handover_block/L_export"
SRC_EP, EXP_EP, CAND = 1, 15, "ep1/block_target_084.npz"
INPUTS = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rec(p):
    p = Path(p); INPUTS[str(p)] = sha(p); return p


def frame(root, ep, idx, key):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/x", root=root, episodes=[ep])
    x = ds[int(idx)][key]
    return (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def main():
    prov = json.loads(rec(RUN / "dataset/meta/sfa_provenance.json").read_text()); cfg = prov["config"]
    e = next(x for x in prov["episodes"] if x["export_episode_index"] == EXP_EP)
    assert e["source_real_episode"] == SRC_EP and e["variation"] == Path(CAND).stem, e["variation"]
    c = np.load(rec(RUN / "candidates" / CAND)); tau = c["tau"]
    from sfagen.robot import Robot
    rob = Robot(cfg["robot"], Path(cfg["robot"]["urdf"]).parent)
    import pandas as pd
    src_root = Path(cfg["source"]["root"]); df = pd.concat(pd.read_parquet(rec(p)) for p in sorted((src_root / "data").rglob("*.parquet")))
    S = np.stack(df[df.episode_index == SRC_EP].sort_values("frame_index")["observation.state"].to_numpy())
    paths = {s: (rob.tcp_from_state(S, s)[:, :3, 3], rob.tcp_from_state(c["state"], s)[:, :3, 3]) for s in rob.arms}
    n = int(np.argmin(np.abs(tau - 150)))                                 # output frame showing source moment ~150
    src = frame(src_root, SRC_EP, round(tau[n]), "observation.images.cam_high")
    first = int(sum(x["n_frames"] for x in prov["episodes"] if x["export_episode_index"] < EXP_EP))
    body = frame(RUN / "dataset", EXP_EP, n, "observation.images.cam_high")
    lw = frame(RUN / "dataset", EXP_EP, n, "observation.images.cam_left_wrist"); rw = frame(RUN / "dataset", EXP_EP, n, "observation.images.cam_right_wrist")
    masks = np.asarray(Image.open(rec(RES / "r06/gold_H_handover.jpg")).convert("RGB").crop((0, 480, 640, 960)))
    render = np.asarray(Image.open(rec(RES / "r16/media/bench_frames.jpg")).convert("RGB").crop((640, 504, 1280, 960)))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "text.color": INK, "svg.fonttype": "none",
                         "svg.hashsalt": "sfagen-current-flowchart", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 3.35), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    fig.text(.5, .975, "RGB + joint state/actions   ·   robot URDF, camera intrinsics and task specification", ha="center", va="top", fontsize=7.4)
    starts = [.012, .212, .412, .612, .812]; width = .176
    titles = ["Recorded\ndemonstrations", "Scene\nreconstruction", "Trajectory\nadaptation", "Pixel-based\nrendering", "Aligned\ndataset"]
    desc = ["Multi-camera RGB\nJoint states + actions\nAny URDF robot",
            "Camera from tracks + joints\nSAM2 arm + object masks\nObject proxy + clean plate",
            "3 cm grid, object shift\nGrasp IK + joint blend\nSame speed, longer",
            "3-D warp of real pixels\nView borrowing + arm\ncolour bank, hole fill",
            "Edited states + actions\nLeRobot v3.0, even coverage"]
    colors = [BLUE, TEAL, ORANGE, TEAL, BLUE]
    for i, (x, title, text, color) in enumerate(zip(starts, titles, desc, colors)):
        ax.add_patch(FancyBboxPatch((x, .325), width, .585, boxstyle="round,pad=0.004,rounding_size=0.007", facecolor="white", edgecolor="#cad3d8", lw=.7))
        ax.plot([x + .008, x + width - .008], [.90, .90], color=color, lw=2)
        fig.text(x + .012, .865, f"({chr(97 + i)})", fontsize=7.3, weight="bold", color=color)
        fig.text(x + width / 2, .85, title, ha="center", va="top", fontsize=8, weight="bold", linespacing=1.1)
        fig.text(x + width / 2, .462, text, ha="center", va="top", fontsize=6.1, linespacing=1.35)
        if i != 2 and i < 4:
            ax.add_patch(FancyArrowPatch((x + width + .003, .652), (starts[i + 1] - .006, .652), arrowstyle="-|>", mutation_scale=9, color=INK, lw=.9))
    image_y, image_h = .518, .235
    for i, im in ((0, src), (1, masks), (3, render)):
        a = fig.add_axes([starts[i] + .008, image_y, width - .016, image_h]); a.imshow(im); a.set_axis_off()

    tcp = fig.add_axes([starts[2] + .03, image_y + .03, width - .05, image_h - .03])
    for s, (real, edited) in paths.items():
        tcp.plot(real[:, 0] * 100, real[:, 1] * 100, color="#9aa2aa", lw=1.3, zorder=1)
        tcp.plot(edited[:, 0] * 100, edited[:, 1] * 100, color=ORANGE if s == "L" else BLUE, lw=.85)
    tcp.tick_params(labelsize=4.6, length=2, pad=1); tcp.spines[["top", "right"]].set_visible(False); tcp.spines[["bottom", "left"]].set_linewidth(.5)
    tcp.set_xlabel("x (cm)", fontsize=5, labelpad=0); tcp.set_ylabel("y (cm)", fontsize=5, labelpad=0)
    tcp.legend(handles=[Line2D([], [], color="#9aa2aa", lw=1.3), Line2D([], [], color=ORANGE, lw=.85)], labels=["Source", "Edited"],
               loc="best", fontsize=4.3, frameon=False, handlelength=.9, borderpad=.2, labelspacing=.1)

    for im, b in ((body, [starts[4] + .032, .604, width - .064, .143]), (lw, [starts[4] + .008, .515, .077, .082]), (rw, [starts[4] + .091, .515, .077, .082])):
        a = fig.add_axes(b); a.imshow(im); a.set_axis_off()
    fig.text(starts[4] + width / 2, .369, "Body: warped RGB\nWrists: copied + flags", ha="center", va="center", fontsize=6.1, linespacing=1.25, color=BLUE)

    ax.add_patch(FancyBboxPatch((.414, .183), .372, .094, boxstyle="round,pad=0.007,rounding_size=0.008", facecolor="#eff6f2", edgecolor="#789c91", lw=.7))
    fig.text(.600, .253, "GATES  →  EVEN SELECTION", ha="center", va="center", fontsize=6.8, weight="bold", color=TEAL)
    fig.text(.600, .221, "IK · speed / accel · swept-collision certificate · visibility", ha="center", va="center", fontsize=5.6)
    fig.text(.600, .195, "then Q = 2 per 3 cm cell, chosen before rendering", ha="center", va="center", fontsize=5.6)
    ax.add_patch(FancyArrowPatch((.500, .321), (.500, .284), arrowstyle="-|>", mutation_scale=8, color=INK, lw=.9))
    ax.add_patch(FancyArrowPatch((.700, .284), (.700, .321), arrowstyle="-|>", mutation_scale=8, color=INK, lw=.9))
    fig.text(.714, .298, "pass", fontsize=5.5, va="center", color=TEAL)
    fig.text(.406, .150, "Failed edits are rejected; only selected edits are rendered.", fontsize=5.8, color="#7a4330")
    ax.add_patch(FancyBboxPatch((.813, .181), .174, .094, boxstyle="round,pad=0.006,rounding_size=0.006", facecolor="white", edgecolor="#9aa6af", lw=.7, linestyle=(0, (3, 2))))
    fig.text(.900, .230, "Optional wrist rendering\nSeparate gate / ablation", ha="center", va="center", fontsize=6.1, linespacing=1.3)
    ax.plot([.900, .900], [.282, .320], color="#9aa6af", lw=.7, linestyle=(0, (3, 2)))
    fig.text(.5, .078, "No physics-generated demonstrations or generative video model in the shared pipeline.", ha="center", va="center", fontsize=6.5)
    fig.text(.5, .038, "Kinematic checks do not establish hardware safety or physical contact / force validity.", ha="center", va="center", fontsize=6.1, color="#616971")
    for ext in ("svg", "pdf", "png"):
        fig.savefig(H / f"current_pipeline.{ext}", dpi=600, facecolor="white")
    plt.close(fig)
    (H / "current_pipeline_PROVENANCE.json").write_text(json.dumps({
        "case": f"RoboTwin Aloha handover_block, source ep {SRC_EP} -> R12 export ep {EXP_EP} ({e['variation']}, shift {np.linalg.norm(e['shift_m']) * 100:.1f} cm, {e['source_frames']} -> {e['n_frames']} frames)",
        "thumbnails": {"a": f"source ep {SRC_EP} frame {round(tau[n])}", "b": "R06 masks (results/r06/gold_H_handover.jpg)",
                       "c": "TCP x-y, source state vs saved candidate state (CPU FK)", "d": "R16 renderer, refined camera + colour bank (r16/media/bench_frames.jpg, pose-transfer benchmark frame)",
                       "e": f"R12 export ep {EXP_EP} frame {n} (body + both wrists); R12 data used the image-fitted camera, regeneration with R16 pending"},
        "inputs": INPUTS, "outputs": {p.name: sha(p) for p in H.glob("current_pipeline.*")}}, indent=1))
    print("frame", n, "source", round(tau[n]))


if __name__ == "__main__":
    main()
