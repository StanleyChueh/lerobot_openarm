"""Crop existing R01-R16 result images into stage thumbnails (media/*.jpg). Read-only on the sources; nothing is re-run."""
import json, hashlib
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parent.parent; OUT = Path(__file__).resolve().parent / "media"
# name: (source image, crop box (l, t, r, b) or None, what it shows)
CROPS = {
    "demo":     ("r02/cup_L_compare_frames.jpg", (640, 26, 960, 266), "source demo frame (RoboTwin Aloha place_empty_cup ep3, f63)"),
    "camera":   ("r16/media/cam_aloha_move_can_pot.jpg", (0, 0, 640, 480), "robot outline: green recorded, red old --search, blue R16 rig camera"),
    "masks":    ("r06/gold_H_handover.jpg", (0, 480, 640, 960), "R06 SAM2 arm (blue) + object (orange) masks, handover"),
    "object":   ("r15/status_media/box_r14.jpg", (0, 0, 320, 240), "object proxy box (red) vs block; 2-3x too big"),
    "targets":  ("r15/status_media/dots_handover_block.png", (600, 470, 1020, 940), "3 cm spawn cells, R12 handover"),
    "select":   ("r15/status_media/dots_handover_block.png", (612, 28, 1114, 405), "chosen targets as dots on the head camera"),
    "motion":   ("r01/speed_gate_cup_L_ep3.png", (0, 22, 560, 440), "joint angles: solid source, dashed synthetic"),
    "gates":    ("r01/speed_gate_cup_L_ep3.png", (560, 22, 1100, 440), "joint speed vs gate (source max x1.25)"),
    "render":   ("r16/media/bench_frames.jpg", (640, 480, 1280, 960), "R16 render: refined camera + texture bank"),
    "truth":    ("r16/media/bench_frames.jpg", (0, 0, 640, 480), "simulator frame at the same target (benchmark truth)"),
    "holes":    ("r16/showcase_media/holes.jpg", (400, 300, 800, 600), "R16 gripper holes"),
    "franka":   ("r16/media/cam_franka_place_empty_cup.jpg", (0, 0, 640, 480), "Franka rig camera outline"),
    "openarm":  ("r07/source_vs_synthetic_ep3_11.9cm.jpg", (0, 0, 320, 240), "OpenArm real wipe-board source frame"),
}
prov = {}
for k, (src, box, what) in CROPS.items():
    im = Image.open(R / src).convert("RGB")
    if box: im = im.crop(box)
    im.thumbnail((640, 480)); im.save(OUT / f"{k}.jpg", quality=88)
    prov[k] = dict(source=src, sha256=hashlib.sha256((R / src).read_bytes()).hexdigest(), crop=box, shows=what)
(OUT / "provenance.json").write_text(json.dumps(prov, indent=1))
print("ok", len(prov))
