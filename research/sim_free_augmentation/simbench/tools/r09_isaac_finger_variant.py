"""URDF variant with the finger mounting of the Isaac Lab real-rig model (IsaacLab openarm-dev
source/isaaclab_assets/data/v1_camera_isaac/urdf/v1_camera.urdf, commit b9d17d95): fingers on link7 at
z 0.1025 m, y -+0.005 m, lower limit 0.00506 m (ours: on the hand link at z 0.1001 + 0.015 = 0.1151, y -+0.006, lower 0).
Arm links, mount, body and meshes are byte-identical in both models, so nothing else changes.
Usage: r09_isaac_finger_variant.py IN.urdf OUT.urdf"""
import sys
import xml.etree.ElementTree as ET

src, dst = sys.argv[1:3]
tree = ET.parse(src); n = 0
for j in tree.getroot().iter("joint"):
    name = j.get("name")
    for side in ("left", "right"):
        for k, y in (("1", "-0.005"), ("2", "0.005")):
            if name == f"openarm_{side}_finger_joint{k}":
                j.find("parent").set("link", f"openarm_{side}_link7"); j.find("origin").set("xyz", f"0.0 {y} 0.1025")
                j.find("limit").set("lower", "0.00506"); n += 1
assert n == 4, n
tree.write(dst, xml_declaration=True, encoding="utf-8"); print(dst, "4 finger joints changed")
