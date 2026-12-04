"""sfagen URDF for any RoboTwin 2.0 embodiment, from its public embodiment folder (URDF + config.yml) only.

* Single-arm embodiments (config `dual_arm: False`: franka-panda, ur5-wsg, piper, ARX-X5) are used by RoboTwin as two
  copies placed `embodiment_dis` apart along world x around `robot_pose` (envs/robot/robot.py). Here: one URDF with both
  copies (names prefixed `l_` / `r_`), each fixed to the root at that pose.
* Dual-arm embodiments (aloha-agilex) keep their URDF.
* Root frame = the benchmark's bimanual frame used for every robot (configs/robotwin/arenas.yaml `robot_pose`: world
  (0, -0.65, 0), yaw +90 deg), so spawn areas, tables and cameras share one frame across robots.
* One TCP frame per arm, RoboTwin's own rule (`_trans_endpose`): TCP = ee link (child of config `ee_joints`) +
  `gripper_bias` along the first column of `delta_matrix` (aloha: +x 0.12 m, franka: +z 0.08 m).
* Mesh paths made absolute (non-STL visual meshes are converted afterwards with dae_to_stl.py).
Usage: make_dual_urdf.py EMB_DIR OUT.urdf [EMBODIMENT_DIS_M]   (EMBODIMENT_DIS_M required for single-arm embodiments)"""
import copy, sys, xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np, yaml
from scipy.spatial.transform import Rotation as Rot

FRAME = (np.array([0.0, -0.65, 0.0]), Rot.from_euler("z", 90, degrees=True))  # benchmark bimanual frame in world


def to_frame(p, q_wxyz):
    """World pose -> (xyz, rpy) in FRAME."""
    o, R = FRAME; Rw = Rot.from_quat(q_wxyz, scalar_first=True)
    return R.inv().apply(np.asarray(p, float) - o), (R.inv() * Rw).as_euler("xyz")


def main():
    emb, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); cfg = yaml.safe_load((emb / "config.yml").read_text())
    src = (emb / cfg["urdf_path"]).resolve(); root = ET.parse(src).getroot()
    for m in root.iter("mesh"):  # absolute mesh paths
        f = m.get("filename")
        if not f.startswith(("/", "package://")):
            m.set("filename", str((src.parent / f).resolve()))
    axis = np.array(cfg["delta_matrix"], float)[:, 0] * float(cfg["gripper_bias"])
    if cfg.get("dual_arm"):
        robot, sides = root, [("fl", cfg["ee_joints"][0]), ("fr", cfg["ee_joints"][1])]
    else:
        dis = float(sys.argv[3]); robot = ET.Element("robot", name=f"dual_{root.get('name')}"); ET.SubElement(robot, "link", name="base")
        child_links = {j.find("child").get("link") for j in root.findall("joint")}
        top = next(lk.get("name") for lk in root.findall("link") if lk.get("name") not in child_links)
        poses = cfg["robot_pose"]; sides = []
        for k, (pre, dx) in enumerate((("l_", -dis / 2), ("r_", dis / 2))):
            pose = poses[0 if len(poses) == 1 else k]; p = np.asarray(pose[:3], float) + [dx, 0, 0]
            for el in root:
                if el.tag not in ("link", "joint"):
                    continue
                e = copy.deepcopy(el); e.set("name", pre + e.get("name"))
                for tag in ("parent", "child"):
                    if e.find(tag) is not None:
                        e.find(tag).set("link", pre + e.find(tag).get("link"))
                if e.find("mimic") is not None:
                    e.find("mimic").set("joint", pre + e.find("mimic").get("joint"))
                robot.append(e)
            xyz, rpy = to_frame(p, pose[3:])
            j = ET.SubElement(robot, "joint", name=f"{pre}mount", type="fixed"); ET.SubElement(j, "parent", link="base"); ET.SubElement(j, "child", link=pre + top)
            ET.SubElement(j, "origin", xyz=" ".join(f"{v:.6f}" for v in xyz), rpy=" ".join(f"{v:.6f}" for v in rpy))
            sides.append((pre[:-1], pre + cfg["ee_joints"][k]))
    for side, joint in sides:
        parent = next(j.find("child").get("link") for j in robot.findall("joint") if j.get("name") == joint)
        ET.SubElement(robot, "link", name=f"{side}_tcp")
        j = ET.SubElement(robot, "joint", name=f"{side}_tcp_joint", type="fixed"); ET.SubElement(j, "parent", link=parent)
        ET.SubElement(j, "child", link=f"{side}_tcp"); ET.SubElement(j, "origin", xyz=" ".join(f"{v:.6f}" for v in axis), rpy="0 0 0")
    out.parent.mkdir(parents=True, exist_ok=True); ET.ElementTree(robot).write(out); print(out, "tcp offset", axis.tolist(), "arms", [s for s, _ in sides])


if __name__ == "__main__":
    main()
