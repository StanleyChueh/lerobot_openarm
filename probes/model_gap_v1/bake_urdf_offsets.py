"""Bake per-joint zero offsets into a URDF, so that feeding the robot's raw joint reading gives the real pose.
offset c (deg) means: real joint angle = reading + c. Each joint's <origin> is rotated by c about its axis, and its
<limit> shifts by -c so it still marks the same physical stop. Writes a new file next to the input (meshes stay valid).
"finger" (optional): {"forward_mm": f, "travel_mm": t} moves all four finger joints f mm away from the palm (along hand z)
and sets their full-open travel per finger to t mm. "gripper_mount": true (with finger) draws the real bracket, rail and sliders from
make_gripper_mount.py instead of hand.stl. "collision_is_visual": true makes every link's collision shapes exact copies of its visuals
(same mesh, scale and place), instead of the simplified *_symp.stl and hand.stl.
Offsets JSON: the web viewer's export ({"offsets": {"openarm_right_joint1": 2.06, ...}}, degrees) or a plain dict.
Usage: env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/bake_urdf_offsets.py \
         --urdf <in.urdf> --offsets urdf_offsets_right.json [--out <out.urdf>]"""
import argparse, copy, json, math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np, pinocchio as pin

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True); ap.add_argument("--offsets", required=True); ap.add_argument("--out")
a = ap.parse_args()
src = Path(a.urdf); out = Path(a.out) if a.out else src.with_name(src.stem + "_offsets.urdf")
raw = json.load(open(a.offsets)); off = {k: math.radians(v) for k, v in (raw["offsets"] if "offsets" in raw else raw).items() if v}
finger = raw.get("finger") or {}; fwd, travel = finger.get("forward_mm", 0) / 1000, finger.get("travel_mm")
stops = raw.get("limits", {})  # optional measured stops in READING space (rad), [lower, upper]: written as-is, no shift

tree = ET.parse(src); joints = {j.get("name"): j for j in tree.getroot().iter("joint")}
for name, c in off.items():
    j = joints.get(name)
    assert j is not None and j.get("type") in ("revolute", "continuous"), f"{name}: not a revolute joint in {src}"
    o = j.find("origin")
    if o is None:
        o = ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
    ax = np.array([float(x) for x in (j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0").split()])
    R = pin.rpy.rpyToMatrix(*[float(x) for x in o.get("rpy", "0 0 0").split()]) @ pin.exp3(ax / np.linalg.norm(ax) * c)
    o.set("rpy", " ".join(f"{x:.9g}" for x in pin.rpy.matrixToRpy(R)))
    lim = j.find("limit")
    if lim is not None and j.get("type") == "revolute":
        lim.set("lower", f"{float(lim.get('lower')) - c:.9g}"); lim.set("upper", f"{float(lim.get('upper')) - c:.9g}")
for name, (lo, hi) in stops.items():
    lim = joints[name].find("limit"); assert lim is not None and lo < hi, f"{name}: no <limit> or bad stops {lo}, {hi}"
    lim.set("lower", f"{lo:.9g}"); lim.set("upper", f"{hi:.9g}")
fingers = [j for n, j in joints.items() if "_finger_joint" in n] if finger else []
for j in fingers:
    o = j.find("origin"); x, y, z = map(float, o.get("xyz").split()); o.set("xyz", f"{x:.9g} {y:.9g} {z + fwd:.9g}")
    if travel:
        j.find("limit").set("upper", f"{travel / 1000:.9g}")
if raw.get("gripper_mount"):
    assert abs(fwd - 0.010) < 5e-4, "the slider meshes meet a finger 10 mm forward: change FRONT in make_gripper_mount.py and rerun it"
    links = {l.get("name"): l for l in tree.getroot().iter("link")}
    for side in ("left", "right"):
        v = links[f"openarm_{side}_hand"].find("visual"); v.find("geometry/mesh").set("filename", "meshes/gripper_bracket.stl"); v.find("origin").set("xyz", "0 0 0")
        for j in (j for j in fingers if j.get("name").startswith(f"openarm_{side}_")):
            _, y, z = map(float, j.find("origin").get("xyz").split()); s = 1 if y > 0 else -1; link = links[j.find("child").get("link")]
            v = ET.Element("visual", name=link.get("name") + "_slider_visual"); link.insert(list(link).index(link.find("visual")) + 1, v)
            ET.SubElement(v, "origin", xyz=f"0 {s * 0.0075:.9g} {-z:.9g}", rpy=f"0 0 {0 if s > 0 else math.pi:.9g}")  # z: back to the hand's, so it stays on the rail
            ET.SubElement(ET.SubElement(v, "geometry"), "mesh", filename=f"meshes/gripper_slider_{side}.stl", scale="0.001 0.001 0.001")
if raw.get("collision_is_visual"):  # last, so it copies the visuals as they will be written
    for link in tree.getroot().iter("link"):
        for c in link.findall("collision"):
            link.remove(c)
        vis = link.findall("visual")
        for n, v in enumerate(vis):
            c = ET.Element("collision", name=v.get("name", f"{link.get('name')}_{n}_visual").replace("_visual", "_collision")); c.extend(copy.deepcopy(e) for e in v if e.tag in ("origin", "geometry")); c.tail = v.tail
            link.insert(list(link).index(vis[-1]) + 1 + n, c)
assert out.resolve() != src.resolve(), "refusing to overwrite the input URDF"
tree.write(out, xml_declaration=True, encoding="utf-8")

# self-check: new URDF at q must equal the original at q + offsets, for every frame
A, B = pin.buildModelFromUrdf(str(src)), pin.buildModelFromUrdf(str(out)); dA, dB = A.createData(), B.createData()
rng = np.random.default_rng(0)
for _ in range(20):
    q = rng.uniform(-1, 1, A.nq); qa = q.copy()
    for name, c in off.items():
        qa[A.joints[A.getJointId(name)].idx_q] += c
    pin.framesForwardKinematics(A, dA, qa); pin.framesForwardKinematics(B, dB, q)
    for i, f in enumerate(A.frames):  # a finger and everything on it must sit exactly fwd further along the hand's z
        if "finger" in f.name:
            side = f.name.split("_")[1]; dA.oMf[i].translation = dA.oMf[i].translation + dA.oMf[A.getFrameId(f"openarm_{side}_hand")].rotation[:, 2] * fwd
    err = max(np.abs(dA.oMf[i].homogeneous - dB.oMf[B.getFrameId(f.name, f.type)].homogeneous).max() for i, f in enumerate(A.frames))
    assert err < 1e-6, f"self-check failed: max frame error {err}"
if raw.get("collision_is_visual"):
    GA, GB = (pin.buildGeomFromUrdf(B, str(out), t, package_dirs=[str(out.parent)]) for t in (pin.GeometryType.VISUAL, pin.GeometryType.COLLISION))
    same = lambda v, c: v.parentFrame == c.parentFrame and v.meshPath == c.meshPath and np.array_equal(v.meshScale, c.meshScale) and v.placement == c.placement
    assert GA.ngeoms == GB.ngeoms and all(same(v, c) for v, c in zip(GA.geometryObjects, GB.geometryObjects)), "self-check failed: a collision shape differs from its visual"
print(f"wrote {out}  ({len(off)} joint offsets: " + ", ".join(f"{k.replace('openarm_', '')} {math.degrees(v):+.2f}°" for k, v in off.items()) + (f"; fingers {fwd * 1000:+.1f} mm forward, travel {travel} mm" if finger else "") + "); self-check OK")
