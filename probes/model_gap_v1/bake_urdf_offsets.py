"""Bake per-joint zero offsets into a URDF, so that feeding the robot's raw joint reading gives the real pose.
offset c (deg) means: real joint angle = reading + c. Each joint's <origin> is rotated by c about its axis, and its
<limit> shifts by -c so it still marks the same physical stop. Writes a new file next to the input (meshes stay valid).
Offsets JSON: the web viewer's export ({"offsets": {"openarm_right_joint1": 2.06, ...}}, degrees) or a plain dict.
Usage: env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/bake_urdf_offsets.py \
         --urdf <in.urdf> --offsets urdf_offsets_right.json [--out <out.urdf>]"""
import argparse, json, math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np, pinocchio as pin

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True); ap.add_argument("--offsets", required=True); ap.add_argument("--out")
a = ap.parse_args()
src = Path(a.urdf); out = Path(a.out) if a.out else src.with_name(src.stem + "_offsets.urdf")
raw = json.load(open(a.offsets)); off = {k: math.radians(v) for k, v in raw.get("offsets", raw).items() if v}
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
tree.write(out, xml_declaration=True, encoding="utf-8")

# self-check: new URDF at q must equal the original at q + offsets, for every frame
A, B = pin.buildModelFromUrdf(str(src)), pin.buildModelFromUrdf(str(out)); dA, dB = A.createData(), B.createData()
rng = np.random.default_rng(0)
for _ in range(20):
    q = rng.uniform(-1, 1, A.nq); qa = q.copy()
    for name, c in off.items():
        qa[A.joints[A.getJointId(name)].idx_q] += c
    pin.framesForwardKinematics(A, dA, qa); pin.framesForwardKinematics(B, dB, q)
    err = max(np.abs(dA.oMf[i].homogeneous - dB.oMf[B.getFrameId(f.name)].homogeneous).max() for i, f in enumerate(A.frames))
    assert err < 1e-6, f"self-check failed: max frame error {err}"
print(f"wrote {out}  ({len(off)} joint offsets: " + ", ".join(f"{k.replace('openarm_', '')} {math.degrees(v):+.2f}°" for k, v in off.items()) + "); self-check OK")
