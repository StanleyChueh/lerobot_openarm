"""Pose a URDF at joint readings from safe_probe.py and give each right-arm segment's lean from vertical,
to compare with a phone level on the real arm. Also writes a Rerun view: the model at that pose + a body-cam frame.
Usage: env -i HOME=$HOME PATH=/usr/bin:/bin .venv/bin/python probes/model_gap_v1/rest_pose_model.py \
         --urdf <official_v1.urdf> --package-dir /home/csl/Stanley_ws --probe-log <dir>/safe_probe_right.log --out <dir>"""
import argparse, json, re, sys
from pathlib import Path

import cv2, numpy as np, pinocchio as pin, rerun as rr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_bridge_common import load_calibration, motor_action_to_sim_joints

ap = argparse.ArgumentParser()
ap.add_argument("--urdf", required=True); ap.add_argument("--package-dir", required=True)
ap.add_argument("--probe-log", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--calibration", default=str(Path(__file__).resolve().parents[2] / "calibration.json"))
ap.add_argument("--camera", default="/dev/rs_body")
a = ap.parse_args(); out = Path(a.out)

read = {k: float(v) for k, v in re.findall(r"(RJ\d\.pos):\s*([-+\d.]+)", open(a.probe_log).read())}
assert len(read) == 8, f"expected RJ1..RJ8 in {a.probe_log}, got {sorted(read)}"
sj = motor_action_to_sim_joints({**read, **{f"LJ{i}.pos": 0.0 for i in range(1, 9)}}, load_calibration(a.calibration))

model = pin.buildModelFromUrdf(a.urdf); data = model.createData(); q = pin.neutral(model)
for k, v in sj.items():
    if k.startswith("openarm_right"):  # left arm was not read: left at the model's zero
        q[model.joints[model.getJointId(k)].idx_q] = v
pin.framesForwardKinematics(model, data, q)
P = lambda f: data.oMf[model.getFrameId(f"openarm_right_{f}")].translation

def lean(top, bottom):  # degrees the lower end sits forward (+x) and toward the body centre (+y) of the upper end
    v = P(bottom) - P(top)
    return np.degrees(np.arctan2(v[0], -v[2])), np.degrees(np.arctan2(v[1], -v[2]))

rows = {"upper arm (shoulder J2 -> elbow J4)": lean("joint2", "joint4"),
        "forearm (elbow J4 -> wrist J6)": lean("joint4", "joint6"),
        "hand (wrist J7 -> tool centre)": lean("joint7", "hand_tcp")}
rail = P("right_finger") - P("left_finger"); rail /= np.linalg.norm(rail)
rail_tilt = np.degrees(np.arcsin(rail[2]))  # rail end on the right-finger side up (+) or down (-)

res = {"readings_rad": read, "urdf_joints": {k: v for k, v in sj.items() if k.startswith("openarm_right")},
       "lean_deg_forward_toward_body": {k: [round(x, 2) for x in v] for k, v in rows.items()},
       "rail_tilt_deg": round(rail_tilt, 2)}
json.dump(res, open(out / "model_tilts.json", "w"), indent=1)
print(f"{'segment':38s} {'forward lean':>13s} {'lean toward body':>17s}")
for k, (fx, fy) in rows.items():
    print(f"{k:38s} {fx:+12.2f}° {fy:+16.2f}°")
print(f"gripper rail tilt from horizontal (right-finger end up = +): {rail_tilt:+.2f}°")

rr.init("openarm_rest_pose"); rr.save(str(out / "rest_pose_official_v1.rrd"))
rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
geom = pin.buildGeomFromUrdf(model, a.urdf, pin.GeometryType.VISUAL, package_dirs=[a.package_dir]); gd = geom.createData()
pin.updateGeometryPlacements(model, data, geom, gd)
for g, M in zip(geom.geometryObjects, gd.oMg):
    if g.name.startswith("openarm_left"):
        continue
    b = g.geometry; v = np.asarray(b.vertices())
    t = np.array([[(tri := b.tri_indices(k))[0], tri[1], tri[2]] for k in range(b.num_tris)])
    c = [230, 60, 60] if g.name.startswith("openarm_right") else [90, 140, 220]
    rr.log(f"world/{g.name}", rr.Mesh3D(vertex_positions=v, triangle_indices=t, albedo_factor=c), rr.Transform3D(translation=M.translation, mat3x3=M.rotation))
cap = cv2.VideoCapture(a.camera); ok, img = False, None
for _ in range(15):  # let auto-exposure settle
    ok, img = cap.read()
cap.release()
if ok:
    cv2.imwrite(str(out / "body_cam.jpg"), img); rr.log("camera/body_cam", rr.Image(img[:, :, ::-1]))
rr.log("readings", rr.TextDocument(json.dumps(res, indent=1)))
print(f"wrote {out}/model_tilts.json, rest_pose_official_v1.rrd" + (", body_cam.jpg" if ok else " (no camera frame)"))
