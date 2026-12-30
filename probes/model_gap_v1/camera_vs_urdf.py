"""How far the real body camera is from where a URDF puts it. Use it once you are happy with the URDF's joints.
  lens (intrinsics): a URDF holds none. The factory values are read from the camera and compared with body_cam.json.
  place (extrinsics): the URDF's camera model gives the colour lens (glass of the drawn D435i + datasheet distances to the lens);
  the real place is fitted with every joint of the URDF FROZEN, on still moments of recorded RGB-D episodes, from the depth of
  both arms, the left arm only and the right arm only. Left and right must agree: if not, the URDF's joints are still off and
  the difference is not (only) the camera's. The arms cannot tell camera pitch from both J1 zeros being off.
Read-only, no robot, about 1 min. Run (lens part: repo .venv; fit part: an environment with open3d):
  env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/camera_vs_urdf.py --lens
  env -u PYTHONPATH ~/miniforge3/envs/foundationpose/bin/python probes/model_gap_v1/camera_vs_urdf.py --urdf X.urdf EPISODE_DIR EPISODE_DIR ..."""
import argparse, json, sys, xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

CFG = json.loads(Path(__file__).with_name("body_cam.json").read_text())
OPEN_RAW = {"left": 1.2121, "right": -1.298}  # gripper motor at fully open
# colour lens in body_camera.stl: middle of the drawn D435i glass, 4.2 mm behind it (datasheet), 32.5 mm to the camera's left; it looks along FRONT
GLASS, FRONT, BEHIND, LEFT = np.array([35.0, 53.0, 107.2]), np.array([0.0, 0.427, -0.904]), 4.2, 32.5


def lens():
    import pyrealsense2 as rs
    names = {"346522072651": "body", "349522072538": "left wrist", "346522071565": "right wrist"}
    for d in rs.context().query_devices():
        sn = d.get_info(rs.camera_info.serial_number)
        p = next(p.as_video_stream_profile() for s in d.query_sensors() for p in s.get_stream_profiles()
                 if p.stream_type() == rs.stream.color and p.format() == rs.format.rgb8 and p.as_video_stream_profile().width() == 640 and p.as_video_stream_profile().height() == 480)
        i = p.get_intrinsics(); k = [i.fx, i.fy, i.ppx, i.ppy]
        print(f"{names.get(sn, sn):12s} factory fx fy cx cy = {np.round(k, 3).tolist()}  distortion {i.coeffs}" + (f"  | used by the page: largest difference {np.abs(np.array(k) - CFG['K']).max():.4f} px" if sn == "346522072651" else ""))


def org(e):
    T = np.eye(4)
    if e is not None:
        T[:3, 3] = np.array((e.get("xyz") or "0 0 0").split(), float); T[:3, :3] = R.from_euler("xyz", np.array((e.get("rpy") or "0 0 0").split(), float)).as_matrix()
    return T


class Model:
    def __init__(self, urdf: Path):
        import open3d as o3d
        r = ET.parse(urdf).getroot(); self.J = {j.find("child").get("link"): j for j in r.iter("joint")}; self.V = []
        for l in r.iter("link"):
            for v in l.findall("visual") if "body" not in l.get("name") else []:
                g = v.find("geometry/mesh"); m = o3d.io.read_triangle_mesh(str(urdf.parent / g.get("filename"))); m = m.simplify_quadric_decimation(12000) if len(m.triangles) > 12000 else m
                T = org(v.find("origin")); s = np.array((g.get("scale") or "1 1 1").split(), float)
                self.V.append((l.get("name"), (np.asarray(m.vertices) * s) @ T[:3, :3].T + T[:3, 3], np.asarray(m.triangles)))
        self.names = np.array([v[0] for v in self.V] + ["-"])

    def fk(self, q, link):
        T = np.eye(4)
        while link in self.J:
            j = self.J[link]; M = np.eye(4); x = q.get(j.get("name"), 0.0); a = j.find("axis")
            if j.get("type") == "revolute": M[:3, :3] = R.from_rotvec(np.array(a.get("xyz").split(), float) * x).as_matrix()
            elif j.get("type") == "prismatic": M[:3, 3] = np.array(a.get("xyz").split(), float) * x * float(j.find("limit").get("upper"))
            T = org(j.find("origin")) @ M @ T; link = j.find("parent").get("link")
        return T

    def scene(self, q):
        import open3d as o3d
        s = o3d.t.geometry.RaycastingScene()
        for l, v, t in self.V:
            T = self.fk(q, l); s.add_triangles(o3d.core.Tensor((v @ T[:3, :3].T + T[:3, 3]).astype(np.float32)), o3d.core.Tensor(t.astype(np.uint32)))
        return s


K = CFG["K"]; ys, xs = np.mgrid[0:480:4, 0:640:4]; RAY = np.stack([(xs - K[2]) / K[0], (ys - K[3]) / K[1], np.ones(xs.shape)], -1).reshape(-1, 3)


def cast(sc, T):
    import open3d as o3d
    h = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(T[:3, 3], RAY.shape), RAY @ T[:3, :3].T], -1).astype(np.float32)))
    g = h["geometry_ids"].numpy().astype(np.int64); g[g > 9999] = -1
    return h["t_hit"].numpy(), g, h["primitive_normals"].numpy()


def moments(model, ep: Path, n: int):  # still moments: (scene, depth, usable)
    import cv2
    z = np.load(ep / "robot_state.npz", allow_pickle=True); tc, tm = z["cam_host_perf_counter_s"], z["motor_host_perf_counter_s"]
    I = lambda a: np.stack([np.interp(tc, tm, c) for c in np.atleast_2d(a.T)], 1)
    q = {s: I(z[f"{s}_joint_positions"]) for s in OPEN_RAW}; g = {s: I(z[f"{s}_gripper_raw"])[:, 0] / OPEN_RAW[s] for s in OPEN_RAW}
    with np.errstate(all="ignore"):  # repeated camera times give nan = not still
        v = np.abs(np.gradient(np.c_[q["left"], q["right"]], tc, axis=0)).max(1)
    ok = np.where(v < 0.25)[0]; out = []
    for i in ok[np.unique(np.linspace(0, len(ok) - 1, n).astype(int))]:
        j = {f"openarm_{s}_joint{k + 1}": q[s][i, k] for s in q for k in range(7)}; j.update({f"openarm_{s}_finger_joint{k}": np.clip(g[s][i], 0, 1) for s in g for k in (1, 2)})
        d = cv2.imread(str(ep / f"depth/frame_{i:06d}.png"), -1)[::4, ::4].ravel() * 1e-3; c = cv2.imread(str(ep / f"rgb/frame_{i:06d}.png"))[::4, ::4].reshape(-1, 3).astype(float)
        out.append((model.scene(j), d, (d > 0.2) & ~(c[:, 2] - c[:, :2].max(1) > 50)))  # not the red can
    return out


def links(sides): return [f"openarm_{s}_link{k}" for s in sides for k in range(1, 8)]


def fit(model, ms, T, sides, iters=40):  # 14 left the left-arm fit 20 mm from its answer
    for it in range(iters):
        lim = max(0.008, 0.03 * 0.8 ** it); A, b = np.zeros((6, 6)), np.zeros(6)
        for sc, d, ok in ms:
            t, g, N = cast(sc, T); m = np.isfinite(t) & ok & np.isin(model.names[g], links(sides)); m[m] = np.abs(d[m] - t[m]) < lim
            pc = RAY[m] * d[m, None]; n = N[m]; r = ((pc - RAY[m] * t[m, None]) @ T[:3, :3].T * n).sum(1); w = (1 - (r / lim) ** 2).clip(0) ** 2
            Jm = np.c_[np.cross(pc, n @ T[:3, :3]), n]; A += (Jm * w[:, None]).T @ Jm; b += (Jm * w[:, None]).T @ r
        x = -np.linalg.solve(A, b); T = T.copy(); T[:3, :3] = T[:3, :3] @ R.from_rotvec(x[:3]).as_matrix(); T[:3, 3] += x[3:]
    return T


def gap(model, ms, T, side):  # median depth error on the arm's links, mm
    e = []
    for sc, d, ok in ms:
        t, g, _ = cast(sc, T); m = np.isfinite(t) & ok & np.isin(model.names[g], links([side])); e.append(np.abs(d - t)[m])
    return float(np.median(np.concatenate(e)) * 1e3)


def drawn(model):  # colour lens where the URDF's camera model has it, optical axes (x right, y down, z forward)
    f = FRONT / np.linalg.norm(FRONT); x = np.array([1.0, 0, 0]); T = np.eye(4); T[:3, :3] = np.c_[x, np.cross(f, x), f]
    T[:3, 3] = (GLASS - BEHIND * f - LEFT * x) * 1e-3
    return model.fk({}, "openarm_body_camera") @ T


def tell(name, T, ref):
    d = np.linalg.inv(ref) @ T; rv = np.degrees(R.from_matrix(d[:3, :3]).as_rotvec()); mm = (T - ref)[:3, 3] * 1e3
    print(f"  {name:22s} moved forward {mm[0]:+6.1f}  left {mm[1]:+6.1f}  up {mm[2]:+6.1f} mm | turned pitch {rv[0]:+5.2f}  yaw {rv[1]:+5.2f}  roll {rv[2]:+5.2f} deg")
    return mm, rv


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--lens", action="store_true"); ap.add_argument("--urdf", type=Path); ap.add_argument("episodes", nargs="*", type=Path); a = ap.parse_args()
    if a.lens:
        lens(); sys.exit()
    assert a.urdf and len(a.episodes) > 1, "give --urdf and at least two episode folders (one is always kept out to check)"
    M = Model(a.urdf); C = drawn(M); T0 = np.array(CFG["T_base_camera"]); ms = [moments(M, e, 6) for e in a.episodes]
    # self-check: from a pose turned 1 deg and moved 10 mm the fit must return to the same answer
    allm = sum(ms, []); full = fit(M, allm, T0, OPEN_RAW); off = T0.copy(); off[:3, :3] = off[:3, :3] @ R.from_euler("xyz", [1, -1, 1], degrees=True).as_matrix(); off[:3, 3] += 0.01
    d = np.linalg.inv(full) @ fit(M, allm, off, OPEN_RAW); assert np.linalg.norm(d[:3, 3]) < 1e-3 and np.degrees(np.linalg.norm(R.from_matrix(d[:3, :3]).as_rotvec())) < 0.1, "the fit depends on where it starts"
    print(f"Real camera against the place drawn in {a.urdf.name} ({len(allm)} still moments):")
    tell("body_cam.json (in use)", T0, C); tell("both arms", full, C)
    s = {k: tell(f"{k} arm only", fit(M, allm, T0, [k]), C) for k in OPEN_RAW}
    print("  left and right disagree by {:.1f} mm and {:.2f} deg".format(np.linalg.norm(s["left"][0] - s["right"][0]), np.linalg.norm(s["left"][1] - s["right"][1])))
    print("Kept-out check, median depth error on the arm links (mm), camera fitted on the other episodes:")
    for i, e in enumerate(a.episodes):
        T = fit(M, sum(ms[:i] + ms[i + 1:], []), T0, OPEN_RAW); print(f"  {e.name}: " + "  ".join(f"{k} fitted {gap(M, ms[i], T, k):.1f} / as drawn {gap(M, ms[i], C, k):.1f}" for k in OPEN_RAW))
