"""R53b: body-camera initial guess from the URDF and the joint states only (no camera input).
Position: the URDF frame whose name contains "camera" and that is rigid to the root (no actuated joint between them; the
deepest such frame wins). Orientation: optical axis towards the mean TCP position of the demos, image y down along world -z
(the camera watches the hands). Intrinsics: fx = fy = W / (2 tan 30 deg) (generic 60 deg hFOV), principal point = centre;
the focal is searched and fitted by rig_calib (focal_grid, intrinsics=fit). Truth was used only to report the prior's error
(7.7 cm, 3.1 deg on RoboTwin Aloha, calibgen_focal/PROTOCOL.md)."""
from __future__ import annotations
import numpy as np
import pinocchio as pin


def body_camera_frame(m):
    """name of the deepest frame named *camera* that is rigid to the root (parent joint = universe), or None."""
    def depth(f):
        n = 0
        while f > 0:
            f = m.frames[f].parentFrame; n += 1
        return n
    ok = [i for i, f in enumerate(m.frames) if "camera" in f.name.lower() and f.parentJoint == 0]
    return m.frames[max(ok, key=depth)].name if ok else None


def look_at(c, target):
    """camera axes in world (columns x, y, z): z towards target, y down along world -z, x = y cross z."""
    z = np.asarray(target, float) - c; z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def prior(m, tcp_points, W, H, hfov_deg=60.0):
    """camera dict (intrinsics + extrinsics) for sfagen.camera.Camera; tcp_points: (N, 3) TCP positions over the demos."""
    name = body_camera_frame(m)
    if name is None:
        raise ValueError("URDF has no root-rigid frame named *camera*: no body-camera prior")
    d = m.createData(); pin.framesForwardKinematics(m, d, pin.neutral(m)); c = d.oMf[m.getFrameId(name)].translation.copy()
    R = look_at(c, np.asarray(tcp_points, float).mean(0)); q = pin.Quaternion(R); f = W / (2 * np.tan(np.radians(hfov_deg) / 2))
    return {"intrinsics": {"fx": float(f), "fy": float(f), "cx": W / 2, "cy": H / 2, "width": int(W), "height": int(H)},
            "extrinsics": {"position": c.tolist(), "quat_wxyz": [float(q.w), float(q.x), float(q.y), float(q.z)]},
            "note": f"R53b prior: URDF frame {name} + look-at mean TCP, generic {hfov_deg:g} deg hFOV (no camera input)"}


def main(argv=None):
    """python -m sfagen.camera_prior CFG [CFG ...]: one rig prior from the demos of every config (all tasks recorded with the
    camera), written into each config's camera block (rig_calib needs one shared guess)."""
    import sys, yaml
    from pathlib import Path
    from .context import Context
    cfgs = list(sys.argv[1:] if argv is None else argv); P = []; first = None
    for cf in cfgs:
        ctx = Context(cf); r = ctx.robot; first = first or ctx
        P += [r.tcp_from_state(ctx.src.arrays(e)[0][::5], s)[:, :3, 3] for e in ctx.episodes() for s in r.arms]
    m = pin.buildModelFromUrdf(first.cfg["robot"]["urdf"]); c0 = first.cfg["camera"]["intrinsics"]
    cam = prior(m, np.concatenate(P), int(c0["width"]), int(c0["height"])); cam["note"] += f" (pooled over {len(cfgs)} configs)"
    for cf in cfgs:
        c = yaml.safe_load(Path(cf).read_text()); c["camera"] = cam; Path(cf).write_text(yaml.safe_dump(c, sort_keys=False))
    print(cam)


if __name__ == "__main__":
    main()
