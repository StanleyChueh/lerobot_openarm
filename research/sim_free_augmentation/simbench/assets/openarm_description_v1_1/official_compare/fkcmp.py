"""FK of the same joint angles through our v1.0 URDF and the official enactic v1 bimanual URDF: per-frame position/rotation gap."""
import sys, numpy as np, pinocchio as pin
ours = "/home/stanley/Stanley_ws/lerobot_openarm/model/openarm_description.urdf"; off = sys.argv[1]
A, B = pin.buildModelFromUrdf(ours), pin.buildModelFromUrdf(off); dA, dB = A.createData(), B.createData()
jn = [n for n in A.names[1:]]; assert set(jn) <= set(B.names), set(jn) - set(B.names)
print("joint limits differ:", [(n, np.round([A.lowerPositionLimit[A.idx_qs[A.getJointId(n)]], A.upperPositionLimit[A.idx_qs[A.getJointId(n)]]], 3).tolist(), np.round([B.lowerPositionLimit[B.idx_qs[B.getJointId(n)]], B.upperPositionLimit[B.idx_qs[B.getJointId(n)]]], 3).tolist()) for n in jn
       if not np.allclose([A.lowerPositionLimit[A.idx_qs[A.getJointId(n)]], A.upperPositionLimit[A.idx_qs[A.getJointId(n)]]], [B.lowerPositionLimit[B.idx_qs[B.getJointId(n)]], B.upperPositionLimit[B.idx_qs[B.getJointId(n)]]], atol=1e-4)])
frames = [f.name for f in A.frames if f.type == pin.FrameType.BODY and B.existFrame(f.name)]
rng = np.random.default_rng(0); worst = {}
for _ in range(500):
    qa = pin.randomConfiguration(A); qb = pin.neutral(B)
    for n in jn: qb[B.idx_qs[B.getJointId(n)]] = qa[A.idx_qs[A.getJointId(n)]]
    pin.framesForwardKinematics(A, dA, qa); pin.framesForwardKinematics(B, dB, qb)
    for f in frames:
        Ma, Mb = dA.oMf[A.getFrameId(f)], dB.oMf[B.getFrameId(f)]
        dp = 1e3 * np.linalg.norm(Ma.translation - Mb.translation); dr = np.degrees(np.linalg.norm(pin.log3(Ma.rotation.T @ Mb.rotation)))
        w = worst.get(f, (0, 0)); worst[f] = (max(w[0], dp), max(w[1], dr))
for f, (p, r) in worst.items(): print(f"{f:32s} max pos gap {p:8.3f} mm  max rot gap {r:7.3f} deg")
