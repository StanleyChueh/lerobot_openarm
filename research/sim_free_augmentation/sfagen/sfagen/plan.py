"""Trajectory synthesis (kinematics only). Two variation families, defined once for every task:

F1 object position (MimicGen / DemoGen-style object-centric segment transform)
   An object resting on the table is translated by d. The arm that grasps it gets the TCP offset w(t) d:
   w = smoothstep 0->1 from the arm's motion onset to grasp-15, 1 through grasp+10, smoothstep 1->0 until the REJOIN
   frame = the lift apex (first maximum of that TCP's height within 4 s after the grasp, >= 30 frames after it and
   >= 10 frames before the next gripper event of any arm). After the rejoin the trajectory is the recording.

F2 interaction location (coordinated multi-arm transform, cf. DexMimicGen)
   The multi-arm interaction (hand-over, insertion) is moved by d: every arm's TCP gets w(t) d, so the hands and every
   object they hold move rigidly together and the recorded hand-hand / hand-object relations are kept at every frame.
   Interaction window = first entry to last exit of "TCPs closer than d_interact", clipped so that it starts after
   every grasp of an object resting on the table (+10 frames) and ends before any object is put down (-10 frames);
   w ramps 0->1 over `ramp` frames before the window and 1->0 over `ramp` frames after it. Objects on the table
   therefore never move.

Both: orientation unchanged; joints by damped-least-squares IK bounded by [URDF limits U recorded pose], warm-started
along the source motion; joint offsets Gaussian-smoothed (sigma 3 frames), then refined by IK on the full-offset (contact)
frames so the hand is exact where it touches, and re-verified by FK; actions
a'(t) = a(t) + dq(t + k) with the recorded command-to-state lead k; grippers bit-identical to the recording.

blend_space (config `plan.blend_space`, default "cartesian" = the behaviour above). "joint" (pipeline v1): exact IK only
on full-offset frames (w >= 0.999: approach end / grasp / hold / interaction window), each contiguous block warm-started
from the SOURCE joints at its first frame; every blending frame gets q_src(t) + w(t) dq(nearest full-offset frame).
Free-space transit is thus a joint-space blend (as MimicGen / SkillMimicGen / DemoGen treat transit separately from the
contact segment), so Cartesian-path singularities (e.g. a folded all-zero start pose) cannot twist the wrist; the
blend frames have no Cartesian target and are reported with zero blend IK error (ik_blend scope = full-offset frames)."""
from __future__ import annotations
import numpy as np
import pinocchio as pin
from scipy.ndimage import gaussian_filter1d


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)


def action_lead(S, A, kmax=6):
    errs = [np.abs(A[:len(A) - k] - S[k:]).mean() for k in range(kmax + 1)]
    return int(np.argmin(errs))


def ik(robot, side, T_target, q0, q_all, lo, hi, iters=100, damp=1e-3):
    q = np.clip(np.asarray(q0, float), lo, hi); fid = robot.tcp[side]; target = pin.SE3(T_target[:3, :3], T_target[:3, 3])
    qa = dict(q_all)
    for _ in range(iters):
        qa[side] = q; x = robot.q_full(qa); pin.framesForwardKinematics(robot.m, robot.d, x)
        e = pin.log6(robot.d.oMf[fid].inverse() * target).vector
        if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
            break
        J = np.asarray(pin.computeFrameJacobian(robot.m, robot.d, x, fid, pin.LOCAL)).reshape(6,robot.m.nv)[:, robot.vidx[side]]
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e), lo, hi)
    return q


def _hermite(s, p1, m1):
    """cubic Hermite from (value 0, slope 0) at s = 0 to (p1, slope m1 per unit s) at s = 1."""
    s = np.asarray(s, float)[:, None]; return (3 * s ** 2 - 2 * s ** 3) * p1 + (s ** 3 - s ** 2) * m1


def joint_blend_ik(robot, side, TT, W, field, q_src, q_all, lo, hi, exact_from=None):
    """blend_space 'joint' (R02 + Amendment 1). Exact segment = frames with W >= 0.999 at or after `exact_from`
    (object families: t_grasp - 15, the F1 convention; None = the first full-offset frame): IK, each contiguous block
    warm-started from the SOURCE joints at its first frame, then along the source motion. Every other edited frame is a
    joint-space blend of the offset dq = q - q_src: a cubic Hermite from (0, slope 0) at the last unedited frame to
    (dq, dq') at the exact-segment edge (ramp-in; mirrored for the ramp-out), so joint velocity is continuous at both
    edges; edited frames between exact blocks are linearly interpolated. TT (T,4,4) source TCP poses, field (T,3) TCP
    offsets, q_src (T,n), q_all {arm: (T,n)}. Returns (q (T,n), exact mask (T,)) or None if fewer than 2 exact frames."""
    T = len(W); edited = W > 1e-9; hold = W >= 0.999
    exact = hold & (np.arange(T) >= (exact_from if exact_from is not None else 0))
    ex = np.flatnonzero(exact)
    if len(ex) < 2:
        return None
    qn = q_src.copy(); dq = np.zeros_like(q_src)
    for i, t in enumerate(ex):
        Tt = TT[t].copy(); Tt[:3, 3] += field[t]
        q0 = qn[t - 1] + q_src[t] - q_src[t - 1] if i and ex[i - 1] == t - 1 else q_src[t]
        qn[t] = ik(robot, side, Tt, q0, {a: q_all[a][t] for a in q_all}, lo[t], hi[t]); dq[t] = qn[t] - q_src[t]
    e, h = ex[0], ex[-1]; ed = np.flatnonzero(edited)
    a = min(ed[0], e) - 1                                     # last unedited frame before the ramp-in (dq = 0 there)
    if e - a > 1:
        t = np.arange(a + 1, e); L = e - a
        dq[t] = _hermite((t - a) / L, dq[e], (dq[e + 1] - dq[e]) * L)
    b = max(ed[-1], h) + 1                                    # first unedited frame after the ramp-out
    if b - h > 1:
        t = np.arange(h + 1, min(b, T)); L = b - h
        dq[t] = _hermite((b - t) / L, dq[h], -(dq[h] - dq[h - 1]) * L)
    mid = np.flatnonzero(~exact & (np.arange(T) > e) & (np.arange(T) < h))
    for j in range(dq.shape[1]):
        dq[mid, j] = np.interp(mid, ex, dq[ex, j])
    return q_src + dq, exact


def state_bounds(rec, s, qs, action_bounds=False, margin=0.0):
    """Per-frame IK bounds for arm s: URDF ∪ recorded state; with action_bounds also keep each shifted label
    A(t) + dq(t + k) inside the checker's URDF ∪ source-action envelope, `margin` rad inside it (retiming
    interpolation can add ~0.1 deg); never tighter than the recorded pose."""
    robot, S, A = rec.robot, rec.state, rec.action
    lo = np.minimum(robot.lo[s][None], qs); hi = np.maximum(robot.hi[s][None], qs)
    if action_bounds:
        a = A[:, robot.sidx[s]] + getattr(robot, "joint_offsets", {}).get(s, 0); k = action_lead(S, A); tgt = np.minimum(np.arange(len(S)) + k, len(S) - 1)
        amax = np.full_like(qs, -np.inf); amin = np.full_like(qs, np.inf)
        np.maximum.at(amax, tgt, a); np.minimum.at(amin, tgt, a)  # labels that read dq at frame t'
        with np.errstate(invalid="ignore"):
            hi = np.minimum(hi, np.where(np.isfinite(amax), qs + np.maximum(robot.hi[s], a.max(0)) - amax - margin, np.inf))
            lo = np.maximum(lo, np.where(np.isfinite(amin), qs + np.minimum(robot.lo[s], a.min(0)) - amin + margin, -np.inf))
        if margin:
            hi = np.maximum(hi, qs); lo = np.minimum(lo, qs)
    return lo, hi



class ClearanceFailure(ValueError):
    """A local candidate cannot satisfy the declared clearance constraint."""


def clearance_repair(rec, q, sides, edited, contact):
    """Repair the native state path. Final FK checks also cover command lead and retiming."""
    settings = getattr(getattr(rec, "ctx", None), "cfg", {})
    if not settings.get("plan", {}).get("clearance_repair"):
        return
    from .clearance import Clearance

    r = rec.robot
    policy = settings["checks"].get("swept_clearance")
    margin = settings["checks"].get("body_clearance_m", 0.)
    if policy is not None:
        from .swept import pair_margins, skipped_pairs
    if settings["checks"].get("collision_pairs") != "urdf_adjacent" or (policy is None and (not np.isfinite(margin) or margin <= 0)):
        raise ValueError("clearance_repair requires urdf_adjacent and a positive finite body margin")
    ck = getattr(rec, "_repair_geometry", None)
    if ck is None:
        ck = rec._repair_geometry = Clearance(r)
    if policy is None:
        pairs = ck.groups["body"]
        margins = None
    else:
        pairs = np.flatnonzero(~skipped_pairs(ck, policy))
        margins = pair_margins(ck, policy)
    if not len(pairs):
        raise ValueError("No collision pairs for clearance repair")
    cols = np.concatenate([r.vidx[s] for s in sides])
    parts = r.split(rec.state)
    slices = {}
    start = 0
    for s in sides:
        slices[s] = slice(start, start + len(r.vidx[s]))
        start += len(r.vidx[s])
    bounds = {s: state_bounds(rec, s, parts[s]) for s in sides}
    original = {s: r.tcp_traj({a: q[a][contact] for a in r.arms}, s) for s in sides} if contact.any() else {}
    for iteration in range(21):
        updates = np.zeros((len(edited), len(cols)))
        below = False
        for t in np.flatnonzero(edited):
            x = r.q_full({s: q[s][t] for s in r.arms},
                         {s: parts["g" + s][t] for s in r.arms if "g" + s in parts})
            d, i = ck.nearest(ck.place(x), pairs, margins)
            if i < 0:
                continue
            closest = tuple(ck.cm.geometryObjects[int(k)].name for k in ck.pairs[i])
            witness = f"{closest[0]} / {closest[1]} at frame {t}"
            if d >= margin + .005:
                continue
            below |= d < margin
            if iteration == 20:
                continue
            pair = ck.cm.collisionPairs[i]
            result = ck.cd.distanceResults[i]
            a, b = result.getNearestPoint1(), result.getNearestPoint2()
            n = np.asarray(a - b)
            # Inside penetration the nearest-point vector reverses relative to the signed distance gradient.
            signed_distance = d if margins is None else d + margins[i]
            if signed_distance < 0:
                n = -n
            norm = np.linalg.norm(n)
            if norm < 1e-10:
                # In intersection the unsigned nearest points can coincide.
                if d < margin:
                    raise ClearanceFailure(f"no separating witness for {witness}")
                continue
            pin.computeJointJacobians(r.m, r.d, x)
            grad = np.zeros(len(cols))
            for k, point, sign in ((pair.first, a, 1), (pair.second, b, -1)):
                joint = ck.cm.geometryObjects[k].parentJoint
                if not joint:
                    continue
                J = pin.getJointJacobian(r.m, r.d, joint, pin.LOCAL_WORLD_ALIGNED).reshape(6, r.m.nv)[:, cols]
                offset = point - r.d.oMi[joint].translation
                grad += sign * (n / norm) @ (J[:3] - pin.skew(offset) @ J[3:])
            if contact[t]:
                tcp_j = np.vstack([pin.computeFrameJacobian(r.m, r.d, x, r.tcp[s], pin.LOCAL).reshape(6, r.m.nv)[:, cols] for s in sides])
                grad -= (grad @ np.linalg.pinv(tcp_j)) @ tcp_j
            if grad @ grad < 1e-12:
                if d < margin:
                    raise ClearanceFailure(f"no feasible clearance direction for {witness}")
                continue
            updates[t] = grad * ((margin + .005 - d) / (grad @ grad))
        if not below:
            for s, target in original.items():
                pose = r.tcp_traj({a: q[a][contact] for a in r.arms}, s)
                if np.max(np.linalg.norm(pose[:, :3, 3] - target[:, :3, 3], axis=1)) > .001:
                    raise ClearanceFailure("contact TCP shifted over 1 mm")
            return
        if iteration == 20:
            break
        blend = edited & ~contact
        updates[blend] = gaussian_filter1d(updates, 3., axis=0, mode="nearest")[blend]
        for s in sides:
            proposed = q[s] + updates[:, slices[s]]
            lo, hi = bounds[s]
            if not np.isfinite(proposed).all() or (proposed < lo - 1e-12).any() or (proposed > hi + 1e-12).any():
                raise ClearanceFailure(f"clearance correction exceeds state limits near {witness}")
            q[s] = proposed
    raise ClearanceFailure(f"clearance remains below margin after 20 iterations near {witness}")


def _retarget(rec, W, d, sides, action_bounds=False, blend_space="cartesian"):
    """W: (T,) weight per frame; d: (3,) world offset; sides: arms that get T(t) + W(t) d.
    action_bounds: also bound each IK state so its shifted label A(t) + dq(t + k) stays inside the checker's
    URDF ∪ source-action envelope (a feasibility constraint on the solve; labels are never clipped afterwards).
    blend_space: 'cartesian' (default) or 'joint' (see module docstring)."""
    robot, S, A = rec.robot, rec.state, rec.action
    sp = robot.split(S); q = {s: sp[s].copy() for s in robot.arms}; qn = {s: sp[s].copy() for s in robot.arms}
    TT = {s: robot.tcp_traj({a: sp[a] for a in robot.arms}, s) for s in sides}
    act = W > 1e-9; err = np.zeros((len(S), 2))
    jb = {}
    if blend_space == "joint":                                   # pipeline v1; falls back to cartesian without an exact segment
        for s in sides:
            lo, hi = state_bounds(rec, s, q[s], action_bounds)
            jb[s] = joint_blend_ik(robot, s, TT[s], W, W[:, None] * np.asarray(d, float)[None], q[s], q, lo, hi)
        if any(v is None for v in jb.values()):
            jb = {}
    joint = bool(jb)
    for s in sides:
        if joint:
            qn[s] = jb[s][0]
            continue
        lo, hi = state_bounds(rec, s, q[s], action_bounds)
        for t in np.flatnonzero(act):
            Tt = TT[s][t].copy(); Tt[:3, 3] += W[t] * d
            q0 = qn[s][t - 1] + (q[s][t] - q[s][t - 1]) if t > 0 and act[t - 1] else q[s][t]
            qn[s][t] = ik(robot, s, Tt, q0, {a: q[a][t] for a in robot.arms}, lo[t], hi[t])
        dq = gaussian_filter1d(qn[s] - q[s], 3.0, axis=0, mode="nearest") * act[:, None]
        qn[s] = np.clip(q[s] + dq, lo, hi)
        # exact at contact: where the full offset applies (W = 1), refine the smoothed solution by IK (warm start = smoothed
        # joints, so the correction is the small smoothing residual); blending frames keep the smoothed solution
        for t in np.flatnonzero(W >= 0.999):
            Tt = TT[s][t].copy(); Tt[:3, 3] += W[t] * d
            qn[s][t] = ik(robot, s, Tt, qn[s][t], {a: (qn[a][t] if a in sides else q[a][t]) for a in robot.arms}, lo[t], hi[t], iters=30)
    clearance_repair(rec, qn, sides, act, W >= .999)
    for t in np.flatnonzero(np.any([v[1] for v in jb.values()], 0) if joint else act):  # joint: exact segment only
        robot.fk({a: qn[a][t] for a in robot.arms})
        for s in sides:
            Tt = TT[s][t].copy(); Tt[:3, 3] += W[t] * d; cur = robot.frame(robot.tcp[s])
            err[t, 0] = max(err[t, 0], np.linalg.norm(cur[:3, 3] - Tt[:3, 3]))
            err[t, 1] = max(err[t, 1], np.degrees(np.arccos(np.clip((np.trace(cur[:3, :3].T @ Tt[:3, :3]) - 1) / 2, -1, 1))))
    Sn = S.copy(); An = A.copy(); k = action_lead(S, A); idx = np.minimum(np.arange(len(S)) + k, len(S) - 1)
    for s in sides:
        if s in getattr(robot, "joint_offsets", {}):
            Sn[:, robot.sidx[s]] += qn[s] - q[s]
        else:
            Sn[:, robot.sidx[s]] = qn[s]
        An[:, robot.sidx[s]] = A[:, robot.sidx[s]] + (qn[s] - q[s])[idx]
        # Keep the exact nominal label. Out-of-limit actions must be rejected, never clipped away
        # from the planned future state while retaining its RGB/state supervision.
    return Sn, An, qn, err, k


def object_tracks(rec, qn, moved_obj=None, d=None):
    """per object (T,4,4) world pose for the candidate joints: resting objects stay (or are shifted by d if it is the
    moved object), held objects follow their holder's NEW TCP with the recorded attachment."""
    robot = rec.robot; tracks = []
    for k, o in enumerate(rec.objects):
        P = np.zeros((rec.T, 4, 4)); xi = -1
        for t in range(rec.T):
            h = rec.holder_at(k, t)
            if h == "table":
                P[t] = o["table"].copy()
                if k == moved_obj:
                    P[t][:3, 3] += d
            elif h == "placed":
                P[t] = rec.obj_pose(k, t)
            else:
                robot.fk({a: qn[a][t] for a in robot.arms}); P[t] = robot.frame(robot.tcp[h]) @ _attach(o, rec, h, t)
        tracks.append(P)
    return tracks


def _attach(o, rec, h, t):
    xi = 0
    for (hh, a, b) in o["holder"]:
        if hh in rec.arms:
            if a <= t < b:
                return rec.tool_local(hh, t) @ o["X"][xi]  # X is relative to the corrected tool; callers compose with FK
            xi += 1
        elif hh == "placed":
            xi += 1                                        # X holds one pose per placed segment too (R47 push, R24 regrasp), as in Recon.obj_pose
    raise ValueError("no holder")


def f1_schedule(rec, k):
    o = rec.objects[k]; arm = o["arm"]; tg = o["grasp_frame"]
    p = rec.robot.tcp_from_state(rec.state, arm)[:, :3, 3]
    v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] * rec.ctx.src.fps
    mov = np.flatnonzero(v[: tg - 15] > 0.02); t0 = int(mov[0]) if len(mov) else 0
    nxt = min([e for s in rec.ev for kind in ("closes", "opens") for e in rec.ev[s][kind] if e > tg] + [rec.T])
    win = np.arange(tg + 30, min(tg + 4 * int(rec.ctx.src.fps), nxt - 10))
    if len(win) == 0:
        return None
    tr = int(win[np.argmax(p[win, 2])])
    if not (t0 < tg - 15 and tg + 10 < tr):
        return None
    return {"t_motion": t0, "t_grasp": tg, "t_rejoin": tr, "next_event": int(nxt)}


def f1_plan(rec, k, d, action_bounds=False, blend_space="cartesian"):
    m = f1_schedule(rec, k)
    if m is None:
        return None
    t = np.arange(rec.T, dtype=float); tin, tout = m["t_grasp"] - 15, m["t_grasp"] + 10
    W = np.where(t < tin, smoothstep((t - m["t_motion"]) / (tin - m["t_motion"])), 1.0)
    W = np.where(t > tout, 1 - smoothstep((t - tout) / (m["t_rejoin"] - tout)), W)
    d = np.asarray(d, float); arm = rec.objects[k]["arm"]
    Sn, An, qn, err, lead = _retarget(rec, W, d, [arm], action_bounds, blend_space)
    return {"family": "object_position", "object": rec.objects[k]["name"], "shift_m": d.tolist(), "marks": m, "w": W,
            "state": Sn, "action": An, "q": qn, "ik_err": err, "lead": lead, "moved_arms": [arm],
            "objects": object_tracks(rec, qn, k, d), "edited": (W > 1e-9), "t_rejoin": m["t_rejoin"]}


def f2_schedule(rec, d_interact=0.20, ramp=45):
    arms = rec.arms
    if len(arms) < 2:
        return None
    P = {s: rec.robot.tcp_from_state(rec.state, s)[:, :3, 3] for s in arms}
    dist = np.min([np.linalg.norm(P[a] - P[b], axis=1) for i, a in enumerate(arms) for b in arms[i + 1:]], axis=0)
    close = np.flatnonzero(dist < d_interact)
    if not len(close):
        return None
    t_a, t_b = int(close[0]), int(close[-1])
    grasps_table = [o["grasp_frame"] for o in rec.objects]
    puts = [a for o in rec.objects for (h, a, b) in o["holder"] if h == "placed"]
    t_a = max([t_a] + [g + 10 + ramp for g in grasps_table])
    t_b = min([t_b] + [p_ - 10 - ramp for p_ in puts] + [rec.T - 1 - ramp])
    if t_b - t_a < 10:
        return None
    return {"t_ramp_in": t_a - ramp, "t_window_start": t_a, "t_window_end": t_b, "t_ramp_out_end": t_b + ramp,
            "min_tcp_distance_m": float(dist.min())}


def f2_plan(rec, d, d_interact=0.20, ramp=45, blend_space="cartesian"):
    m = f2_schedule(rec, d_interact, ramp)
    if m is None:
        return None
    t = np.arange(rec.T, dtype=float)
    W = np.minimum(smoothstep((t - m["t_ramp_in"]) / ramp), 1 - smoothstep((t - m["t_window_end"]) / ramp))
    d = np.asarray(d, float)
    Sn, An, qn, err, lead = _retarget(rec, W, d, list(rec.arms), blend_space=blend_space)
    return {"family": "interaction_location", "shift_m": d.tolist(), "marks": m, "w": W, "state": Sn, "action": An, "q": qn,
            "ik_err": err, "lead": lead, "moved_arms": list(rec.arms), "objects": object_tracks(rec, qn),
            "edited": (W > 1e-9), "t_rejoin": m["t_ramp_out_end"]}
