"""Clearance certificate for the serialized joint and payload interpolation."""
import re

import coal
import numpy as np
import pinocchio as pin

from .clearance import Clearance


def pair_margins(clearance, config):
    """Two-edge exceptions apply to local mechanical neighbors only."""
    frames = clearance.robot.m.frames
    geom = clearance.cm.geometryObjects
    links = [g.parentFrame for g in geom]
    parent_of = {}
    for link, frame in enumerate(frames):
        if frame.type != pin.BODY:
            continue
        f = frames[link].parentFrame
        while f and frames[f].type != pin.BODY:
            f = frames[f].parentFrame
        parent_of[link] = f
    margins = np.full(len(clearance.pairs), float(config["free_m"]))
    near = float(config["two_edge_m"])
    if not np.isfinite(margins).all() or not np.isfinite(near) or not 0 < near <= float(config["free_m"]):
        raise ValueError("Require finite positive margins and two_edge_m <= free_m")
    parent = [parent_of[link] for link in links]
    for k, (i, j) in enumerate(clearance.pairs):
        if ((parent[i] == parent[j] and parent[i] != 0) or
                parent_of.get(parent[i]) == links[j] or parent_of.get(parent[j]) == links[i]):
            if clearance.owners[i] == clearance.owners[j] or "B" in (clearance.owners[i], clearance.owners[j]):
                margins[k] = near
    return margins


def skipped_pairs(clearance, config):
    """Pairs with no relative joint, or moved only by one gripper's finger joints, are limited by mechanism, not by edits."""
    skip = np.zeros(len(clearance.pairs), bool)
    if not config.get("skip_gripper_internal"):
        return skip
    m, r = clearance.robot.m, clearance.robot
    def chain(j):
        out = set()
        while j:
            out.add(j)
            j = m.parents[j]
        return out
    chains = [chain(g.parentJoint) for g in clearance.cm.geometryObjects]
    grippers = [{m.getJointId(n) for n in (r.grip.get(s) or {}).get("finger_joints", [])} for s in r.arms]
    for k, (i, j) in enumerate(clearance.pairs):
        path = chains[i] ^ chains[j]
        skip[k] = not path or any(g and path <= g for g in grippers)
    return skip


class SweptClearance:
    """Check the interpolated exported poses using conservative point-motion bounds."""

    def __init__(self, robot, config, objects=()):
        if config.get("object_pairs", True) is False:  # R12: robot pairs only (object proxies are image-footprint boxes)
            objects = ()
        self.geometry = Clearance(robot)
        g = self.geometry
        self.r = robot
        self.margins = pair_margins(g, config)
        source_min = config.get("_source_min_m")  # R12 source_margins: filled by Checker from the source demos
        if source_min:
            names = [o.name for o in g.cm.geometryObjects]
            for k, (i, j) in enumerate(g.pairs):
                d = source_min.get(f"{names[i]} | {names[j]}")
                if d is not None:  # no closer than the real demos came (min(free/two-edge margin, demo minimum - 1 mm))
                    self.margins[k] = max(min(self.margins[k], d - 0.001), 0.0)
        skip = skipped_pairs(g, config)
        robot_pairs = len(g.pairs)
        # Source demos are certified collision-free: bit-identical copied rows keep their recorded robot-robot clearance.
        self.sources_free = bool(config.get("sources_collision_free"))
        # Amendment 1: the intended-contact window starts where the source hand first came within margin of the object.
        self.approach_window = bool(config.get("approach_window"))
        self._windows = (None, {})
        robot_count = g.cm.ngeoms
        self.objects = objects
        self.payload_center = []
        self.payload_radius = []
        self.names = [o.name for o in g.cm.geometryObjects]
        self.finger = {}
        for side in robot.arms:
            names = (robot.grip.get(side) or {}).get("finger_joints", [])
            ids = {robot.m.getJointId(n) for n in names}
            self.finger[side] = {i for i, o in enumerate(g.cm.geometryObjects) if o.parentJoint in ids}
            if config.get("holder_hand"):
                # Intended grasp contact covers the whole hand assembly rigid to the holder's TCP.
                tcp_joint = robot.m.frames[robot.tcp[side]].parentJoint
                self.finger[side] |= {i for i, o in enumerate(g.cm.geometryObjects) if o.parentJoint == tcp_joint}
        pairs = list(map(tuple, g.pairs))
        for k, obj in enumerate(objects):
            dims = np.asarray(obj["dims"], float)
            if not np.isfinite(dims).all() or (dims <= 0).any():
                raise ValueError("Invalid payload proxy dimensions")
            if obj["proxy"] == "cylinder" and len(dims) == 2:
                radius, height = dims
                shape = coal.Cylinder(radius, height)
                extent = np.array([radius, radius, height / 2])
            elif len(dims) == 3:
                shape = coal.Box(*dims)
                extent = dims / 2
            else:
                raise ValueError(f"Unsupported payload proxy {obj['proxy']}")
            name = f"object:{obj['name']}"
            node = robot_count + k
            g.cm.addGeometryObject(pin.GeometryObject(name, 0, 0, pin.SE3.Identity(), shape))
            self.names.append(name)
            centre = np.array([0., 0., extent[2]])
            self.payload_center.append(centre)
            self.payload_radius.append(float(np.linalg.norm(extent) + centre[2]))
            # Include each payload, including its start placement, against the robot and other payloads.
            for other in range(node):
                if g.cm.geometryObjects[other].name in getattr(robot, "ungated", ()):
                    continue
                g.cm.addCollisionPair(pin.CollisionPair(other, node))
                pairs.append((other, node))
            g.centres = np.vstack((g.centres, np.zeros(3)))
            g.halves = np.vstack((g.halves, extent))
        self.margins = np.r_[self.margins, np.full(len(pairs) - len(self.margins), config["free_m"])]
        g.pairs = np.asarray(pairs, int).reshape(-1, 2)
        g.cd = pin.GeometryData(g.cm)
        self.object_pairs = np.arange(robot_pairs, len(pairs))
        self.all_pairs = np.r_[np.flatnonzero(~skip), self.object_pairs].astype(int)
        self.motion = self._motion_matrix()
        # A common ancestor is a common rigid motion, so its contribution cancels in a pair distance.
        a, b = g.pairs.T
        shared = (self.motion[a] > 0) & (self.motion[b] > 0)
        self.pair_motion = np.where(shared, 0, self.motion[a] + self.motion[b])
        self.payload_pairs = np.maximum(g.pairs - robot_count + 1, 0)

    def start_failure(self, state):
        """Exact necessary condition for planners that preserve the first state."""
        if self.sources_free:
            return None
        q = self._configurations(np.asarray(state)[None])[0]
        if not np.isfinite(q).all():
            return dict(reason="invalid_start")
        slack, i = self.geometry.nearest(self.geometry.place(q), self.all_pairs, self.margins)
        if slack < 0:
            return dict(stream="state", frame=0, reason="fixed_start_below_margin",
                        pair=[self.names[k] for k in self.geometry.pairs[i]],
                        margin_m=float(self.margins[i]), sample_clearance_m=float(slack + self.margins[i]))
        return None

    def _motion_matrix(self):
        """Bound the displacement of every geometry point per unit scalar joint motion."""
        g = self.geometry
        m = self.r.m
        coeff = np.zeros((g.cm.ngeoms, m.nq))
        moving = {q for idx in (*self.r.qidx.values(), *self.r.fidx.values()) for q in idx}
        for i, geom in enumerate(g.cm.geometryObjects):
            rad = np.linalg.norm(geom.placement.translation) + np.linalg.norm(np.abs(g.centres[i]) + g.halves[i])
            j = geom.parentJoint
            while j:
                joint = m.joints[j]
                kind = joint.shortname()
                if m.idx_qs[j] not in moving:  # never commanded: q_full holds it at neutral (e.g. mobile-base wheels), so no motion
                    rad += np.linalg.norm(m.jointPlacements[j].translation)
                    j = m.parents[j]
                    continue
                if joint.nq != 1 or joint.nv != 1:
                    raise ValueError(f"Unsupported swept-clearance joint {m.names[j]} ({kind})")
                q = m.idx_qs[j]
                if re.fullmatch(r"JointModelP([XYZ]|rismaticUnaligned)", kind):
                    coeff[i, q] = 1.
                    travel = max(abs(m.lowerPositionLimit[q]), abs(m.upperPositionLimit[q]))
                    if not np.isfinite(travel):
                        raise ValueError("Swept clearance requires bounded prismatic travel")
                    rad += travel + 1e-8
                elif re.fullmatch(r"JointModelR([XYZ]|evoluteUnaligned)", kind):
                    coeff[i, q] = max(rad, 1e-12)
                else:
                    raise ValueError(f"Unsupported swept-clearance joint {m.names[j]} ({kind})")
                rad += np.linalg.norm(m.jointPlacements[j].translation)
                j = m.parents[j]
        return coeff

    def _configurations(self, rows):
        r = self.r
        parts = r.split(np.asarray(rows, dtype=np.float32))
        return np.array([r.q_full({s: parts[s][i] for s in r.arms},
                                   {s: parts["g" + s][i] for s in r.arms if "g" + s in parts})
                         for i in range(len(rows))])

    def _pose_bounds(self, q, poses):
        g = self.geometry
        r = self.r
        pin.updateGeometryPlacements(r.m, r.d, g.cm, g.cd, q)
        for k, p in enumerate(poses):
            centre = p[:3, 3] + p[:3, :3] @ self.payload_center[k]
            g.cd.oMg[g.cm.ngeoms - len(poses) + k] = pin.SE3(p[:3, :3], centre)
        return g.box_bounds()

    def _interval(self, qa, qb, pa, pb, active, detail, depth=0):
        dq = np.abs(qb - qa)
        movement = self.pair_motion @ dq
        pm = []
        poses = []
        for a, b, radius in zip(pa, pb, self.payload_radius):
            rotation = pin.log3(a[:3, :3].T @ b[:3, :3])
            pm.append(np.linalg.norm(b[:3, 3] - a[:3, 3]) + radius * np.linalg.norm(rotation))
            mid = (a + b) / 2
            mid[:3, :3] = a[:3, :3] @ pin.exp3(.5 * rotation)
            poses.append(mid)
        if pm:
            payload_movement = np.r_[0., pm]
            movement += payload_movement[self.payload_pairs].sum(axis=1)
        qm = (qa + qb) / 2
        bounds = self._pose_bounds(qm, poses)
        slack, i = self.geometry.nearest(bounds, active, self.margins + movement / 2 + 1e-8, sign_only=True)
        if slack >= 0:
            return None
        if slack + movement[i] / 2 + 1e-8 < 0 or depth == 8:
            return dict(**detail, pair=[self.names[k] for k in self.geometry.pairs[i]],
                        margin_m=float(self.margins[i]), sample_clearance_m=float(slack + self.margins[i] + movement[i] / 2 + 1e-8),
                        reason="below_margin" if slack + movement[i] / 2 + 1e-8 < 0 else "subdivision_limit")
        return (self._interval(qa, qm, pa, poses, active, detail, depth + 1) or
                self._interval(qm, qb, poses, pb, active, detail, depth + 1))

    def _check(self, q, poses, allowances, stream, copied=None):
        for i in range(len(q) - 1):
            active = self.object_pairs if copied is not None and copied[i] else self.all_pairs
            if not len(active):
                continue
            if allowances:
                # Require the allowance across the whole interval. Uncertainty at a phase boundary
                # cannot exempt a non-grasping link.
                skip = allowances[i] & allowances[i + 1]
                if skip:
                    active = np.array([j for j in active if tuple(self.geometry.pairs[j]) not in skip], int)
            failure = self._interval(q[i], q[i + 1], poses[:, i], poses[:, i + 1], active,
                                     dict(stream=stream, interval=[i, i + 1]))
            if failure:
                return failure
        return None

    def check(self, rec, candidate):
        """Reject if either serialized trajectory lacks a collision clearance certificate."""
        state, action = [self._configurations(candidate[key]) for key in ("state", "action")]
        poses = (np.asarray(candidate["objects"], float).reshape(len(self.objects), len(state), 4, 4) if self.objects
                 else np.zeros((0, len(state), 4, 4)))  # object_pairs off: the candidate still carries its object poses
        rotation = poses[:, :, :3, :3]
        if (len(state) != len(action) or len(state) < 2 or not np.isfinite(poses).all()
                or not np.allclose(np.swapaxes(rotation, -1, -2) @ rotation, np.eye(3), rtol=0., atol=1e-6)
                or not np.allclose(np.linalg.det(rotation), 1., rtol=0., atol=1e-6) or not np.isfinite(state).all() or
                not np.isfinite(action).all()):
            return dict(pass_=False, reason="invalid_trajectory")
        # Prismatic radius bounds are certified over declared limits, including the finger slides.
        for q in (state, action):
            for j, joint in enumerate(self.r.m.joints):
                if j and joint.shortname().startswith("JointModelP"):
                    k = self.r.m.idx_qs[j]
                    if (q[:, k] < self.r.m.lowerPositionLimit[k] - 1e-8).any() or (q[:, k] > self.r.m.upperPositionLimit[k] + 1e-8).any():
                        return dict(pass_=False, reason="prismatic_limit", joint=self.r.m.names[j])
        tau = candidate.get("tau", np.arange(len(state)))
        windows = self.contact_windows(rec) if self.approach_window else {}
        driven = poses.copy()
        allowances = []
        r = self.r
        for t, src in enumerate(tau):
            allowed = set()
            for k, obj in enumerate(self.objects):
                holder = rec.holder_at(k, src)
                for h, (hand, lo, hi) in enumerate(obj["holder"]):
                    lo, hi = windows.get((k, h), (lo, hi))
                    if hand in self.finger and lo - 15 <= src <= hi + 15:
                        node = self.geometry.cm.ngeoms - len(self.objects) + k
                        allowed.update((i, node) for i in self.finger[hand])
                if holder in self.finger:
                    f = r.tcp[holder]
                    pin.framesForwardKinematics(r.m, r.d, state[t])
                    nominal = r.d.oMf[f].inverse().homogeneous
                    pin.framesForwardKinematics(r.m, r.d, action[t])
                    driven[k, t] = r.d.oMf[f].homogeneous @ nominal @ poses[k, t]
            allowances.append(allowed)
        copied = self.copied_intervals(rec, candidate, tau) if self.sources_free else {}
        rejected = (self._check(state, poses, allowances, "state", copied.get("state")) or
                    self._check(action, driven, allowances, "action", copied.get("action")))
        return dict(pass_=not bool(rejected), failure=rejected, pairs=len(self.all_pairs),
                    intervals_per_stream=len(state) - 1, copied_intervals={k: int(v.sum()) for k, v in copied.items()})

    def contact_windows(self, rec):
        """Per (object, hold): the source frames, contiguous with the hold, where the holder hand is within margin."""
        if self._windows[0] is rec:
            return self._windows[1]
        g = self.geometry
        n0 = g.cm.ngeoms - len(self.objects)
        Q = self._configurations(rec.state)
        T = len(Q)
        out = {}
        for k, obj in enumerate(self.objects):
            for h, (hand, lo, hi) in enumerate(obj["holder"]):
                if hand not in self.finger:
                    continue
                idx = np.array([p for p, (i, j) in enumerate(g.pairs) if j == n0 + k and i in self.finger[hand]], int)
                near = np.zeros(T, bool)
                for t in range(T):
                    bounds = self._pose_bounds(Q[t], [rec.obj_pose(x, t) for x in range(len(self.objects))])
                    near[t] = len(idx) > 0 and g.nearest(bounds, idx, self.margins, sign_only=True)[0] < 0
                a, z = int(lo), min(int(hi), T - 1)
                while a > 0 and near[a - 1]:
                    a -= 1
                while z < T - 1 and near[z + 1]:
                    z += 1
                out[(k, h)] = (a, max(z, int(hi)))
        self._windows = (rec, out)
        return out

    @staticmethod
    def copied_intervals(rec, candidate, tau):
        """Per stream: interval i is copied iff rows i and i+1 equal consecutive source rows bit-for-bit in float32."""
        # shortcut: whole-row identity, so an unedited arm is re-gated when the other arm is edited (safe, can only
        # lower yield); upgrade to per-pair joint columns if yield is limited by unedited-arm model error.
        tau = np.asarray(tau, float)
        src = np.rint(tau).astype(int)
        ok = (np.abs(tau - src) < 1e-9) & (src >= 0) & (src < len(rec.state))
        out = {}
        for key, ref in (("state", rec.state), ("action", rec.action)):
            rows = np.asarray(candidate[key], np.float32)
            same = ok.copy()
            same[ok] = (rows[ok] == np.asarray(ref, np.float32)[src[ok]]).all(axis=1)
            out[key] = same[:-1] & same[1:] & (np.diff(src) == 1)
        return out
