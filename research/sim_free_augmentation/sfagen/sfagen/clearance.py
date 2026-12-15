"""URDF topology and exact nearest nonadjacent collision meshes."""
import numpy as np
import pinocchio as pin


class Clearance:
    def __init__(self, robot, include_ungated=False):
        self.robot = robot
        self.cm = robot.col.copy()
        self.cm.removeAllCollisionPairs()
        geoms = self.cm.geometryObjects
        def parent_link(frame_id):
            parent = robot.m.frames[frame_id].parentFrame
            while parent and robot.m.frames[parent].type != pin.BODY:
                parent = robot.m.frames[parent].parentFrame
            return parent

        parent = [parent_link(g.parentFrame) for g in geoms]
        ungated = set() if include_ungated else getattr(robot, "ungated", set())
        self.groups = {"body": [], "inter": [], "self": []}
        self.owners = [robot.joint_owner(g.parentJoint) for g in geoms]
        for i, a in enumerate(geoms):
            for j in range(i + 1, len(geoms)):
                b = geoms[j]
                s, t = self.owners[i], self.owners[j]
                if (s == t == "B" or a.name in ungated or b.name in ungated or a.parentFrame == b.parentFrame or
                        a.parentFrame == parent[j] or b.parentFrame == parent[i]):
                    continue
                group = "body" if "B" in (s, t) else "inter" if s != t else "self"
                self.groups[group].append(len(self.cm.collisionPairs))
                self.cm.addCollisionPair(pin.CollisionPair(i, j))
        self.cd = pin.GeometryData(self.cm)
        centres, halves = [], []
        for g in geoms:
            g.geometry.computeLocalAABB()
            box = g.geometry.aabb_local
            centres.append((box.max_ + box.min_) / 2)
            halves.append((box.max_ - box.min_) / 2)
        self.centres, self.halves = np.array(centres), np.array(halves)
        self.pairs = np.array([(p.first, p.second) for p in self.cm.collisionPairs], int).reshape(-1, 2)
        self.groups = {k: np.asarray(v, int) for k, v in self.groups.items()}

    def place(self, q):
        r = self.robot
        pin.updateGeometryPlacements(r.m, r.d, self.cm, self.cd, q)
        return self.box_bounds()

    def box_bounds(self):
        centre = np.array([M.rotation @ c + M.translation for M, c in zip(self.cd.oMg, self.centres)])
        half = np.array([abs(M.rotation) @ h for M, h in zip(self.cd.oMg, self.halves)])
        lo, hi = centre - half, centre + half
        a, b = self.pairs.T
        bounds = np.linalg.norm(np.maximum(0, np.maximum(lo[a] - hi[b], lo[b] - hi[a])), axis=1)
        bounds[bounds <= 1e-12] = -np.inf
        return bounds

    def nearest(self, bounds, indices, target=None, sign_only=False):
        """minimum (distance - target) over the pairs `indices` and its pair. sign_only (speed, swept certificate): once the best
        value found is >= 0 and every remaining lower bound is >= 0, the minimum is known to be >= 0 and the search stops (the
        returned value is then >= 0 but may exceed the minimum); a negative minimum is always searched to the end, as before.
        speed J: in sign_only mode a cheaper collision test first proves 'all pairs clear' when it can (see _all_clear)."""
        if target is not None:
            bounds = bounds - target
        if sign_only and self.margin_eps is not None and self._all_clear(bounds, indices, target):
            return np.inf, -1          # every pair is farther than its target: the minimum is >= 0 (callers use only the sign)
        best, winner = np.inf, -1
        for i in indices[np.argsort(bounds[indices], kind="stable")]:
            if bounds[i] > best + 1e-12 or (sign_only and best >= 0 and bounds[i] >= 0):
                break
            distance = pin.computeDistance(self.cm, self.cd, int(i)).min_distance
            if not np.isfinite(distance):
                raise ValueError("Nonfinite mesh distance")
            if target is not None:
                distance -= target[i]
            if distance < best:
                best, winner = distance, int(i)
        return best, winner

    margin_eps = 1e-4   # speed J; None = always the exact search

    def _all_clear(self, bounds, indices, target):
        """speed J: a collision test with security margin target + margin_eps on every pair whose box bound is below its target
        (the pairs the exact search would measure). True only if none collides, i.e. every distance > target + 1e-4 m; any
        collision or borderline pair returns False and the caller runs the unchanged exact search (same minimum and pair).
        0 disagreements in 77,872 pair queries on open_laptop (speed/s5_profile/jbench); collision ~2x cheaper than distance."""
        for i in indices[bounds[indices] < 0]:
            req = self.cd.collisionRequests[int(i)]
            req.security_margin = float((target[i] if target is not None else 0.0) + self.margin_eps); req.enable_contact = False
            if pin.computeCollision(self.cm, self.cd, int(i)):
                return False
        return True

    def series(self, stream, groups=("body",)):
        r = self.robot
        parts = r.split(stream)
        distances = np.empty((len(stream), len(groups)))
        winners = np.empty(distances.shape, dtype=int)
        for t in range(len(stream)):
            q = r.q_full({a: parts[a][t] for a in r.arms},
                         {a: parts["g" + a][t] for a in r.arms if "g" + a in parts})
            bounds = self.place(q)
            for j, group in enumerate(groups):
                distances[t, j], winners[t, j] = self.nearest(bounds, self.groups[group])
        return distances, winners

    def body_gate(self, state, action, ref_state, ref_action, edited, margin, tau=None, lead=0):
        result = {}
        for key, x, ref in (("state", state, ref_state), ("action", action, ref_action)):
            # Command lead may edit an earlier frame than the state edit window.
            mask = edited | np.any(x != ref, axis=1)
            if tau is not None:
                # The replay reference already contains clock edits, including changes to earlier commands.
                clock_edit = np.asarray(tau) != np.arange(len(x))
                mask |= clock_edit
                if key == "action":
                    future = np.minimum(np.arange(len(x)) + lead, len(x) - 1)
                    mask |= clock_edit[future]
            planned = x[mask]
            distances, _ = self.series(planned)
            # Candidate arrays are stored as float32. Enforce the same margin after serialization.
            stored = planned.astype(np.float32)
            if not np.array_equal(stored, planned):
                emitted, _ = self.series(stored)
                distances = np.minimum(distances, emitted)
            minimum = float(np.min(distances)) if len(distances) else None
            result[key] = dict(edited_frames=int(mask.sum()), min_m=minimum,
                               below=int(np.count_nonzero(distances < margin)))
        # All remaining rows equal their source bit-for-bit in joint coordinates.
        result["pass"] = all(result[key]["below"] == 0 for key in ("state", "action"))
        return result

    def fixed_pivot_bound(self):
        """Triangle inequality gives a global upper bound on the minimum body clearance."""
        self.place(pin.neutral(self.robot.m))
        witnesses = []
        for index in self.groups["body"]:
            i, j = map(int, self.pairs[index])
            if self.owners[i] != "B":
                i, j = j, i
            fixed, arm = (self.cm.geometryObjects[k] for k in (i, j))
            jid = arm.parentJoint
            if fixed.parentJoint or self.robot.m.parents[jid] or self.robot.m.joints[jid].shortname() not in (
                    "JointModelRX", "JointModelRY", "JointModelRZ", "JointModelRevoluteUnaligned"):
                continue
            pivot = self.robot.d.oMi[jid].translation
            evidence = []
            for k in (i, j):
                geo = self.cm.geometryObjects[k].geometry
                if not hasattr(geo, "vertices"):
                    break
                vertices = np.asarray(geo.vertices())
                M = self.cd.oMg[k]
                world = vertices @ M.rotation.T + M.translation
                radii = np.linalg.norm(world - pivot, axis=1)
                v = int(radii.argmin())
                evidence.append(dict(vertex=v, point_neutral_m=world[v].tolist(), radius_m=float(radii[v])))
            if len(evidence) == 2:
                witnesses.append(dict(pair=[fixed.name, arm.name], joint=self.robot.m.names[jid], pivot_m=pivot.tolist(),
                                      witnesses=evidence, upper_bound_m=sum(p["radius_m"] for p in evidence)))
        return min(witnesses, key=lambda p:p["upper_bound_m"]) if witnesses else None
