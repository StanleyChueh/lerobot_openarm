"""Dense point sampling of the URDF visual meshes + a GPU two-pass point-splat z-buffer (no simulator, no physics)."""
from __future__ import annotations
import numpy as np, torch
from .robot import read_mesh


def sample_mesh(V, spacing, rng):
    tri = V.reshape(-1, 3, 3)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = int(max(200, area.sum() / spacing ** 2))
    k = rng.choice(len(tri), size=n, p=area / area.sum()); r1, r2 = rng.random(n), rng.random(n); s = np.sqrt(r1)
    a, b, c = 1 - s, s * (1 - r2), s * r2
    return a[:, None] * tri[k, 0] + b[:, None] * tri[k, 1] + c[:, None] * tri[k, 2]


class Geometry:
    """robot visual geometries (one part per geometry) sampled every `spacing` metres."""
    def __init__(self, robot, device="cuda:0", spacing=0.0015):
        rng = np.random.default_rng(0); self.robot, self.dev, self.spacing = robot, device, spacing; self._tri = None
        pts, gid = [], []
        for i, g in enumerate(robot.vis.geometryObjects):
            P = sample_mesh(read_mesh(g.meshPath) * g.meshScale, spacing, rng); pts.append(P); gid.append(np.full(len(P), i))
        self.side = list(robot.geom_arm); self.ng = len(pts)
        self.local = torch.tensor(np.concatenate(pts), dtype=torch.float32, device=device)
        self.gid = torch.tensor(np.concatenate(gid), dtype=torch.long, device=device)

    def placements(self, q, g):
        self.robot.fk(q, g)
        return np.stack([M.homogeneous for M in self.robot.vd.oMg])

    def world(self, Ms):
        return world_blocks(self, Ms)

    def near_points(self, Ms, cam, px=1.0, max_points=4_000_000):
        """R17 v3.3: extra surface points, about `px` pixels apart in `cam`, on the triangles so close to the camera that
        the fixed sampling (`spacing`) lands more than 2 px apart there (a wrist camera's own finger at 8-10 cm: 3 mm ->
        ~24 px, which a 3x3 splat renders as scattered dots). Returns (points (n, 3), geometry ids (n,)); empty when
        nothing is that close, so far views are unchanged."""
        if self._tri is None:                    # triangle soups, loaded on first use
            tri, tg = [], []
            for i, g in enumerate(self.robot.vis.geometryObjects):
                V = (read_mesh(g.meshPath) * g.meshScale).reshape(-1, 3, 3); tri.append(V); tg.append(np.full(len(V), i))
            self._tri = (torch.tensor(np.concatenate(tri), dtype=torch.float32, device=self.dev), torch.tensor(np.concatenate(tg), dtype=torch.long, device=self.dev))
        V, tg = self._tri; M = torch.tensor(Ms, dtype=torch.float32, device=self.dev)[tg]
        Vw = torch.einsum("nij,nkj->nki", M[:, :3, :3], V) + M[:, None, :3, 3]          # (n, 3 vertices, 3)
        R, t = _cam_rt(cam, self.dev)
        c = (Vw - t) @ R; z = c[..., 2]; f = float(cam.K[0, 0])
        u = f * c[..., 0] / z.clamp(min=1e-3) + float(cam.K[0, 2]); v = float(cam.K[1, 1]) * c[..., 1] / z.clamp(min=1e-3) + float(cam.K[1, 2])
        zmin = z.min(1).values
        near = (zmin > 0.05) & (f * self.spacing / zmin.clamp(min=1e-3) > 2.0) & (u.max(1).values >= 0) & (u.min(1).values < cam.W) & (v.max(1).values >= 0) & (v.min(1).values < cam.H)
        if not near.any():
            return torch.zeros((0, 3), device=self.dev), torch.zeros((0,), dtype=torch.long, device=self.dev)
        Vn, gn, zn = Vw[near], tg[near], zmin[near]
        area = 0.5 * torch.linalg.norm(torch.cross(Vn[:, 1] - Vn[:, 0], Vn[:, 2] - Vn[:, 0], dim=1), dim=1)
        n = torch.ceil(area * (f / (zn * px)) ** 2).long().clamp(min=1)
        if int(n.sum()) > max_points:            # shortcut: uniform thinning past the cap (never hit by a wrist finger, ~1e5)
            n = torch.ceil(n.float() * max_points / float(n.sum())).long()
        k = torch.repeat_interleave(torch.arange(len(n), device=self.dev), n)
        g_ = torch.Generator(device=self.dev).manual_seed(0); r1 = torch.rand(len(k), device=self.dev, generator=g_); r2 = torch.rand(len(k), device=self.dev, generator=g_)
        sq = torch.sqrt(r1); w = torch.stack([1 - sq, sq * (1 - r2), sq * r2], 1)
        return torch.einsum("nk,nki->ni", w, Vn[k]), gn[k]


_RT = {}


def _cam_rt(cam, dev):
    """cam.R, cam.t as float32 tensors on dev, cached by value (speed R3-3: was a new host->device copy on every call; same values)."""
    R, t = np.asarray(cam.R), np.asarray(cam.t); k = (R.tobytes(), R.dtype.str, R.shape, t.tobytes(), t.dtype.str, t.shape, str(dev))
    if k not in _RT:
        _RT[k] = (torch.tensor(R, dtype=torch.float32, device=dev), torch.tensor(t, dtype=torch.float32, device=dev))
    return _RT[k]


def world_blocks(obj, Ms):
    """obj.local placed by Ms[obj.gid]. Speed, bit-identical to gathering M[gid]: points are stored in one block per geometry,
    so each block takes its placement as a broadcast instead of a 6 M x 4 x 4 gathered copy (Aloha 7.5 -> 3.7 ms per frame)."""
    M = Ms if torch.is_tensor(Ms) else torch.tensor(Ms, dtype=torch.float32, device=obj.dev)   # R3-3: lookup passes its cached tensor
    if getattr(obj, "_off", None) is None or obj._off[-1] != len(obj.gid):
        assert bool((obj.gid[1:] >= obj.gid[:-1]).all()), "world needs one contiguous block per geometry"
        obj._off = np.r_[0, np.cumsum(torch.bincount(obj.gid).tolist())]
    out = torch.empty_like(obj.local)
    for g in range(len(obj._off) - 1):
        a, b = int(obj._off[g]), int(obj._off[g + 1])
        if b > a:
            out[a:b] = torch.einsum("nij,nj->ni", M[g, :3, :3].expand(b - a, 3, 3), obj.local[a:b]) + M[g, :3, 3]
    return out


def _tie_min_index(pix, jj, n, dev):
    """Point id per pixel among the points at that pixel's minimum depth; -1 where none. Exact depth ties take the LOWEST
    point index (integer scatter-min, order-independent). Was `out[pix] = jj`: duplicate indices let the GPU keep any of
    the tied writes, so a few pixels changed run to run and between GPUs (speed/det_fix/confirm_tie.log)."""
    big = torch.iinfo(torch.long).max; out = torch.full((n,), big, dtype=torch.long, device=dev)
    out.scatter_reduce_(0, pix, jj, reduce="amin"); out[out == big] = -1
    return out


def _min_depth(Pw, cam, foot, dev):
    """speed: the depth plane of _splat(..., foot) without the per-offset scatter. Every point is written once at its centre
    pixel of a canvas padded by `foot`, then a (2 foot + 1)^2 min-pool: pixel p gets the minimum depth over the points whose
    centre lies within `foot` of p - the same set and the same minimum as scattering each point to all its offsets."""
    H, W = cam.H, cam.W
    R, t = _cam_rt(cam, dev)
    c = (Pw - t) @ R; z = c[:, 2]; K = cam.K
    u = K[0, 0] * c[:, 0] / z + K[0, 2]; v = K[1, 1] * c[:, 1] / z + K[1, 2]
    ui, vi = torch.round(u).long(), torch.round(v).long()
    m = (z > 0.05) & (ui >= -foot) & (ui < W + foot) & (vi >= -foot) & (vi < H + foot)
    Wp, Hp = W + 2 * foot, H + 2 * foot
    canvas = torch.full((Hp * Wp,), float("inf"), device=dev)
    canvas.scatter_reduce_(0, (vi[m] + foot) * Wp + (ui[m] + foot), z[m], reduce="amin")
    pooled = -torch.nn.functional.max_pool2d(-canvas.view(1, 1, Hp, Wp), 2 * foot + 1, 1)
    return pooled.view(H, W)


def _splat_prior(Pw, ids, cam, foot, prior, dev):
    """speed: _splat(..., foot, prior) as centre scatter + min-pool. Pixel p keeps the points within `foot` whose depth is
    <= prior[p] + 0.01; they exist iff the footprint minimum m(p) passes that test (prior <= m always), and then the depth
    is m(p). The point id is one point attaining m(p) (the original keeps any point within 1e-7 of it: a tie either way)."""
    H, W = cam.H, cam.W
    R, t = _cam_rt(cam, dev)
    c = (Pw - t) @ R; z = c[:, 2]; K = cam.K
    u = K[0, 0] * c[:, 0] / z + K[0, 2]; v = K[1, 1] * c[:, 1] / z + K[1, 2]
    ui, vi = torch.round(u).long(), torch.round(v).long()
    m = (z > 0.05) & (ui >= -foot) & (ui < W + foot) & (vi >= -foot) & (vi < H + foot)
    Wp, Hp = W + 2 * foot, H + 2 * foot; pix = (vi[m] + foot) * Wp + (ui[m] + foot); zz = z[m]; jj = torch.nonzero(m)[:, 0]
    canvas = torch.full((Hp * Wp,), float("inf"), device=dev); canvas.scatter_reduce_(0, pix, zz, reduce="amin")
    win = zz == canvas[pix]; pc = _tie_min_index(pix[win], jj[win], Hp * Wp, dev)
    neg, idx = torch.nn.functional.max_pool2d(-canvas.view(1, 1, Hp, Wp), 2 * foot + 1, 1, return_indices=True)
    mn = (-neg).view(H, W); idx = idx.view(H, W)
    ok = torch.isfinite(mn) & (mn <= prior + 0.01)
    depth = torch.where(ok, mn, torch.full_like(mn, float("inf"))); point = torch.where(ok, pc[idx], torch.full_like(idx, -1))
    lab = torch.full_like(point, -1); has = point >= 0; lab[has] = ids[point[has]]
    return depth, lab, point


def splat(Pw, ids, cam, foot=1, dev="cuda:0", hole_fill=True):
    if hole_fill:
        dc = _min_depth(Pw, cam, 2, dev)
        d, lab, pt = _splat_prior(Pw, ids, cam, foot, dc, dev)
        return fill_holes(d, lab, pt, ids)
    return _splat(Pw, ids, cam, foot, dev)


def _splat(Pw, ids, cam, foot=1, dev="cuda:0", prior=None):
    H, W = cam.H, cam.W
    R, t = _cam_rt(cam, dev)
    c = (Pw - t) @ R; z = c[:, 2]; K = cam.K
    u = K[0, 0] * c[:, 0] / z + K[0, 2]; v = K[1, 1] * c[:, 1] / z + K[1, 2]
    ok = z > 0.05; ui, vi = torch.round(u).long(), torch.round(v).long(); idx = torch.arange(len(Pw), device=dev)
    us, vs, zs, js = [], [], [], []
    for du in range(-foot, foot + 1):
        for dv in range(-foot, foot + 1):
            uu, vv = ui + du, vi + dv; m = ok & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            us.append(uu[m]); vs.append(vv[m]); zs.append(z[m]); js.append(idx[m])
    uu, vv, zz, jj = torch.cat(us), torch.cat(vs), torch.cat(zs), torch.cat(js); pix = vv * W + uu
    if prior is not None:
        keep = zz <= prior.view(-1)[pix] + 0.01; pix, zz, jj = pix[keep], zz[keep], jj[keep]
    depth = torch.full((H * W,), float("inf"), device=dev); depth.scatter_reduce_(0, pix, zz, reduce="amin")
    win = zz <= depth[pix] + 1e-7
    point = _tie_min_index(pix[win], jj[win], H * W, dev)
    lab = torch.full((H * W,), -1, dtype=torch.long, device=dev); has = point >= 0; lab[has] = ids[point[has]]
    return depth.view(H, W), lab.view(H, W), point.view(H, W)


def fill_holes(d, lab, pt, ids, it=2):
    H, W = d.shape
    for _ in range(it):
        empty = pt < 0
        if not empty.any():
            break
        dp = torch.nn.functional.pad(d[None, None], (1, 1, 1, 1), value=float("inf"))
        pp = torch.nn.functional.pad(pt[None, None].float(), (1, 1, 1, 1), value=-1)
        D = torch.nn.functional.unfold(dp, 3).view(9, H, W); P = torch.nn.functional.unfold(pp, 3).view(9, H, W)
        n = (P >= 0).sum(0); best = D.argmin(0); cand = torch.gather(P, 0, best[None])[0].long()
        m = empty & (n >= 5) & (cand >= 0)
        pt = torch.where(m, cand, pt); d = torch.where(m, torch.gather(D, 0, best[None])[0], d)
    lab = torch.full_like(pt, -1); has = pt >= 0; lab[has] = ids[pt[has]]
    return d, lab, pt
