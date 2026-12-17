"""Mesh-guided forward warping (MGW) of real pixels, robot- and task-agnostic. Port of render_v4/mgw.py (MGWForward)
to any URDF robot and any number of objects. Per output frame (source frame j, target joints / object poses):
 1 moved parts       robot geometries / objects whose projection moves >= 0.5 px
 2 background        source pixels of moved parts (robust masks, dilated 7 px, never over static robot pixels) are
                     replaced by the clean plate, optionally relit to frame j (normalised-convolution log-ratio)
 3 forward 3-D flow  every real pixel of a moved part gets a 3-D point from the z-buffered mesh / proxy depth and is
                     moved by its part's rigid motion; z-tested, splatted to 4 neighbours; pinholes closed (5x5)
 4 new surfaces      target silhouette pixels (eroded tm_erode) not reached are looked up in source frames j +- 3k
 5 holes             part-aware fill from the same part's warped pixels, else Telea inpainting
 6 clean-up          3x3 median despeckle, 1-px anti-aliasing
Robust masks: per arm/object, the mesh/proxy silhouette U plate-difference foreground within 12 px of it.
No generative model, no simulator."""
from __future__ import annotations
import cv2, numpy as np, torch
import torch.nn.functional as Fnn
from . import mesh
from .recon import interp_rows

BORROW = [d for k in range(1, 16) for d in (-3 * k, 3 * k)]


def _nearest(okn, W):
    _, lbl = cv2.distanceTransformWithLabels((~okn).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(okn); idx_of = np.zeros(lbl.max() + 1, np.int64); idx_of[lbl[ys, xs]] = ys * W + xs
    return idx_of[lbl]


def _illum(img, plate, p):
    """R48: illumination-only change (Horprasert et al. 1999 brightness/chromaticity distortion): every channel scaled by
    about the same factor within [lo, hi] (cast shadows of the moving robot, or a plate that holds a shadow the frame lacks)."""
    if not p:
        return np.zeros(img.shape[:2], bool)
    lo, hi, sp = p; r = (img.astype(np.float32) + 8) / (plate.astype(np.float32) + 8); br = r.mean(2)
    return (br > lo) & (br < hi) & ((r.max(2) - r.min(2)) < sp * br)


def _small_holes(m, amax):
    """enclosed background components of mask m (4-connected, < amax px, not touching the border)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    H, W = m.shape
    ok = (st[:, 4] < amax) & (st[:, 0] > 0) & (st[:, 1] > 0) & (st[:, 0] + st[:, 2] < W) & (st[:, 1] + st[:, 3] < H); ok[0] = False
    return ok[lab] & ~m


def _pushpull(D, known):
    """R50: fill D (C,H,W) where known is False by a push-pull pyramid (Gortler et al. 1996): coarse averages of the known
    values, pulled back to the finer level wherever that level has no data. Known values are kept exactly."""
    w = known.float()[None]; levels = [(D * w, w)]
    while min(levels[-1][1].shape[-2:]) > 2:
        a, b = levels[-1]; levels.append((Fnn.avg_pool2d(a[None], 2, ceil_mode=True)[0], Fnn.avg_pool2d(b[None], 2, ceil_mode=True)[0]))
    val = levels[-1][0] / levels[-1][1].clamp(min=1e-6)
    for a, b in reversed(levels[:-1]):
        up = Fnn.interpolate(val[None], size=a.shape[-2:], mode="bilinear", align_corners=False)[0]
        val = torch.where(b > 1e-6, a / b.clamp(min=1e-6), up)
    return val


def _box(mask, m, H, W):
    ys = np.flatnonzero(mask.any(1)); xs = np.flatnonzero(mask.any(0))
    return max(ys[0] - m, 0), min(ys[-1] + m + 1, H), max(xs[0] - m, 0), min(xs[-1] + m + 1, W)


def r60_plate(rec, cfg):
    """R60 plate (Amendment 4/4b): own plate; R59 B where this demo never saw the pixel free (D = its free median is NaN) or
    where B agrees with D locally (15 px box mean of max-channel |B - D| <= 12); the same-demo vacated plate V inside each
    object's start footprint where observed.
    -> (plate float32 (H, W, 3), trusted (H, W) bool = V or agreeing B)."""
    from .vacated_plate import footprint, vacated_plate
    own = getattr(rec, "plate_own", rec.plate).astype(np.float32); P = own.copy(); trust = np.zeros(own.shape[:2], bool); gk = {}
    fill = np.zeros_like(trust)
    if cfg.get("rig_background"):   # 4b: the own plate is evidence only where this demo saw the pixel free (D finite)
        from pathlib import Path
        from .rig_background import demo_free_median
        B = np.load(cfg["rig_background"]).astype(np.float32); okB = np.isfinite(B[..., 0])
        pf = Path(cfg["rig_background"]).parent / "rigbg_parts" / f"{rec.ctx.config_path.stem}_ep{rec.e}.npy"
        if cfg.get("geo_free_median"):   # R61: D excludes URDF robot + object silhouettes (SAM misses never enter it);
            from .vacated_plate import geo_free_median   # D is the plate where it disagrees with B; B there is untrusted
            r61 = {"min_frac": 0, "robot_dil": 61}   # R61: URDF arm margin 61 px (its silhouette lags a moving arm)
            gk = {**r61, **cfg.get("geo_V", {})}; D = geo_free_median(rec, **{**r61, **cfg.get("geo_D", {})}); seen = np.isfinite(D[..., 0]); d = np.where(seen, np.abs(B - D).max(2), 0); d[~okB] = 255
            agree = okB & (cv2.blur(d, (15, 15)) <= 12); P[seen] = D[seen]; useB = agree | (okB & ~seen)
            P[useB] = B[useB]; trust |= agree & seen; fill = okB & ~seen   # B as a hole fill: no evidence from this demo
        else:
            D = np.load(pf).astype(np.float32) if pf.exists() else demo_free_median(rec)
            seen = np.isfinite(D[..., 0]); d = np.where(seen, np.abs(B - D).max(2), 0); d[~okB] = 255
            agree = okB & ((cv2.blur(d, (15, 15)) <= 12) | ~seen); P[agree] = B[agree]; trust |= agree
    fa = (rec.fw or (0, rec.T))[0]; v_all = np.zeros_like(trust)
    for k in range(len(rec.objects)):
        V, _ = vacated_plate(rec, fa, [k], footprint(rec, fa, [k]), **(gk if cfg.get("geo_free_median") else {}))
        v = np.isfinite(V[..., 0]) & ~v_all
        P[v] = V[v]; v_all |= v
    oz = np.zeros_like(trust)   # moved objects' own start zone (mesh silhouette U SAM mask, small dilation): keep B there
    for k in range(len(rec.objects)):   # for mask growth, so object parts SAM missed are still caught (click_alarmclock R0)
        oz |= footprint(rec, fa, [k], int(cfg.get("mask_obj_dil", 31)))
    rec.__dict__["plate_fill"] = (fill & ~v_all & ~oz) if cfg.get("geo_free_median") else np.zeros_like(trust)
    if cfg.get("trust_fill_oz"):   # dev: B fill in a moved object's own start zone feeds the effect mask (R59 there): the only
        trust |= fill & oz   # demo evidence at a spot the object never leaves is the object itself (grab_roller LR4, place_fan L8)
    return P, trust | v_all


def _nanmedian_pool(P):
    """np.nanmedian(P, 0), same values, without numpy raising one RuntimeWarning per all-NaN slice (speed I: ~11 s per demo)."""
    out = np.full(P.shape[1:], np.nan, P.dtype); has = ~np.isnan(P).all(0)
    out[has] = np.nanmedian(P[:, has], 0)
    return out


def _nanmedian0(st, rows, chunk=1 << 15):
    """torch.nanmedian(st[rows].float(), 0).values computed per block of points (columns): a median selects an element per
    column, so the result is identical; the peak memory is one block instead of the whole float copy (S2o: CUDA OOM with
    several workers per GPU in the photometric lag)."""
    out = torch.empty(st.shape[1:], dtype=torch.float32, device=st.device)
    for a in range(0, st.shape[1], chunk):
        x = st[:, a:a + chunk] if rows is None else st[rows, a:a + chunk]
        out[a:a + chunk] = torch.nanmedian(x.float(), 0).values
    return out


class Renderer:
    def __init__(self, rec, device="cuda:0", cfg=None):
        # object_erode None: objects share tm_erode; object_texture False: no per-point colour atlas (both = old behaviour)
        cfg = {"tm_erode": 21, "despeckle": True, "part_fill": True, "plate_adapt": 10, "object_erode": None, "object_texture": False, "object_mask_grow": None,
               "robot_texture": False, "robot_texture_erode": 3, **(cfg or {})}   # R16 robot_texture: per-point arm colour bank
        self.cfg, self.rec, self.dev = cfg, rec, device
        self.robot, self.cam = rec.robot, rec.cam; self.H, self.W = rec.H, rec.W
        self.G = mesh.Geometry(self.robot, device=device)
        loc, gid = [self.G.local], [self.G.gid]
        self.K = len(rec.objects); self.OBJ0 = self.G.ng
        for k, o in enumerate(rec.objects):
            P = torch.tensor(o["points"], dtype=torch.float32, device=device); loc.append(P)
            gid.append(torch.full((len(P),), self.OBJ0 + k, dtype=torch.long, device=device))
        self.local = torch.cat(loc); self.gid = torch.cat(gid)
        self.cats = list(rec.arms) + [f"obj{k}" for k in range(self.K)]                 # mask categories
        assert len(self.cats) < 127, "S4k: category maps are stored as int8"
        cat_of = [self.cats.index(s) if s in self.cats else -1 for s in self.G.side] + [len(rec.arms) + k for k in range(self.K)]
        self.cat_of = np.array(cat_of); self.cat_of_t = torch.tensor(self.cat_of, device=device)
        self.movable = torch.tensor(self.cat_of >= 0, device=device)
        self.Fd = torch.tensor(rec.F, device=device); self.plate = torch.tensor(rec.plate, dtype=torch.float32, device=device)
        self.rig_bg = None
        if cfg.get("rig_background"):   # R59: cross-demo empty table as the plate, iff consistent with this demo
            from .rig_background import consistency
            B = np.load(cfg["rig_background"]); c = consistency(B, getattr(rec, "plate_own", rec.plate)); self.rig_bg_consistency = c
            if c <= float(cfg.get("rig_background_tol", 6.0)):
                self.rig_bg = B; ok = np.isfinite(B[..., 0])
                self.plate = torch.tensor(np.where(ok[..., None], B, rec.plate.astype(np.float32)), dtype=torch.float32, device=device)
        if cfg.get("vacated_plate"):   # R60: replaces R59's whole-image gate
            P, trust = r60_plate(rec, cfg)
            self.plate = torch.tensor(P, dtype=torch.float32, device=device)
            self.rig_bg = np.where(trust[..., None], P, np.nan).astype(np.float32)   # effect mask only where the plate is trusted
            rec.__dict__.setdefault("plate_own", rec.plate)   # mask growth diffs the same plate, except (R61) where it is
            Pm = np.where(rec.plate_fill[..., None], rec.plate_own, P) if cfg.get("mask_own_fill", True) else P   # only a B hole fill:
            rec.plate = Pm.clip(0, 255).astype(np.uint8)   # a wrong fill there would grow masks over visible scenery (pad R4)
        # speed S6: source frames stay on the device (one copy; M4: no second host copy, 0.56 GB per 650-frame demo)
        self._R = torch.tensor(self.cam.R, dtype=torch.float32, device=device); self._t = torch.tensor(self.cam.t, dtype=torch.float32, device=device)
        self._cache = {}; self._atlas = None; self._ratlas = None; self.last_prov = None

    def atlas(self, exclude=None, step=6):
        """Per object-proxy-point colour: median over every `step`-th source frame in which the point is visible (z-test,
        same point label, inside its object's robust mask), skipping frames in `exclude`. NaN where never seen."""
        if self._atlas is None:
            idx = torch.nonzero(self.gid >= self.OBJ0)[:, 0]; labs = self.gid[idx]; self._atlas = (idx, {})
            for j in range(0, self.rec.T, step):
                rgb, v = self.lookup(j, lambda Ms: self.world(Ms)[idx], labs, tol=0.01)
                self._atlas[1][j] = torch.where(v[:, None], rgb, torch.full_like(rgb, float("nan")))
        idx, cols = self._atlas
        use = [c for j, c in cols.items() if exclude is None or not (exclude[0] <= j <= exclude[1])]
        A = torch.full((len(self.local), 3), float("nan"), device=self.dev); A[idx] = torch.nanmedian(torch.stack(use), 0).values
        return A

    def _overhang(self):
        """R65 (sfagen/objcheck.py rule): bool per proxy point, True for object points seen >= 2x unoccluded on non-object pixels
        and more often than on their object. Computed once per demo (every 6th frame)."""
        if getattr(self, "_ovh", None) is None:
            from .objcheck import point_evidence, overhang_points
            idx = torch.nonzero(self.gid >= self.OBJ0)[:, 0]; a, b = point_evidence(self, idx)
            self._ovh = torch.zeros(len(self.local), dtype=torch.bool, device=self.dev); self._ovh[idx] = torch.tensor(overhang_points(a, b), device=self.dev)
        return self._ovh

    def robot_atlas(self, exclude=None, step=4):
        """R16: per robot-surface-point colour = median over every `step`-th source frame of this episode in which the point is
        visible (z-test, same part label, inside the arm's robust mask). Fills target arm pixels that forward warping and the
        +-45-frame look-up could not reach (surfaces turned toward the camera, parts out of view in the source frame, thin parts
        lost to the tm_erode erosion). NaN where never seen."""
        if self._ratlas is None:                         # (frames, colour stack, point index, median over all frames)
            idx = torch.nonzero((self.gid < self.OBJ0) & self.movable[self.gid])[:, 0]; labs = self.gid[idx]; js = list(range(0, self.rec.T, step)); cols = []
            for j in js:
                rgb, v = self.lookup(j, lambda Ms: self.world(Ms)[idx], labs)
                cols.append(torch.where(v[:, None], rgb, torch.full_like(rgb, float("nan"))).half())
            st = torch.stack(cols); A = torch.full((len(self.local), 3), float("nan"), device=self.dev); A[idx] = _nanmedian0(st, None)
            self._ratlas = (js, st, idx, A)
        js, st, idx, A = self._ratlas
        if exclude is None:
            return self._pool_fill(A)
        keep = [i for i, j in enumerate(js) if not exclude[0] <= j <= exclude[1]]   # bench: never the target's own frames
        B = torch.full_like(A, float("nan")); B[idx] = _nanmedian0(st, torch.tensor(keep, device=st.device))
        return self._pool_fill(B)

    def _pool_fill(self, A):
        """R63: robot points this episode never saw take the per-point median colour of the task's other source demos
        (cfg robot_atlas_pool: their saved robot_atlas() arrays; robot points are the first len(G.local) entries in every demo)."""
        paths = self.cfg.get("robot_atlas_pool")
        if not paths:
            return A
        if getattr(self, "_rpool", None) is None:
            n = len(self.G.local); P = np.stack([np.load(p)[:n] for p in paths]).astype(np.float32)
            self._rpool = torch.tensor(_nanmedian_pool(P) if len(P) > 1 else P[0], device=self.dev)
        n = len(self.G.local); A = A.clone(); a = A[:n]; sel = torch.isnan(a[:, 0]) & ~torch.isnan(self._rpool[:, 0]); a[sel] = self._rpool[sel]
        return A

    # ------------------------------------------------------------------ geometry
    def placements(self, q, g, objs):
        Ms = self.G.placements(q, g)
        far = np.eye(4); far[2, 3] = -10.0
        return np.concatenate([Ms, np.stack([o if o is not None else far for o in objs])], 0) if self.K else Ms

    def world(self, Ms, sub=None):
        if sub is None:
            return mesh.world_blocks(self, Ms)          # speed, bit-identical (points stored per geometry, objects last)
        gid = self.gid[sub]; loc = self.local[sub]
        M = (Ms if torch.is_tensor(Ms) else torch.tensor(Ms, dtype=torch.float32, device=self.dev))[gid]
        return torch.einsum("nij,nj->ni", M[:, :3, :3], loc) + M[:, :3, 3]

    def project(self, P):
        c = (P - self._t) @ self._R; K = self.cam.K
        return torch.stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]], 1), c[:, 2]

    def zbuf(self, Ms):
        return mesh.splat(self.world(Ms), self.gid, self.cam, dev=self.dev)

    def source_state(self, j):
        if j in self._cache:
            return self._cache[j]
        self._trim(); rec = self.rec
        q = {s: rec.gv[s][j] for s in rec.arms}; g = {s: float(rec.grip_v[s][j]) for s in rec.grip_v}
        Ms = self.placements(q, g, [rec.obj_pose(k, j + rec.lag) for k in range(self.K)])
        d, lab, _ = self.zbuf(Ms); cat = self.robust_masks(j, lab)
        labn, dep = lab.cpu().numpy(), d.cpu().numpy()
        part = np.full((self.H, self.W), -1, np.int64); depth = np.full((self.H, self.W), np.inf)
        for c in range(len(self.cats)):
            m = cat == c
            if not m.any():
                continue
            ok = (labn >= 0) & (self.cat_of[np.clip(labn, 0, None)] == c)
            if not ok.any():
                continue
            near = _nearest(ok, self.W)[m]; part[m] = labn.reshape(-1)[near]; depth[m] = dep.reshape(-1)[near]
        v, u = np.mgrid[0:self.H, 0:self.W].astype(np.float64); K = self.cam.K; z = np.where(np.isfinite(depth), depth, 1.0)
        P = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1) @ self.cam.R.T + self.cam.t
        S = {"Ms": Ms, "depth": d, "lab": lab, "cat": torch.tensor(cat, dtype=torch.int8, device=self.dev), "part": torch.tensor(part, device=self.dev),
             "sdepth": torch.tensor(depth, dtype=torch.float32, device=self.dev), "P": torch.tensor(P, dtype=torch.float32, device=self.dev)}
        cap = self.cfg.get("source_cache_frames")   # speed S6: default keeps every source frame of the demo (was 120 -> recomputed)
        if cap is not None and len(self._cache) > cap:
            self._cache.pop(next(iter(self._cache)))
        self._cache[j] = S
        return S

    def _trim(self, low=0.12):
        """M5: before computing (and caching) another frame state, if the device is nearly full (several workers share it), drop this renderer's
        older half of cached states and hand the blocks back. Pure caches (recomputed identical: speed/det_fix/cache_drop_check.log),
        so values never change; it replaces running into a CUDA OOM, which costs a 20 s back-off and the whole cache."""
        L = self.__dict__.get("_lcache", {})
        if not str(self.dev).startswith("cuda") or len(self._cache) + len(L) < 8:
            return          # nothing worth freeing here (a 1-entry trim + empty_cache per frame thrashed: 7.8 k trims, speed/long_clean)
        free, total = torch.cuda.mem_get_info(self.dev)
        if free >= low * total:
            return
        n = 0
        for C in (self._cache, L):
            for k in list(C)[: (len(C) + 1) // 2]:
                del C[k]; n += 1
        torch.cuda.empty_cache(); self.__dict__["trimmed_states"] = self.__dict__.get("trimmed_states", 0) + n
        import sys
        print(f"M5 trim: dropped {n} cached frame states (free {free / 2**30:.1f} of {total / 2**30:.1f} GiB)", file=sys.stderr, flush=True)

    def lookup_state(self, j):
        """speed: what lookup() reads (placements, z-buffer depth / labels, mask categories) without the per-pixel part map,
        depth fill and back-projection of source_state(); a full state of j is used when it already exists (same values)."""
        if j in self._cache:
            return self._cache[j]
        L = self.__dict__.setdefault("_lcache", {})
        if j not in L:
            self._trim(); rec = self.rec
            q = {s: rec.gv[s][j] for s in rec.arms}; g = {s: float(rec.grip_v[s][j]) for s in rec.grip_v}
            Ms = self.placements(q, g, [rec.obj_pose(k, j + rec.lag) for k in range(self.K)])
            d, lab, _ = self.zbuf(Ms); L[j] = {"Ms": Ms, "depth": d, "lab": lab, "cat": torch.tensor(self.robust_masks(j, lab), dtype=torch.int8, device=self.dev)}   # S4k: int8 (values -1..n_cats-1, only compared)
        return L[j]

    def contact_shadow(self, k):
        """R49: object k's own contact shadow while it rests at its frame-0 pose: pixels within 40 px of the frame-0 mask,
        free of every mask, illumination-only darker than the plate (R48 test, mean ratio < 0.985) in >= 80 % of their
        visible static frames (>= 5), connected to the 3-px-dilated mask. Moving robot shadows fail the persistence test.
        Returns (mask, last static source frame) or None."""
        cs = self.__dict__.setdefault("_cshadow", {})
        if k not in cs:
            rec = self.rec; o = rec.objects[k]; p = self.cfg.get("illum_invariant") or (0.75, 1.35, 0.05)
            m0 = rec.masks[f"obj{k}"][0] > 0; tg = o.get("grasp_frame"); jend = int((tg if tg is not None else rec.T) - rec.lag - 10)
            cs[k] = None
            if m0.sum() >= 50 and jend >= 10:
                near = (cv2.dilate(m0.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0) & ~m0
                dark = np.zeros(m0.shape, np.int32); vis = np.zeros(m0.shape, np.int32)
                for j in range(0, min(jend, rec.T - 1) + 1, 2):
                    free = near & ~np.any([rec.masks[n][j] > 0 for n in self.cats], 0)
                    r = (rec.F[j].astype(np.float32) + 8) / (rec.plate.astype(np.float32) + 8)
                    d = _illum(rec.F[j], rec.plate, p) & (r.mean(2) < 0.985)
                    vis += free; dark += free & d
                S = (vis >= 5) & (dark >= 0.8 * np.maximum(vis, 1))
                n, lab = cv2.connectedComponents(S.astype(np.uint8))
                touch = np.setdiff1d(np.unique(lab[cv2.dilate(m0.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0]), [0])
                S = np.isin(lab, touch)
                cs[k] = (S, jend) if S.any() else None
        return cs[k]

    def _add_shadows(self, j, cat):
        if self.cfg.get("contact_shadow"):
            A = len(self.rec.arms)
            for k in range(self.K):
                c = self.contact_shadow(k)
                if c is not None and j <= c[1]:
                    add = c[0] & (cat < 0); cat[add] = A + k
        return cat

    def robust_masks(self, j, lab):
        """S4i: same values as Renderer.robust_masks (exact). Plate differences of a frame are cached (they do not depend on the
        lag or the poses), and the distance transforms run only on the bounding box of the pixels that read them, widened by
        the largest distance that matters (12 px / object_mask_grow) divided by OpenCV's smallest chamfer step (0.955) + 2."""
        rec = self.rec
        if self.cfg.get("trust_masks") or rec.ctx.cfg.get("reconstruction", {}).get("photometric_align"):
            return self._robust_masks_full(j, lab)
        H, W = self.H, self.W
        pc = self.__dict__.setdefault("_plate_diff", {}); key = (j, id(rec.plate))
        if key not in pc:
            ad = np.abs(rec.F[j].astype(np.int16) - rec.plate.astype(np.int16)).max(2); ill = _illum(rec.F[j], rec.plate, self.cfg.get("illum_invariant"))
            diff = cv2.morphologyEx(((ad > 28) & ~ill).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            pc[key] = (diff, (ad > 12) & ~ill)
        diff, d12 = pc[key]
        labn = lab.cpu().numpy(); rs = np.where(labn >= 0, self.cat_of[np.clip(labn, 0, None)], -1)
        nc = len(self.cats); cat = np.full((H, W), -1, np.int64)
        if diff.any():
            b = _box(diff, 15, H, W); y0, y1, x0, x1 = b; rsc = rs[y0:y1, x0:x1]
            mn = np.full(rsc.shape, 1e9, np.float32); best = np.zeros(rsc.shape, np.int64)
            for c in range(nc):
                if not (rsc == c).any():
                    continue   # zeros of class c only outside the box: >= 15 px away from every diff pixel -> never <= 12
                d = cv2.distanceTransform((rsc != c).astype(np.uint8), cv2.DIST_L2, 3); u = d < mn
                best[u] = c; mn[u] = d[u]
            fg = diff[y0:y1, x0:x1] & (mn <= 12); cat[y0:y1, x0:x1][fg] = best[fg]
        inside = (rs >= 0) & d12; cat[inside] = rs[inside]
        for c, name in enumerate(self.cats):
            cat[rec.masks[name][j] > 0] = c
        G = self.cfg.get("object_mask_grow")
        if G:
            robot = np.any([rec.masks[a][j] > 0 for a in rec.arms], axis=0)
            _, comp = cv2.connectedComponents((diff & ~robot).astype(np.uint8))
            m = int(np.ceil(G / 0.955)) + 3
            for c in range(len(rec.arms), nc):
                own = cat == c
                if not own.any():
                    continue
                ids = np.unique(comp[own & (comp > 0)])
                tgt = np.isin(comp, ids) & (cat < 0)
                if not tgt.any():
                    continue
                y0, y1, x0, x1 = _box(tgt, m, H, W); oc = own[y0:y1, x0:x1]
                if not oc.any():
                    continue   # every own pixel > m px from every target pixel -> distance > G
                near = cv2.distanceTransform((~oc).astype(np.uint8), cv2.DIST_L2, 3) <= G
                cat[y0:y1, x0:x1][tgt[y0:y1, x0:x1] & near] = c
        return self._add_shadows(j, cat)

    def _robust_masks_full(self, j, lab):
        rec = self.rec; img = rec.F[j].astype(np.int16)
        if self.cfg.get("trust_masks"):                     # R06: the reconstruction masks as they are, no growth by plate difference
            cat = np.full((self.H, self.W), -1, np.int64)
            for c, name in enumerate(self.cats):
                cat[rec.masks[name][j] > 0] = c
            return cat
        if rec.ctx.cfg.get("reconstruction", {}).get("photometric_align"):   # R07: camera auto exposure
            from .recon import match_exposure
            img = match_exposure(rec.F[j], rec.plate, lab.cpu().numpy() < 0).astype(np.int16)
        ill = _illum(img, rec.plate, self.cfg.get("illum_invariant"))   # R48
        diff = (np.abs(img - rec.plate.astype(np.int16)).max(2) > 28) & ~ill
        diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        labn = lab.cpu().numpy(); rs = np.where(labn >= 0, self.cat_of[np.clip(labn, 0, None)], -1)
        nc = len(self.cats); cat = np.full((self.H, self.W), -1, np.int64)
        dist = np.stack([cv2.distanceTransform((rs != c).astype(np.uint8), cv2.DIST_L2, 3) if (rs == c).any() else np.full((self.H, self.W), 1e9, np.float32) for c in range(nc)])
        best = dist.argmin(0); near = dist.min(0) <= 12
        fg = diff & near; cat[fg] = best[fg]
        inside = (rs >= 0) & (np.abs(img - rec.plate.astype(np.int16)).max(2) > 12) & ~ill; cat[inside] = rs[inside]
        for c, name in enumerate(self.cats):
            cat[rec.masks[name][j] > 0] = c
        G = self.cfg.get("object_mask_grow")
        if G:   # proxy pose errors leave real object pixels outside the mask (ghost at the old place, cut-off object)
            robot = np.any([rec.masks[a][j] > 0 for a in rec.arms], axis=0)
            _, comp = cv2.connectedComponents((diff & ~robot).astype(np.uint8))
            for c in range(len(rec.arms), nc):
                own = cat == c
                if not own.any():
                    continue
                ids = np.unique(comp[own & (comp > 0)]); near = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 3) <= G
                cat[np.isin(comp, ids) & near & (cat < 0)] = c
        return self._add_shadows(j, cat)

    def lookup(self, j, fn, labels, tol=0.015):
        S = self.lookup_state(j); Mt = S.get("Mt")
        if Mt is None:      # speed R3-3: placements as a device tensor once per cached frame state (was rebuilt per call: 0.86 M copies per run)
            Mt = S["Mt"] = torch.tensor(S["Ms"], dtype=torch.float32, device=self.dev)
        Pw = fn(Mt); uv, z = self.project(Pw)
        ui, vi = uv[:, 0].round().long(), uv[:, 1].round().long()
        inb = (ui >= 1) & (ui < self.W - 1) & (vi >= 1) & (vi < self.H - 1) & (z > 0.05); ui, vi = ui.clamp(1, self.W - 2), vi.clamp(1, self.H - 2)
        cat = self.cat_of_t[labels]
        valid = inb & ((z - S["depth"][vi, ui]).abs() < tol) & (S["lab"][vi, ui] == labels)
        for du, dv in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            valid &= S["cat"][vi + dv, ui + du] == cat
        img = self.Fd[j].permute(2, 0, 1)[None].float()
        g = torch.stack([uv[:, 0] / (self.W - 1) * 2 - 1, uv[:, 1] / (self.H - 1) * 2 - 1], 1)[None, None]
        return Fnn.grid_sample(img, g, mode="bilinear", align_corners=True)[0, :, 0].T, valid

    def _effect(self, img_s, part, moved, em):
        """R59 side-effect mask: unmasked pixels within `radius` px of a moved object's source pixels that differ from the rig
        background by > `tau` (max channel, 8-bit), in components touching the object (3-px dilation)."""
        R_, tau = int(em.get("radius", 25)), float(em.get("tau", 12))
        p = part.cpu().numpy(); mv = moved.cpu().numpy(); A = len(self.rec.arms)
        obj = (p >= 0) & mv[np.clip(p, 0, None)] & (self.cat_of[np.clip(p, 0, None)] >= A)
        out = np.zeros(obj.shape, bool)
        if not obj.any():
            return out
        y0, y1, x0, x1 = _box(obj, R_ + 2, self.H, self.W); ob = obj[y0:y1, x0:x1].astype(np.uint8)
        d = (img_s[y0:y1, x0:x1] - self.plate[y0:y1, x0:x1]).abs().amax(2).cpu().numpy()
        cand = (cv2.dilate(ob, np.ones((2 * R_ + 1, 2 * R_ + 1), np.uint8)) > 0) & (p[y0:y1, x0:x1] < 0) & (d > tau) & np.isfinite(self.rig_bg[y0:y1, x0:x1, 0])
        n, lab = cv2.connectedComponents((cand | (ob > 0)).astype(np.uint8), connectivity=8)
        keep = np.setdiff1d(np.unique(lab[ob > 0]), [0])
        out[y0:y1, x0:x1] = np.isin(lab, keep) & cand
        return out

    def adapted_plate(self, img, fg):
        bgm = ~torch.tensor(cv2.dilate(fg.cpu().numpy().astype(np.uint8), np.ones((9, 9), np.uint8)) > 0, device=self.dev)
        lr = (torch.log(img + 8.0) - torch.log(self.plate + 8.0)).clamp(-1.0, 1.0)
        sg = float(self.cfg["plate_adapt"]); r = int(3 * sg); x = torch.arange(-r, r + 1, device=self.dev, dtype=torch.float32)
        gk = torch.exp(-0.5 * (x / sg) ** 2); gk = gk / gk.sum()
        blur = lambda t: Fnn.conv2d(Fnn.conv2d(t[:, None], gk.view(1, 1, 1, -1), padding=(0, r)), gk.view(1, 1, -1, 1), padding=(r, 0))[:, 0]  # noqa: E731
        w = bgm.float()[None]; num = blur(lr.permute(2, 0, 1) * w); den = blur(w)
        corr = torch.where(den > 0.05, num / den.clamp(min=1e-6), torch.zeros_like(num))
        if self.cfg.get("relight_fill"):   # R48b: holes larger than the sigma-10 support take the ratio from coarser scales
            todo = den <= 0.05
            for f in (2, 4, 8):
                if not todo.any():
                    break
                rr = int(3 * sg * f); xx = torch.arange(-rr, rr + 1, device=self.dev, dtype=torch.float32); kk = torch.exp(-0.5 * (xx / (sg * f)) ** 2); kk = kk / kk.sum()
                bl = lambda t: Fnn.conv2d(Fnn.conv2d(t[:, None], kk.view(1, 1, 1, -1), padding=(0, rr)), kk.view(1, 1, -1, 1), padding=(rr, 0))[:, 0]  # noqa: E731
                n2, d2 = bl(lr.permute(2, 0, 1) * w), bl(w); ok = todo & (d2 > 0.05)
                corr = torch.where(ok, n2 / d2.clamp(min=1e-6), corr); todo = todo & ~ok
        corr = corr.permute(1, 2, 0)
        return (self.plate + 8.0) * torch.exp(corr) - 8.0

    # ------------------------------------------------------------------ one output frame
    @torch.no_grad()
    def render(self, j, q, g, objs, exclude=None):
        H, W, dev = self.H, self.W, self.dev
        S = self.source_state(j); Mt = self.placements(q, g, objs)
        Mtt = torch.tensor(Mt, dtype=torch.float32, device=dev); Mst = torch.tensor(S["Ms"], dtype=torch.float32, device=dev)
        rel = Mtt @ torch.linalg.inv(Mst)
        sub = torch.arange(0, len(self.local), 50, device=dev)
        uo, _ = self.project(self.world(S["Ms"], sub)); un, _ = self.project(self.world(Mt, sub))
        disp = torch.zeros(len(Mt), device=dev).scatter_reduce(0, self.gid[sub], (un - uo).norm(dim=1), reduce="amax")
        moved = (disp >= 0.5) & self.movable
        part = S["part"]; img_s = self.Fd[j].float(); out = img_s.clone()
        mv_all = (part >= 0) & moved[part.clamp(min=0)]; static = (part >= 0) & ~moved[part.clamp(min=0)]
        self.last_mv = mv_all.cpu().numpy()   # diagnostics: source pixels of moved parts (sfagen/leftover.py)
        rm = torch.tensor(cv2.dilate(mv_all.cpu().numpy().astype(np.uint8), np.ones((7, 7), np.uint8)) > 0, device=dev) & ~static
        em = self.cfg.get("effect_mask")
        if em and self.rig_bg is not None:   # R59: a moved object's halo / soft shadow on the table goes with it
            rm |= torch.tensor(self._effect(img_s, part, moved, em), device=dev) & ~static
        out[rm] = (self.adapted_plate(img_s, (part >= 0) | rm) if self.cfg["plate_adapt"] else self.plate)[rm]
        if self.cfg.get("membrane_fill") and rm.any():   # R50: vacated places meet the surrounding real table without a step
            rmn = rm.cpu().numpy().astype(np.uint8); band = (cv2.dilate(rmn, np.ones((13, 13), np.uint8)) > 0) & ~(rmn > 0) & (part < 0).cpu().numpy()
            if band.any():
                y0, y1, x0, x1 = _box(rmn > 0, 16, H, W); kb = torch.tensor(band[y0:y1, x0:x1], device=dev)
                D = (img_s[y0:y1, x0:x1] - self.plate[y0:y1, x0:x1]).permute(2, 0, 1)
                fill = _pushpull(D, kb).permute(1, 2, 0); r_ = rm[y0:y1, x0:x1]
                sub = out[y0:y1, x0:x1]; sub[r_] = (self.plate[y0:y1, x0:x1] + fill)[r_]; out[y0:y1, x0:x1] = sub
        zb = torch.where(static, S["sdepth"], torch.full_like(S["sdepth"], float("inf")))
        ys, xs = mv_all.nonzero(as_tuple=True); info = {"moved_parts": int(moved.sum()), "warped_px": int(len(ys))}
        hit = torch.zeros((H, W), dtype=torch.bool, device=dev)
        if len(ys):
            Rm = rel[part[ys, xs]]; Pn = torch.einsum("nij,nj->ni", Rm[:, :3, :3], S["P"][ys, xs]) + Rm[:, :3, 3]
            uv, z = self.project(Pn); col = img_s[ys, xs]; cp, cz, cc = [], [], []
            for du in (0, 1):
                for dv in (0, 1):
                    uu = torch.floor(uv[:, 0]).long() + du; vv = torch.floor(uv[:, 1]).long() + dv
                    ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H) & (z > 0.05)
                    cp.append((vv * W + uu)[ok]); cz.append(z[ok]); cc.append(col[ok])
            pix, zz, cc = torch.cat(cp), torch.cat(cz), torch.cat(cc)
            front = torch.full((H * W,), float("inf"), device=dev); front.scatter_reduce_(0, pix, zz, reduce="amin")
            vis = (zz <= front[pix] + 1e-6) & (zz < zb.view(-1)[pix] - 0.005)
            acc = torch.zeros((H * W, 3), device=dev); cnt = torch.zeros(H * W, device=dev)
            acc.index_add_(0, pix[vis], cc[vis]); cnt.index_add_(0, pix[vis], torch.ones_like(zz[vis]))
            hit0 = (cnt.view(1, 1, H, W) > 0).float(); k5 = torch.ones(1, 1, 5, 5, device=dev)
            region = -Fnn.max_pool2d(-Fnn.max_pool2d(hit0, 5, 1, 2), 5, 1, 2)
            avg = Fnn.conv2d(acc.T.reshape(3, 1, H, W), k5, padding=2).view(3, -1).T; wsum = Fnn.conv2d(cnt.view(1, 1, H, W), k5, padding=2).view(-1)
            fm = ((region > 0) & (hit0 == 0)).view(-1) & (wsum > 0); h = cnt > 0
            out.view(-1, 3)[h] = acc[h] / cnt[h, None]; out.view(-1, 3)[fm] = avg[fm] / wsum[fm, None]
            hit = (h | fm).view(H, W)
        dt, lt, pt = self.zbuf(Mt)
        tmask = (lt >= 0) & moved[lt.clamp(min=0)] & (dt < zb - 0.005)
        er = lambda m, k: cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0  # noqa: E731
        tmn = tmask.cpu().numpy(); objpx = (self.cat_of_t[lt.clamp(min=0)] >= len(self.rec.arms)).cpu().numpy() & tmn
        if self.cfg.get("object_trim"):   # R65: drop proxy points the demo saw as table (fitted proxy larger than the object)
            ov = self._overhang()[pt.clamp(min=0)].cpu().numpy() & (pt >= 0).cpu().numpy() & objpx
            tmn &= ~ov; objpx &= ~ov; tmask = tmask & ~torch.tensor(ov, device=dev)
        oe = self.cfg["object_erode"]
        fillm = self.cfg.get("arm_hole_inpaint") in ("fill", "fill_keep")
        ph = _small_holes(tmn, 80) if fillm else np.zeros_like(tmn)   # R55d: pinholes before the erosion
        tmf = lambda m_: er(m_, self.cfg["tm_erode"]) if oe is None else (er(m_ & ~objpx, self.cfg["tm_erode"]) | er(objpx, oe))  # noqa: E731
        tm = tmf(tmn | ph); ring = (tm & ~tmf(tmn) & ~ph) if self.cfg.get("arm_hole_inpaint") == "fill_keep" else None   # R55e
        prov = np.zeros((H, W), np.uint8); prov[rm.cpu().numpy()] = 1; prov[hit.cpu().numpy()] = 2  # 0 source 1 plate 2 warped
        if self.cfg.get("membrane_layer") and hit.any():   # R50b: carried table pixels of the warped layer meet the target background
            hn_ = hit.cpu().numpy(); u8 = hn_.astype(np.uint8); y0, y1, x0, x1 = _box(hn_, 16, H, W)
            bgpx = ~hn_ & ~tmn   # background next to the layer (source or plate fill), not another moved part's target pixels
            inner = hn_ & (cv2.dilate((bgpx).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~(cv2.dilate(tmn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            if inner.any():
                o_ = out[y0:y1, x0:x1].permute(2, 0, 1); b_ = torch.tensor(bgpx[y0:y1, x0:x1], device=dev).float()[None]
                k5 = torch.ones(1, 1, 5, 5, device=dev)
                bg = Fnn.conv2d((o_ * b_)[:, None], k5, padding=2)[:, 0] / Fnn.conv2d(b_[:, None], k5, padding=2)[:, 0].clamp(min=1e-6)
                kn = torch.tensor(inner[y0:y1, x0:x1], device=dev); M = _pushpull(torch.where(kn[None], bg - o_, torch.zeros_like(o_)), kn)
                dist = cv2.distanceTransform((~tmn[y0:y1, x0:x1]).astype(np.uint8), cv2.DIST_L2, 3)
                wgt = torch.tensor(np.minimum(1.0, dist / 8.0), dtype=torch.float32, device=dev)
                hb = torch.tensor(hn_[y0:y1, x0:x1], device=dev); sub = out[y0:y1, x0:x1]
                sub[hb] = (sub + (M * wgt[None]).permute(1, 2, 0))[hb]; out[y0:y1, x0:x1] = sub
        info["atlas_px"] = 0
        if self.cfg["object_texture"]:
            A = self.atlas(exclude); sel = torch.tensor(objpx & ~hit.cpu().numpy(), device=dev)
            c = A[pt.clamp(min=0)]; sel &= (pt >= 0) & ~torch.isnan(c[..., 0])
            out[sel] = c[sel]; hit = hit | sel; s_ = sel.cpu().numpy(); prov[s_] = 6; info["atlas_px"] = int(s_.sum())
        hn = tm & ~hit.cpu().numpy(); hitn = hit.cpu().numpy()
        small = hn & (cv2.dilate(hitn.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (cv2.blur(hitn.astype(np.float32), (5, 5)) > 0.6)
        small |= hn & ph                                     # R55d: pinhole pixels have no link label -> inpaint only
        big = torch.tensor(hn & ~small, device=dev); pixb = big.nonzero(); filled_n = 0
        if len(pixb):
            pid = pt[pixb[:, 0], pixb[:, 1]]; labs = lt[pixb[:, 0], pixb[:, 1]]; loc = self.local[pid]
            col = torch.zeros((len(pixb), 3), device=dev); filled = torch.zeros(len(pixb), dtype=torch.bool, device=dev)
            for d in [0] + BORROW:
                if filled.all():
                    break
                jj = j + d
                if jj < 0 or jj >= self.rec.T or (exclude is not None and exclude[0] <= jj <= exclude[1]):
                    continue
                ri = (~filled).nonzero()[:, 0]
                fn = lambda Mt, ri=ri: torch.einsum("nij,nj->ni", Mt[labs[ri]][:, :3, :3], loc[ri]) + Mt[labs[ri]][:, :3, 3]  # noqa: E731
                rgb, v = self.lookup(jj, fn, labs[ri]); col[ri[v]] = rgb[v]; filled[ri[v]] = True
            out[pixb[filled][:, 0], pixb[filled][:, 1]] = col[filled]; filled_n = int(filled.sum()); big[pixb[filled][:, 0], pixb[filled][:, 1]] = False
            pf = pixb[filled].cpu().numpy(); prov[pf[:, 0], pf[:, 1]] = 3                                    # 3 borrowed
        info["borrowed_px"] = filled_n; info["robot_atlas_px"] = 0
        if self.cfg["robot_texture"]:   # R16: remaining target arm pixels (not warped, not borrowed) from the colour bank
            k = self.cfg["robot_texture_erode"]; arm = tmn & ~objpx; arm = er(arm, k) if k > 1 else arm
            need = torch.tensor(arm & ~np.isin(prov, (2, 3, 6)), device=dev); A = self.robot_atlas(exclude); c = A[pt.clamp(min=0)]
            sel = need & (pt >= 0) & ~torch.isnan(c[..., 0])
            out[sel] = c[sel]; s_ = sel.cpu().numpy(); prov[s_] = 6; small &= ~s_; big &= ~sel; info["robot_atlas_px"] = int(s_.sum())
        img = out.clamp(0, 255).byte().cpu().numpy(); rest = small | big.cpu().numpy()
        if ring is not None:
            rest &= ~ring                                    # R55e: no new Telea area in the former squares
        if self.cfg.get("arm_hole_inpaint"):   # R55: no table (plate) pixel inside the target arm silhouette
            sil = tmn
            if self.cfg["arm_hole_inpaint"] in ("holes", "holes0", "fill", "fill_keep"):   # R55b: fill the silhouette's pinholes first
                ph = _small_holes(tmn, 80); sil = tmn | ph
                if self.cfg["arm_hole_inpaint"] == "holes0":            # R55c: source pixels showing through the pinholes too
                    rest |= (prov == 0) & ph & ~objpx
            rest |= (prov == 1) & er(sil & ~objpx, 3)
        info['part_filled_px']=0
        if self.cfg["part_fill"]:
            full = tmask.cpu().numpy() & ~hitn & ~(~rest & tm)
            if full.any() and hitn.any():
                labn = lt.cpu().numpy(); done = np.zeros_like(full)
                for p_ in np.unique(labn[full]):
                    src = hitn & (labn == p_)
                    if src.sum() < 20:
                        continue
                    sel = full & (labn == p_); img.reshape(-1, 3)[np.flatnonzero(sel)] = img.reshape(-1, 3)[_nearest(src, W)[sel]]; done |= sel
                rest &= ~done
                info['part_filled_px']=int(done.sum()); prov[done] = 4                                     # 4 part fill
                if done.any():
                    bl = cv2.GaussianBlur(img, (5, 5), 1.2); img[done] = bl[done]
        if rest.any():
            img = cv2.inpaint(img, rest.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        info["inpainted_px"] = int(rest.sum()); prov[rest] = 5; self.last_prov = prov; self.last_tm = (tmn, objpx); self.last_pt = pt   # last_pt: proxy point per target px (sfagen/objcheck.py)                  # 5 inpainted, 6 atlas
        # distortion diagnostics (sfagen/distortion.py): target silhouette not covered by real pixels, warped pixels outside it
        info["tmask_px"] = int(tmn.sum()); info["miss_px"] = int((tmn & ~np.isin(prov, (2, 3, 6))).sum())
        info["spill_px"] = int((hitn & ~(cv2.dilate(tmn.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)).sum())
        wm = (hitn | rest).astype(np.uint8)
        if self.cfg["despeckle"]:
            reg = cv2.dilate(wm, np.ones((5, 5), np.uint8)) > 0; med = cv2.medianBlur(img, 3)
            sel = reg & (np.abs(img.astype(np.int16) - med.astype(np.int16)).max(2) > 40); img[sel] = med[sel]
        edge = (cv2.dilate(wm, np.ones((3, 3), np.uint8)) - cv2.erode(wm, np.ones((3, 3), np.uint8))) > 0
        bl = cv2.GaussianBlur(img, (3, 3), 0.7); img[edge] = bl[edge]
        return img, info


def candidate_frames_tw(rec,c,lag=None):
    """Output index, source RGB index and continuous generated scene at the exposure time of a camera with `lag`
    (default: the body camera's)."""
    from .timing import source_frame_map, pose_at, source_time_at
    from .plan import _attach
    lag=rec.lag if lag is None else float(lag)
    jm=source_frame_map(rec,c,lag);sp=rec.robot.split(c['state'])
    for i,j in enumerate(jm):
        ts=i+lag
        q={a:interp_rows(c['q'][a],np.array([ts]))[0] for a in rec.arms}
        g={a:float(interp_rows(sp['g'+a][:,None],np.array([ts]))[0,0]) for a in rec.arms if 'g'+a in sp}
        # FK of interpolated joints, rather than interpolating object translations independently,
        # keeps a held object exactly attached at fractional camera-exposure times.
        source_time=float(np.clip(source_time_at(rec,c,ts),0,rec.T-1))
        rec.robot.fk(q,g);tcp={a:rec.robot.frame(rec.robot.tcp[a]) for a in rec.arms}
        objects=[]
        for k,P in enumerate(c['objects']):
            holder=rec.holder_at(k,source_time)
            if holder in rec.arms:objects.append(tcp[holder]@_attach(rec.objects[k],rec,holder,source_time))
            elif holder=='table':objects.append(P[0].copy())
            else:objects.append(pose_at(P,ts))
        yield i,int(j),q,g,objects


def candidate_frames(rec,c):
    return [(i,q,g,objs) for i,j,q,g,objs in candidate_frames_tw(rec,c)]
