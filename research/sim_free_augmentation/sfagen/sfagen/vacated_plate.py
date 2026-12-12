"""R60 vacated plate: what the table under/around a moved object's start spot looks like in the SAME demo after the object has
left it (no generative model, no cross-demo pixels).

A pixel of frame t counts as observed iff t is in the mask window, every object k in `ks` is >= min_disp from its pose at the
source frame j (tracked pose, not the mask, decides "has left": the mask is what may be incomplete), and the pixel is outside
every SAM mask (arms + objects) and the URDF robot silhouette, dilated occ_dil and outside every object's mesh silhouette at its frame-t pose dilated sil_dil.
V = per-pixel median over observed frames where count >= min_n, else NaN. Scenery that stays (a pad, a stand) persists in V;
object parts that the masks missed (a hammer head, a bottle cap) are gone from it.
"""
from __future__ import annotations
import numpy as np, cv2


def _occ(rec, t, ko, ks_, kr=None):
    """frame t pixels not free: SAM masks (dilated ko), URDF robot silhouette (dilated kr, default ko; SAM arm masks can
    miss parts and the silhouette lags a moving arm) and every object's mesh silhouette at its frame-t pose (dilated ks_)."""
    occ = cv2.dilate(np.any([m[t] > 0 for m in rec.masks.values()], 0).astype(np.uint8), ko) > 0
    occ |= cv2.dilate(rec.robot_sil(t).astype(np.uint8), ko if kr is None else kr) > 0
    for k in range(len(rec.objects)):
        occ |= cv2.dilate(rec.obj_sil(k, rec.obj_pose(k, t + rec.lag)).astype(np.uint8), ks_) > 0
    return occ


def _median(st, min_n):
    S = np.stack(st); c = np.isfinite(S[..., 0]).sum(0)
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning); med = np.nanmedian(S, 0)
    med[c < min_n] = np.nan
    return med, c


def geo_free_median(rec, step=4, occ_dil=21, sil_dil=61, min_n=3, min_frac=0.25, robot_dil=None):
    """R61: the demo's free median D with the same geometric exclusion as V (URDF robot + object mesh silhouettes), over
    the mask window; NaN where observed in < max(min_n, min_frac of the frames): a pixel free in only a few frames is where
    an arm the silhouette missed (tracking lag) can be the majority (move_pillbottle_pad L6: 3 free frames, all gripper).
    -> (H, W, 3) float32."""
    fa, fb = rec.fw or (0, rec.T); ko = np.ones((occ_dil, occ_dil), np.uint8); ks_ = np.ones((sil_dil, sil_dil), np.uint8)
    st = []
    for t in range(fa, fb, step):
        kr = None if robot_dil is None else np.ones((robot_dil, robot_dil), np.uint8)
        f = rec.F[t].astype(np.float32); f[_occ(rec, t, ko, ks_, kr)] = np.nan; st.append(f)
    return _median(st, max(min_n, int(np.ceil(min_frac * len(st)))))[0].astype(np.float32)


def footprint(rec, j, ks, dil=51):
    """start spot of the objects ks at source frame j: SAM mask U mesh silhouette, dilated."""
    m = np.zeros((rec.H, rec.W), np.uint8)
    for k in ks:
        m |= (rec.masks[f"obj{k}"][j] > 0).astype(np.uint8) | rec.obj_sil(k, rec.obj_pose(k, j + rec.lag)).astype(np.uint8)
    return cv2.dilate(m, np.ones((dil, dil), np.uint8)) > 0


def vacated_plate(rec, j, ks, region, step=2, min_disp=0.02, occ_dil=21, sil_dil=61, min_n=3, min_frac=0.0, robot_dil=None):
    """min_frac (R61 renderer: 0.25): also need that share of the after-leave frames (see geo_free_median).
    -> (V (H, W, 3) float32 NaN outside observed pixels of `region`, n (H, W) observed-frame count)."""
    H, W = rec.H, rec.W; V = np.full((H, W, 3), np.nan, np.float32); n = np.zeros((H, W), np.int32)
    ys, xs = np.nonzero(region)
    if not len(ys) or not ks:
        return V, n
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    p0 = {k: rec.obj_pose(k, j + rec.lag)[:3, 3] for k in ks}
    fa, fb = rec.fw or (0, rec.T); ko = np.ones((occ_dil, occ_dil), np.uint8); ks_ = np.ones((sil_dil, sil_dil), np.uint8)
    st = []
    for t in range(fa, fb, step):
        if min(np.linalg.norm(rec.obj_pose(k, t + rec.lag)[:3, 3] - p0[k]) for k in ks) < min_disp:
            continue
        ok = ~_occ(rec, t, ko, ks_, None if robot_dil is None else np.ones((robot_dil, robot_dil), np.uint8))[y0:y1, x0:x1] & region[y0:y1, x0:x1]
        if ok.any():
            f = np.full((y1 - y0, x1 - x0, 3), np.nan, np.float32); f[ok] = rec.F[t][y0:y1, x0:x1][ok]; st.append(f)
    if st:
        med, c = _median(st, max(min_n, int(np.ceil(min_frac * len(st))))); V[y0:y1, x0:x1] = med; n[y0:y1, x0:x1] = c
    return V, n
