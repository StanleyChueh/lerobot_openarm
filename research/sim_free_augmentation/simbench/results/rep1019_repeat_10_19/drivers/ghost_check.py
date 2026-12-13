"""Registered ghost check (Amendment 3). score(): frame-0 p95 of max-channel |render - B| on table pixels within 25 px of the
moved objects' source masks, excluding target-object and arm silhouettes dilated 21 px and pixels where B is undefined.
FAIL if > 30."""
import numpy as np, cv2
THR = 30.0


def score(rec, j, objs, img, B):
    tgt = np.zeros((rec.H, rec.W), bool)
    for k in range(len(rec.objects)):
        tgt |= rec.obj_sil(k, np.asarray(objs[k]), dil=21)
    tgt |= cv2.dilate(np.any([rec.masks[a][j] > 0 for a in rec.arms], 0).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    src = np.zeros_like(tgt)
    for k in range(len(rec.objects)):
        if np.abs(np.asarray(objs[k])[:3, 3] - rec.obj_pose(k, j + rec.lag)[:3, 3]).max() > 0.005:
            src |= rec.masks[f"obj{k}"][j] > 0
    ring = (cv2.dilate(src.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0) & ~tgt & np.isfinite(B[..., 0])
    if not ring.any():
        return None, ring
    d = np.abs(np.asarray(img, np.float32) - np.nan_to_num(B)).max(2)[ring]
    return float(np.percentile(d, 95)), ring
