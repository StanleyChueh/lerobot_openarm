"""Leftover check: does a moved part still show at the place it left? Reference-free (no background picture), per output frame.

vacated  source pixels of moved parts (renderer `last_mv`) not covered by any moved part's target silhouette (3-px margin)
table    estimate of the bare table at each vacated pixel = normalized Gaussian blur of the source frame over pixels that no
         mask claims (sigma 12 px, then 48 px where too few were near)
distinct vacated pixels where the source part differs from the table estimate by > 40 (max channel, 8-bit)
leftover distinct pixels whose output is closer to the source part than half its distance to the table
         (|out - src| < 0.5 |src - table|): the part, or its look-alike, is still drawn there
Per frame, for objects and arms separately: the largest connected leftover blob (px, after a 3x3 opening)."""
from __future__ import annotations
import cv2, numpy as np


def table_estimate(src, free, sigmas=(12, 48)):
    f = free.astype(np.float32); img = src.astype(np.float32) * f[..., None]; est = np.zeros_like(img); done = np.zeros(free.shape, bool)
    for s in sigmas:
        w = cv2.GaussianBlur(f, (0, 0), s); num = cv2.GaussianBlur(img, (0, 0), s); ok = (w > 0.02) & ~done
        est[ok] = num[ok] / w[ok, None]; done |= ok
    est[~done] = np.median(src[free], 0) if free.any() else 255
    return est


def frame_leftover(src, out, cat, mv, tmn, n_arms):
    vac = mv & ~(cv2.dilate(tmn.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    res = {"obj_px": 0, "arm_px": 0}
    if not vac.any():
        return res, np.zeros(vac.shape, bool)
    free = (cat < 0) & ~(cv2.dilate((cat >= 0).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
    tab = table_estimate(src, free); s, o = src.astype(np.float32), out.astype(np.float32)
    d_st = np.abs(s - tab).max(2); d_os = np.abs(o - s).max(2)
    left = vac & (d_st > 40) & (d_os < 0.5 * d_st)
    left = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    for name, m in (("obj_px", left & (cat >= n_arms)), ("arm_px", left & (cat >= 0) & (cat < n_arms))):
        n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        res[name] = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    return res, left
