"""R65c automatic episode quality gate (task-agnostic; cfg quality_gate). Renders frame 0 and every `step`-th frame of a candidate
with the production renderer and applies the frozen defect terms:
  ghost   frame-0 p95 of max-channel |render - rig background B| on the table ring around the moved objects' source spots
          (E2E-50 Amendment 3 ghost check; no ring visible -> term not applicable)
  object  object_miss (sfagen/objcheck.py): real-surface target-object px not filled by real px / real-surface px
  leftover largest leftover object blob (sfagen/leftover.py), px
A candidate passes iff ghost <= ghost_thr, object <= object_thr on every rendered frame (frames_rule 'all') or frame 0 ('f0'),
and leftover <= leftover_thr at frame 0 (leftover_frames 'f0', default) or on every rendered frame ('all'). Used in plan+check so the selector replaces a failing candidate (reject-and-replace)."""
import numpy as np, cv2

DEFAULT = {"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}


def ghost_score(rec, j, objs, img, B):
    """Same computation as artifacts e2e50/ghost_check.score (Amendment 3)."""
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
        return None
    return float(np.percentile(np.abs(np.asarray(img, np.float32) - np.nan_to_num(B)).max(2)[ring], 95))


def episode_quality(R, rec, c, B, qcfg=None):
    from .render import candidate_frames_tw
    from .leftover import frame_leftover
    from .objcheck import object_miss
    q = {**DEFAULT, **(qcfg or {})}; A = len(rec.arms); cache = {}; om, lo = [], []; ghost = None
    for i, j, qq, g, objs in candidate_frames_tw(rec, c):
        if i % q["step"] and om:
            continue
        img = np.asarray(R.render(j, qq, g, objs)[0]).astype(np.uint8)
        if not om:
            ghost = ghost_score(rec, j, objs, img, B) if B is not None else None
        om.append(object_miss(R, cache)[0])
        cat = R.source_state(j)["cat"].cpu().numpy().astype(int); lo.append(frame_leftover(rec.F[j], img, cat, R.last_mv, R.last_tm[0], A)[0]["obj_px"])
        if q["frames_rule"] == "f0":
            break
    lo_used = lo[0] if q["leftover_frames"] == "f0" else max(lo)   # leftover validated at frame 0 only (labels 2026-12-10)
    ok = (ghost is None or ghost <= q["ghost_thr"]) and max(om) <= q["object_thr"] and lo_used <= q["leftover_thr"]
    return {"pass": bool(ok), "ghost_p95": ghost, "object_miss_max": float(max(om)), "object_miss_f0": float(om[0]),
            "leftover_max": int(max(lo)), "leftover_f0": int(lo[0]), "frames": len(om), "rule": q}
