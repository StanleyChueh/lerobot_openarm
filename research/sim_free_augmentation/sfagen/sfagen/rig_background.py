"""R59 rig background: the empty table of one camera rig from all demos of a task (no generative model).

Per demo: median over frames (every 4th, in the mask window) of the pixels free of every SAM mask (arms + objects) dilated
21 px. Over demos: median where a pixel is free in >= 2 demos, else NaN. A static object is never free in its own demo but
is elsewhere in the others, so its footprint gets real table pixels instead of inpainting.

Usage: python -m sfagen.rig_background OUT.npy cfg_A.yaml [cfg_B.yaml ...]   (reads the cached reconstructions)
Writes OUT.npy (H, W, 3) float32 with NaN and OUT.json (per-demo consistency: median |B - demo free median|, 8-bit)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, cv2


def demo_free_median(rec, dil=21, step=4, geo=False, sil_dil=61, robot_dil=61):
    """geo (R64): also exclude every object's mesh silhouette at its frame-j pose (dilated sil_dil) and the URDF robot
    silhouette (dilated robot_dil), as R61's _occ: object parts SAM missed (beat_block_hammer's head, at the same start spot
    in every demo) otherwise enter B and stay drawn where the object left."""
    fa, fb = rec.fw or (0, rec.T); idx = np.arange(fa, fb, step); k = np.ones((dil, dil), np.uint8)
    st = np.full((len(idx), rec.H, rec.W, 3), np.nan, np.float32)
    if geo:
        from .vacated_plate import _occ
        ks_, kr = np.ones((sil_dil, sil_dil), np.uint8), np.ones((robot_dil, robot_dil), np.uint8)
    for i, j in enumerate(idx):
        occ = _occ(rec, j, k, ks_, kr) if geo else cv2.dilate(np.any([m[j] > 0 for m in rec.masks.values()], 0).astype(np.uint8), k) > 0
        st[i][~occ] = rec.F[j][~occ]
    return np.nanmedian(st, 0)


def combine(meds, min_demos=2, fill=False):
    """fill (R64b): pixels no demo saw free (an object that never leaves its spot, e.g. a laptop opened in place) are
    inpainted from the surrounding table (Telea, 5 px) instead of NaN, which the renderer replaces with the demo's own
    plate, i.e. the object itself."""
    M = np.stack(meds); n = np.isfinite(M[..., 0]).sum(0); B = np.nanmedian(M, 0); B[n < min_demos] = np.nan
    cons = [float(np.nanmedian(np.abs(B - m).max(2))) for m in M]
    hole = ~np.isfinite(B[..., 0])
    if fill and hole.any() and not hole.all():
        B = cv2.inpaint(np.nan_to_num(B).clip(0, 255).astype(np.uint8), hole.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
    return B, cons


def consistency(B, plate):
    """median max-channel |B - plate| over the pixels where B is defined (robust to the demo's own contaminated footprint)."""
    ok = np.isfinite(B[..., 0])
    return float(np.median(np.abs(B[ok] - plate[ok].astype(np.float32)).max(1))) if ok.any() else float("inf")


def main():
    import warnings
    from .context import Context
    from .recon import Recon
    warnings.filterwarnings("ignore", "All-NaN slice")
    out = Path(sys.argv[1]); meds, names = [], []
    for cf in sys.argv[2:]:
        ctx = Context(cf)
        for e in ctx.episodes():
            rec = Recon(ctx, e, "cpu"); meds.append(demo_free_median(rec)); names.append(f"{Path(cf).stem}_ep{e}")
    B, cons = combine(meds)
    np.save(out, B.astype(np.float32))
    out.with_suffix(".json").write_text(json.dumps({"demos": dict(zip(names, cons)), "defined_frac": float(np.isfinite(B[..., 0]).mean())}, indent=1))
    print(out, "defined %.3f" % np.isfinite(B[..., 0]).mean(), "max consistency %.1f" % max(cons))


if __name__ == "__main__":
    main()
