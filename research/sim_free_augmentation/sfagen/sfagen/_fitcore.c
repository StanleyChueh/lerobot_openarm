/* Speed S4a: the per-view pixel counting of object_fit.loss in C (same arithmetic as the numpy version).
   For one view and one box: inside the box's bounding window [y0,y1) x [x0,x1) with its rasterised silhouette m (window
   sized, uint8), count
     inter = |m & ob|, n_m = |m|, n_amb = |m & uk|,
     n_vis = |{p in m & uk : dz[p] >= tn(p) + margin}|  (only when dz != NULL; tn = front depth of the box along the ray)
   ob, uk: uint8 (H, W); dz: float32 (H, W) or NULL; rc: float64 (H, W, 3) camera-frame pixel rays; R: camera rotation
   (row-major 3x3, numpy K.R); Bm: box rotation (3x3); o: ray origin in the box frame; lo, hi: box corners (box frame).
   numpy: r = (rc @ R.T) @ Bm ; t1, t2 = (lo - o) / r, (hi - o) / r ; tn = nanmax(minimum(t1, t2), axis=1)
   compiled with -ffp-contract=off (no fused multiply-add) so each product and sum rounds like numpy's. */
#include <math.h>
#include <stdint.h>

static double nan_min(double a, double b) { return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b); }

void view_counts(const uint8_t *m, int x0, int x1, int y0, int y1, int W,
                 const uint8_t *ob, const uint8_t *uk, const float *dz, const double *rc,
                 const double *R, const double *prm, double margin, long long *out) {
    const double *Bm = prm, *o = prm + 9, *lo = prm + 12, *hi = prm + 15;
    long long inter = 0, n_m = 0, n_amb = 0, n_vis = 0; int ww = x1 - x0;
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            if (!m[(y - y0) * ww + (x - x0)]) continue;
            long p = (long)y * W + x; n_m++;
            if (ob[p]) inter++;
            if (!uk[p]) continue;
            n_amb++;
            if (!dz) continue;
            const double *v = rc + 3 * p; double c[3], r[3];
            for (int i = 0; i < 3; i++) { double s = 0.0; for (int k = 0; k < 3; k++) s += v[k] * R[3 * i + k]; c[i] = s; }   /* rc @ R.T */
            for (int j = 0; j < 3; j++) { double s = 0.0; for (int i = 0; i < 3; i++) s += c[i] * Bm[3 * i + j]; r[j] = s; }  /* @ Bm */
            double tn = NAN; int any = 0;
            for (int j = 0; j < 3; j++) {
                double t1 = (lo[j] - o[j]) / r[j], t2 = (hi[j] - o[j]) / r[j], mn = nan_min(t1, t2);
                if (!isnan(mn)) { tn = any ? (mn > tn ? mn : tn) : mn; any = 1; }                                    /* nanmax */
            }
            if ((double)dz[p] >= tn + margin) n_vis++;
        }
    }
    out[0] = inter; out[1] = n_m; out[2] = n_amb; out[3] = n_vis;
}
