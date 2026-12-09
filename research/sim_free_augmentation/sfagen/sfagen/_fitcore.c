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

/* Speed S4n (2026-12-07): the whole per-view loop of object_fit.loss in one call. Exact ports of OpenCV 4.13.0
   (modules/imgproc/src/convhull.cpp: convexHull / Sklansky_ / CHullCmpPoints, float points, clockwise = false,
   returnPoints = true; modules/imgproc/src/drawing.cpp: fillConvexPoly with lineType 8, shift 0, incl. the outline
   Line / LineIterator::init / clipLine), OpenCV BSD licence (c) Intel Corporation and contributors.
   Each view: hull of the 8 projected corners (float32) -> int32 (truncation, numpy astype) -> boundingRect window
   clipped to the image -> filled convex polygon in the window -> view_counts -> robust IoU term, summed in view order. */
#include <string.h>
#include <stdlib.h>

typedef struct { float x, y; } P2f;
static int sgn_f(float a) { return (a > 0) - (a < 0); }
static int sgn_d(double a) { return (a > 0) - (a < 0); }
static unsigned fbits(float f) { unsigned u; memcpy(&u, &f, 4); return u; }

static int cmp_pts(const P2f *p, int a, int b) {               /* CHullCmpPoints: x, y, then address (= index) */
    if (p[a].x != p[b].x) return p[a].x < p[b].x;
    if (p[a].y != p[b].y) return p[a].y < p[b].y;
    return a < b;
}

static void normalize2(float *a0, float *a1) {                 /* cv::normalize(Vec2f): v * (nv ? 1/nv : 0), nv = sqrt(normL2Sqr<float,double>) */
    double s = 0; double v = *a0; s += v * v; v = *a1; s += v * v;
    double nv = sqrt(s), al = nv ? 1. / nv : 0.;
    *a0 = (float)(*a0 * al); *a1 = (float)(*a1 * al);
}

#define A(i) p[ord[i]]
static int sklansky(const P2f *p, const int *ord, int start, int end, int *stack, int nsign, int sign2) {
    int incr = end > start ? 1 : -1;
    int pprev = start, pcur = pprev + incr, pnext = pcur + incr;
    int stacksize = 3;
    if (start == end || (A(start).x == A(end).x && A(start).y == A(end).y)) { stack[0] = start; return 1; }
    stack[0] = pprev; stack[1] = pcur; stack[2] = pnext;
    end += incr;
    while (pnext != end) {
        float cury = A(pcur).y, nexty = A(pnext).y, by = nexty - cury;
        if (sgn_f(by) != nsign) {
            float a0 = A(pcur).x - A(pprev).x, a1 = cury - A(pprev).y, b0 = A(pnext).x - A(pcur).x, b1 = by;
            normalize2(&a0, &a1); normalize2(&b0, &b1);
            double convexity = (double)a1 * b0 - (double)a0 * b1;
            if (sgn_d(convexity) == sign2 && (a0 != 0 || a1 != 0)) {
                pprev = pcur; pcur = pnext; pnext += incr; stack[stacksize] = pnext; stacksize++;
            } else if (pprev == start) {
                pcur = pnext; stack[1] = pcur; pnext += incr; stack[2] = pnext;
            } else {
                stack[stacksize - 2] = pnext; pcur = pprev; pprev = stack[stacksize - 4]; stacksize--;
            }
        } else {
            pnext += incr; stack[stacksize - 1] = pnext;
        }
    }
    return --stacksize;
}

/* cv::convexHull(points float32, clockwise=false, returnPoints=true): original indices of the hull points, in order */
static int convex_hull(const P2f *p, int total, int *hullbuf) {
    int ord[16], stack[40], nout = 0, miny = 0, maxy = 0, i;
    for (i = 0; i < total; i++) ord[i] = i;
    for (i = 1; i < total; i++) {                              /* insertion sort: the comparator is a strict total order */
        int t = ord[i], j = i - 1;
        while (j >= 0 && cmp_pts(p, t, ord[j])) { ord[j + 1] = ord[j]; j--; }
        ord[j + 1] = t;
    }
    for (i = 1; i < total; i++) {
        float y = A(i).y;
        if (A(miny).y > y) miny = i;
        if (A(maxy).y < y) maxy = i;
    }
    if (fbits(A(0).x) == fbits(A(total - 1).x) && fbits(A(0).y) == fbits(A(total - 1).y)) {   /* compared as int (Point*) */
        hullbuf[nout++] = 0;
        return nout;
    }
    int *tl = stack, tlc = sklansky(p, ord, 0, maxy, tl, -1, 1);
    int *tr = stack + tlc, trc = sklansky(p, ord, total - 1, maxy, tr, -1, -1);
    { int *ts = tl; tl = tr; tr = ts; int tc = tlc; tlc = trc; trc = tc; }      /* !clockwise */
    for (i = 0; i < tlc - 1; i++) hullbuf[nout++] = tl[i];
    for (i = trc - 1; i > 0; i--) hullbuf[nout++] = tr[i];
    int stop_idx = trc > 2 ? tr[1] : tlc > 2 ? tl[tlc - 2] : -1;
    int *bl = stack, blc = sklansky(p, ord, 0, miny, bl, 1, -1);
    int *br = stack + blc, brc = sklansky(p, ord, total - 1, miny, br, 1, 1);
    if (stop_idx >= 0) {
        int check_idx = blc > 2 ? bl[1] : blc + brc > 2 ? br[2 - blc] : -1;
        if (check_idx == stop_idx || (check_idx >= 0 && fbits(A(check_idx).x) == fbits(A(stop_idx).x) && fbits(A(check_idx).y) == fbits(A(stop_idx).y))) {
            blc = blc < 2 ? blc : 2; brc = brc < 2 ? brc : 2;
        }
    }
    for (i = 0; i < blc - 1; i++) hullbuf[nout++] = bl[i];
    for (i = brc - 1; i > 0; i--) hullbuf[nout++] = br[i];
    for (i = 0; i < nout; i++) hullbuf[i] = ord[hullbuf[i]];
    if (nout >= 3) {                                            /* cyclic shift to an ascending / descending index sequence */
        int min_idx = 0, max_idx = 0, lt = 0;
        for (i = 1; i < nout; i++) {
            int idx = hullbuf[i];
            lt += hullbuf[i - 1] < idx;
            if (lt > 1 && lt <= i - 2) break;
            if (idx < hullbuf[min_idx]) min_idx = i;
            if (idx > hullbuf[max_idx]) max_idx = i;
        }
        int mmdist = abs(max_idx - min_idx);
        if ((mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt >= nout - 2)) {
            int ascending = (max_idx + 1) % nout == min_idx;
            int i0 = ascending ? min_idx : max_idx, j = i0;
            if (i0 > 0) {
                for (i = 0; i < nout; i++) {
                    int curr_idx = stack[i] = hullbuf[j];
                    int next_j = j + 1 < nout ? j + 1 : 0;
                    int next_idx = hullbuf[next_j];
                    if (i < nout - 1 && (ascending != (curr_idx < next_idx))) break;
                    j = next_j;
                }
                if (i == nout) memcpy(hullbuf, stack, nout * sizeof(int));
            }
        }
    }
    return nout;
}
#undef A

static int clip_line(long long W, long long H, long long *px1, long long *py1, long long *px2, long long *py2) {
    int c1, c2; long long right = W - 1, bottom = H - 1;
    if (W <= 0 || H <= 0) return 0;
    long long x1 = *px1, y1 = *py1, x2 = *px2, y2 = *py2;
    c1 = (x1 < 0) + (x1 > right) * 2 + (y1 < 0) * 4 + (y1 > bottom) * 8;
    c2 = (x2 < 0) + (x2 > right) * 2 + (y2 < 0) * 4 + (y2 > bottom) * 8;
    if ((c1 & c2) == 0 && (c1 | c2) != 0) {
        long long a;
        if (c1 & 12) { a = c1 < 8 ? 0 : bottom; x1 += (long long)((double)(a - y1) * (x2 - x1) / (y2 - y1)); y1 = a; c1 = (x1 < 0) + (x1 > right) * 2; }
        if (c2 & 12) { a = c2 < 8 ? 0 : bottom; x2 += (long long)((double)(a - y2) * (x2 - x1) / (y2 - y1)); y2 = a; c2 = (x2 < 0) + (x2 > right) * 2; }
        if ((c1 & c2) == 0 && (c1 | c2) != 0) {
            if (c1) { a = c1 == 1 ? 0 : right; y1 += (long long)((double)(a - x1) * (y2 - y1) / (x2 - x1)); x1 = a; c1 = 0; }
            if (c2) { a = c2 == 1 ? 0 : right; y2 += (long long)((double)(a - x2) * (y2 - y1) / (x2 - x1)); x2 = a; c2 = 0; }
        }
    }
    *px1 = x1; *py1 = y1; *px2 = x2; *py2 = y2;
    return (c1 | c2) == 0;
}

static void line8(uint8_t *img, int W, int H, int x1, int y1, int x2, int y2) {   /* Line(): LineIterator, 8-connected, leftToRight */
    if ((unsigned)x1 >= (unsigned)W || (unsigned)x2 >= (unsigned)W || (unsigned)y1 >= (unsigned)H || (unsigned)y2 >= (unsigned)H) {
        long long X1 = x1, Y1 = y1, X2 = x2, Y2 = y2;
        if (!clip_line(W, H, &X1, &Y1, &X2, &Y2)) return;
        x1 = (int)X1; y1 = (int)Y1; x2 = (int)X2; y2 = (int)Y2;
    }
    int delta_x = 1, delta_y = 1, dx = x2 - x1, dy = y2 - y1, t;
    if (dx < 0) { dx = -dx; dy = -dy; x1 = x2; y1 = y2; }
    if (dy < 0) { dy = -dy; delta_y = -1; }
    int vert = dy > dx;
    if (vert) { t = dx; dx = dy; dy = t; t = delta_x; delta_x = delta_y; delta_y = t; }
    int err = dx - (dy + dy), plusDelta = dx + dx, minusDelta = -(dy + dy);
    int minusShift = delta_x, plusShift = 0, minusStep = 0, plusStep = delta_y, count = dx + 1;
    if (vert) { t = plusStep; plusStep = plusShift; plusShift = t; t = minusStep; minusStep = minusShift; minusShift = t; }
    int x = x1, y = y1;
    for (int i = 0; i < count; i++) {
        img[(long)y * W + x] = 1;
        int mask = err < 0 ? -1 : 0;
        err += minusDelta + (plusDelta & mask);
        x += minusShift + (plusShift & mask); y += minusStep + (plusStep & mask);
    }
}

#define XY_SHIFT 16
#define XY_ONE (1 << XY_SHIFT)
static void fill_convex(uint8_t *img, int W, int H, const long long *vx, const long long *vy, int npts) {   /* FillConvexPoly, shift 0, LINE_8 */
    struct { int idx, di; long long x, dx; int ye; } edge[2];
    int i, y, imin = 0, edges = npts, delta1 = XY_ONE >> 1, delta2 = XY_ONE >> 1;
    long long xmin, xmax, ymin, ymax, p0x = vx[npts - 1] << XY_SHIFT, p0y = vy[npts - 1] << XY_SHIFT;
    xmin = xmax = vx[0]; ymin = ymax = vy[0];
    for (i = 0; i < npts; i++) {
        long long px = vx[i], py = vy[i];
        if (py < ymin) { ymin = py; imin = i; }
        ymax = ymax > py ? ymax : py; xmax = xmax > px ? xmax : px; xmin = xmin < px ? xmin : px;
        px <<= XY_SHIFT; py <<= XY_SHIFT;
        line8(img, W, H, (int)(p0x >> XY_SHIFT), (int)(p0y >> XY_SHIFT), (int)(px >> XY_SHIFT), (int)(py >> XY_SHIFT));
        p0x = px; p0y = py;
    }
    if (npts < 3 || (int)xmax < 0 || (int)ymax < 0 || (int)xmin >= W || (int)ymin >= H) return;
    ymax = ymax < H - 1 ? ymax : H - 1;
    edge[0].idx = edge[1].idx = imin;
    edge[0].ye = edge[1].ye = y = (int)ymin;
    edge[0].di = 1; edge[1].di = npts - 1;
    edge[0].x = edge[1].x = -XY_ONE; edge[0].dx = edge[1].dx = 0;
    do {
        for (i = 0; i < 2; i++) {
            if (y >= edge[i].ye) {
                int idx0 = edge[i].idx, di = edge[i].di, idx = idx0 + di, ty = 0;
                if (idx >= npts) idx -= npts;
                for (; edges-- > 0;) {
                    ty = (int)vy[idx];
                    if (ty > y) {
                        long long xs = vx[idx0] << XY_SHIFT, xe = vx[idx] << XY_SHIFT;
                        edge[i].ye = ty;
                        edge[i].dx = ((xe - xs) * 2 + ((long long)ty - y)) / (2 * ((long long)ty - y));
                        edge[i].x = xs; edge[i].idx = idx;
                        break;
                    }
                    idx0 = idx; idx += di;
                    if (idx >= npts) idx -= npts;
                }
            }
        }
        if (edges < 0) break;
        if (y >= 0) {
            int left = 0, right = 1;
            if (edge[0].x > edge[1].x) { left = 1; right = 0; }
            int xx1 = (int)((edge[left].x + delta1) >> XY_SHIFT), xx2 = (int)((edge[right].x + delta2) >> XY_SHIFT);
            if (xx2 >= 0 && xx1 < W) {
                if (xx1 < 0) xx1 = 0;
                if (xx2 >= W) xx2 = W - 1;
                memset(img + (long)y * W + xx1, 1, (size_t)(xx2 + 1 - xx1));
            }
        }
        edge[0].x += edge[0].dx; edge[1].x += edge[1].dx;
    } while (++y <= (int)ymax);
}

/* hull of n float32 points -> int32 -> boundingRect clipped to [0,Ww) x [0,Hh) -> win = x0, x1, y0, y1; m (window-sized,
   zeroed here) holds the filled polygon. Returns 1 if the window is not empty. (The object_fit.loss batched path.) */
int raster_window(const float *uv, int n, int Ww, int Hh, int *win, uint8_t *m) {
    int hb[16], nh = convex_hull((const P2f *)uv, n, hb), i;
    long long hx[16], hy[16], bx0, bx1, by0, by1;
    for (i = 0; i < nh; i++) { hx[i] = (int)uv[2 * hb[i]]; hy[i] = (int)uv[2 * hb[i] + 1]; }
    bx0 = bx1 = hx[0]; by0 = by1 = hy[0];
    for (i = 1; i < nh; i++) { if (hx[i] < bx0) bx0 = hx[i]; if (hx[i] > bx1) bx1 = hx[i]; if (hy[i] < by0) by0 = hy[i]; if (hy[i] > by1) by1 = hy[i]; }
    int x0 = bx0 > 0 ? (int)bx0 : 0, x1 = bx1 + 1 < Ww ? (int)(bx1 + 1) : Ww, y0 = by0 > 0 ? (int)by0 : 0, y1 = by1 + 1 < Hh ? (int)(by1 + 1) : Hh;
    win[0] = x0; win[1] = x1; win[2] = y0; win[3] = y1;
    if (!(x0 < x1 && y0 < y1)) return 0;
    int ww = x1 - x0, hh = y1 - y0;
    memset(m, 0, (size_t)ww * hh);
    for (i = 0; i < nh; i++) { hx[i] -= x0; hy[i] -= y0; }
    fill_convex(m, ww, hh, hx, hy, nh);
    return 1;
}

/* world_rays: wr[p] = rc[p] @ R.T, computed exactly as in view_counts (precomputed once per view; same bits). */
void world_rays(const double *rc, const double *R, long n, double *wr) {
    for (long p = 0; p < n; p++) {
        const double *v = rc + 3 * p;
        for (int i = 0; i < 3; i++) { double s = 0.0; for (int k = 0; k < 3; k++) s += v[k] * R[3 * i + k]; wr[3 * p + i] = s; }
    }
}

/* view_counts with precomputed world rays; the ambiguous pixels are gathered first, then tested in a branch-free loop
   (same operations per pixel and the same NaN rules as view_counts -> the same counts). */
#ifdef __AVX__
#include <immintrin.h>
#endif
static inline int ray_vis(double cx, double cy, double cz, const double *Bm, const double *L, const double *Hh, double dzv, double margin) {
    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
    r0 += cx * Bm[0]; r0 += cy * Bm[3]; r0 += cz * Bm[6];
    r1 += cx * Bm[1]; r1 += cy * Bm[4]; r1 += cz * Bm[7];
    r2 += cx * Bm[2]; r2 += cy * Bm[5]; r2 += cz * Bm[8];
    double a0 = L[0] / r0, b0 = Hh[0] / r0, a1 = L[1] / r1, b1 = Hh[1] / r1, a2 = L[2] / r2, b2 = Hh[2] / r2;
    double m0 = ((a0 != a0) | (b0 != b0)) ? NAN : (a0 < b0 ? a0 : b0);
    double m1 = ((a1 != a1) | (b1 != b1)) ? NAN : (a1 < b1 ? a1 : b1);
    double m2 = ((a2 != a2) | (b2 != b2)) ? NAN : (a2 < b2 ? a2 : b2);
    double tn = m0;                                               /* nanmax in axis order (= view_counts) */
    tn = (m1 != m1) ? tn : ((tn != tn) ? m1 : (m1 > tn ? m1 : tn));
    tn = (m2 != m2) ? tn : ((tn != tn) ? m2 : (m2 > tn ? m2 : tn));
    return dzv >= tn + margin;
}

/* view_counts with precomputed world rays; the ambiguous pixels are gathered (structure of arrays), then tested 4 at a
   time with AVX (the same IEEE operations in the same order per pixel, NaN rules by explicit blends) -> the same counts. */
static void view_counts_w(const uint8_t *m, int x0, int x1, int y0, int y1, int W, const uint8_t *ob, const uint8_t *uk,
                          const float *dz, const double *wr, const double *prm, double margin, long long *out,
                          double *ga, float *gz, long cap) {
    const double *Bm = prm, *o = prm + 9, *lo = prm + 12, *hi = prm + 15;
    long long inter = 0, n_m = 0, n_amb = 0, n_vis = 0; int ww = x1 - x0; long na = 0;
    double *gx = ga, *gy = ga + cap, *gw = ga + 2 * cap;
    for (int y = y0; y < y1; y++) {
        const uint8_t *mr = m + (long)(y - y0) * ww - x0;
        for (int x = x0; x < x1; x++) {
            if (!mr[x]) continue;
            long p = (long)y * W + x; n_m++;
            inter += ob[p] != 0;
            if (!uk[p]) continue;
            n_amb++;
            if (dz) { gx[na] = wr[3 * p]; gy[na] = wr[3 * p + 1]; gw[na] = wr[3 * p + 2]; gz[na] = dz[p]; na++; }
        }
    }
    const double L[3] = {lo[0] - o[0], lo[1] - o[1], lo[2] - o[2]}, Hh[3] = {hi[0] - o[0], hi[1] - o[1], hi[2] - o[2]};
    long q = 0;
#ifdef __AVX__
    {
        const __m256d Z = _mm256_setzero_pd(), NN = _mm256_set1_pd(NAN), MG = _mm256_set1_pd(margin);
        __m256d B[9], Lv[3], Hv[3];
        for (int i = 0; i < 9; i++) B[i] = _mm256_set1_pd(Bm[i]);
        for (int i = 0; i < 3; i++) { Lv[i] = _mm256_set1_pd(L[i]); Hv[i] = _mm256_set1_pd(Hh[i]); }
        /* lo < hi (box), so for a ray component r != 0 the slab entry min(L/r, H/r) is L/r (r > 0) or H/r (r < 0):
           one division (equal values; only the sign of a zero can differ, which tn + margin and the max cannot see).
           A block with r == 0 or NaN in any lane takes the two-division path (= view_counts). */
        int all3 = 1;
        for (int i = 0; i < 3; i++) all3 &= (Lv[i][0] < Hv[i][0]);
        for (; q + 4 <= na; q += 4) {
            __m256d cx = _mm256_loadu_pd(gx + q), cy = _mm256_loadu_pd(gy + q), cz = _mm256_loadu_pd(gw + q), mj[3];
            for (int j = 0; j < 3; j++) {
                __m256d r = _mm256_add_pd(Z, _mm256_mul_pd(cx, B[j]));
                r = _mm256_add_pd(r, _mm256_mul_pd(cy, B[3 + j]));
                r = _mm256_add_pd(r, _mm256_mul_pd(cz, B[6 + j]));
                if (all3 && _mm256_movemask_pd(_mm256_cmp_pd(r, Z, _CMP_NEQ_OQ)) == 15) {
                    mj[j] = _mm256_div_pd(_mm256_blendv_pd(Hv[j], Lv[j], _mm256_cmp_pd(r, Z, _CMP_GT_OQ)), r);
                    continue;
                }
                __m256d a = _mm256_div_pd(Lv[j], r), b = _mm256_div_pd(Hv[j], r);
                __m256d mn = _mm256_blendv_pd(b, a, _mm256_cmp_pd(a, b, _CMP_LT_OQ));
                mj[j] = _mm256_blendv_pd(mn, NN, _mm256_cmp_pd(a, b, _CMP_UNORD_Q));
            }
            __m256d tn = mj[0];
            for (int j = 1; j < 3; j++) {
                __m256d c = _mm256_blendv_pd(tn, mj[j], _mm256_cmp_pd(mj[j], tn, _CMP_GT_OQ));
                c = _mm256_blendv_pd(c, mj[j], _mm256_cmp_pd(tn, tn, _CMP_UNORD_Q));
                tn = _mm256_blendv_pd(c, tn, _mm256_cmp_pd(mj[j], mj[j], _CMP_UNORD_Q));
            }
            __m256d dzv = _mm256_cvtps_pd(_mm_loadu_ps(gz + q));
            n_vis += __builtin_popcount(_mm256_movemask_pd(_mm256_cmp_pd(dzv, _mm256_add_pd(tn, MG), _CMP_GE_OQ)));
        }
    }
#endif
    for (; q < na; q++) n_vis += ray_vis(gx[q], gy[q], gw[q], Bm, L, Hh, (double)gz[q], margin);
    out[0] = inter; out[1] = n_m; out[2] = n_amb; out[3] = n_vis;
}

/* All views of one loss evaluation. Per view i: UV (8 corners, float32, already / downscale), BA (4x4 box -> world of
   that view), Kt (camera centre), addresses of ob, uk, dz (0 = none), rc, R, image size, |ob|, weight, frame-0 flag.
   out[0] = sum of w * s * e / (s + e), out[1] = sum of w (view order, as the Python loop). */
void loss_views(int nv, const float *UV, const double *BA, const double *Kt, const long long *obp, const long long *ukp,
                const long long *dzp, const long long *rcp, const long long *Rp, const int *Ws, const int *Hs, const long long *obn,
                const double *wts, const int *isf0, int only0, const double *lohi, double margin, double robust_s, double beta0,
                uint8_t *scratch, double *gbuf, float *gzbuf, long cap, double *out) {   /* rcp: world rays (world_rays); Rp unused */
    double tot = 0.0, wt = 0.0, prm[18]; long long cnt[4]; int win[4];
    for (int i = 0; i < nv; i++) {
        if (only0 && isf0[i] != 1) continue;   /* isf0: 1 = frame-0 view, 2 = other view with the R42 enclosure */
        const double *B = BA + 16 * i, *t = Kt + 3 * i;
        long long inter = 0, n_m = 0, n_amb = 0, n_vis = 0;
        if (raster_window(UV + 16 * i, 8, Ws[i], Hs[i], win, scratch)) {
            for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) prm[3 * r + c] = B[4 * r + c];
            for (int j = 0; j < 3; j++) {                         /* (K.t - B[:3, 3]) @ B[:3, :3], sequential sum */
                double s = 0.0; for (int r = 0; r < 3; r++) s += (t[r] - B[4 * r + 3]) * B[4 * r + j]; prm[9 + j] = s;
            }
            for (int j = 0; j < 6; j++) prm[12 + j] = lohi[j];
            view_counts_w(scratch, win[0], win[1], win[2], win[3], Ws[i], (const uint8_t *)obp[i], (const uint8_t *)ukp[i],
                          (const float *)dzp[i], (const double *)rcp[i], prm, margin, cnt, gbuf, gzbuf, cap);
            inter = cnt[0]; n_m = cnt[1]; n_amb = cnt[2]; n_vis = dzp[i] ? cnt[3] : 0;
        }
        long long uni = n_m + obn[i] - inter - n_amb + n_vis;
        double e = 1 - (double)inter / (double)(uni > 1 ? uni : 1);
        if (beta0 != 1.0 && isf0[i]) {   /* R40: Tversky on frame 0: object pixels outside the box weigh beta0 */
            double ut = (double)(uni - obn[i] + inter) + beta0 * (double)(obn[i] - inter); e = 1 - (double)inter / (ut > 1 ? ut : 1);
        }
        double term = wts[i] * robust_s; term = term * e; term = term / (robust_s + e);
        tot += term; wt += wts[i];
    }
    out[0] = tot; out[1] = wt;
}

/* Speed S4n-b: the batched projection of object_fit.loss (numpy matmul of stacked small matrices = OpenBLAS: per output a
   fused multiply-add chain from a zeroed accumulator over k in order; elementwise steps as numpy). Tested bit-equal. */
static inline double dotf(const double *a, int sa, const double *b, int sb, int k) {
    double c = 0.0;
    for (int t = 0; t < k; t++) c = fma(a[t * sa], b[t * sb], c);
    return c;
}

/* BA[i] = (M[i] @ T0) @ (D if car[i] and D else I4); corners Lc (8x3 from lohi, order a, b, d as object_fit.loss);
   CC = (Lc @ BA[:3,:3].T + BA[:3,3] - Kt) @ KR; returns 1 if any ZC <= 0.02 (only frame-0 views when only0), else
   writes UV = float32((fx * CC0 / ZC + cx, fy * CC1 / ZC + cy) / d) and returns 0. */
int project_views(int nv, const double *M, const double *T0, const double *D, const int *car, const double *lohi, const double *Kt,
                  const double *KR, const double *fx, const double *cx, const double *fy, const double *cy, double d, int only0,
                  const int *isf0, double *BA, float *UV) {
    static const double I4[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    double Lc[24]; int r = 0;
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int e = 0; e < 2; e++) {
        Lc[3 * r] = a ? lohi[3] : lohi[0]; Lc[3 * r + 1] = b ? lohi[4] : lohi[1]; Lc[3 * r + 2] = e ? lohi[5] : 0.0; r++;
    }
    static double CC[64 * 24]; double MT[16];
    if (nv > 64) return -1;
    for (int i = 0; i < nv; i++) {
        const double *Mi = M + 16 * i, *R2 = (D && car[i]) ? D : I4; double *B = BA + 16 * i;
        for (int u = 0; u < 4; u++) for (int v = 0; v < 4; v++) MT[4 * u + v] = dotf(Mi + 4 * u, 1, T0 + v, 4, 4);
        for (int u = 0; u < 4; u++) for (int v = 0; v < 4; v++) B[4 * u + v] = dotf(MT + 4 * u, 1, R2 + v, 4, 4);
        double Y[24];
        for (int q = 0; q < 8; q++) for (int j = 0; j < 3; j++) {
            double x = dotf(Lc + 3 * q, 1, B + 4 * j, 1, 3);           /* (Lc @ B[:3,:3].T)[q, j] */
            x = x + B[4 * j + 3]; Y[3 * q + j] = x - Kt[3 * i + j];
        }
        for (int q = 0; q < 8; q++) for (int j = 0; j < 3; j++) CC[24 * i + 3 * q + j] = dotf(Y + 3 * q, 1, KR + 9 * i + j, 3, 3);
    }
    double zmin = INFINITY; int nan = 0;                          /* numpy: ZC.min() <= 0.02, NaN propagates -> False */
    for (int i = 0; i < nv; i++) {
        if (only0 && !isf0[i]) continue;
        for (int q = 0; q < 8; q++) { double z = CC[24 * i + 3 * q + 2]; if (z != z) nan = 1; else if (z < zmin) zmin = z; }
    }
    if (!nan && zmin <= 0.02) return 1;
    for (int i = 0; i < nv; i++) for (int q = 0; q < 8; q++) {
        const double *c = CC + 24 * i + 3 * q;
        UV[16 * i + 2 * q] = (float)((fx[i] * c[0] / c[2] + cx[i]) / d);
        UV[16 * i + 2 * q + 1] = (float)((fy[i] * c[1] / c[2] + cy[i]) / d);
    }
    return 0;
}
