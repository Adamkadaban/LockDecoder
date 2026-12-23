// Native version of dpdecode._dp_core for training and evaluation: the same arithmetic in the same
// order, with the datum grid as the innermost loop so the compiler can use the machine's widest SIMD
// (AVX-512: eight datums per instruction). Built on first use by dpdecode.py with
// -ffp-contract=off, so it returns the same codes and errors. It leaves out the column weights and the
// measured cap (MCAP), which the numba version handles.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline double prof(double xt, double st, double root, double hf, double slope) {
  double d = fabs(xt - st) - hf;
  return root + (d < 0.0 ? 0.0 : d) * slope;
}

// sum[g] = base[g] + |h - (B[g] + SA[g] * min(v, T[g]) / p|, with SA = sx * A
static inline void add_err(double *restrict sum, const double *restrict base, int G, double h, double p, double v,
                           const double *restrict SA, const double *restrict B, const double *restrict T) {
  for (int g = 0; g < G; g++) {
    double c = v > T[g] ? T[g] : v;
    sum[g] = base[g] + fabs(h - (B[g] + SA[g] * c / p));
  }
}

// Returns the best error; out[0..P-1] holds the code indices and out[P] the datum index.
double dp_core(int n, int P, int D, int G, const double *hc, const double *xt, const double *persp,
               const int64_t *s, const double *st, const double *roots, const int64_t *codes, int macs,
               double flat, double slope, double sx, const double *A, const double *B, const double *T,
               const double *pen, double over, int64_t *out) {
  const double hf = flat / 2.0;
  size_t seg = 1;
  for (int j = 0; j < P - 1; j++) if ((size_t)(s[j + 1] - s[j]) + 1 > seg) seg = s[j + 1] - s[j] + 1;
  size_t nd = (size_t)G * (1 + (P + 2) * D + 2 * D * seg) + 2 * D * seg;
  double *mem = malloc(nd * sizeof(double));
  int32_t *back = malloc(sizeof(int32_t) * P * D * G), *cross = malloc(sizeof(int32_t) * D * D);
  double *SA = mem, *unary = SA + G, *cost = unary + (size_t)P * D * G, *next = cost + (size_t)D * G;
  double *PA = next + (size_t)D * G, *PB = PA + D * seg * G, *VA = PB + D * seg * G, *VB = VA + D * seg;
  for (int g = 0; g < G; g++) SA[g] = sx * A[g];
  memset(unary, 0, sizeof(double) * P * D * G);
  for (int c = 0; c < D; c++) {
    double *u = unary + (size_t)c * G;
    for (int64_t col = 0; col < s[0]; col++)
      add_err(u, u, G, hc[col], persp[col], prof(xt[col], st[0], roots[c], hf, slope), SA, B, T);
    u = unary + ((size_t)(P - 1) * D + c) * G;
    for (int64_t col = s[P - 1]; col < n; col++)
      add_err(u, u, G, hc[col], persp[col], prof(xt[col], st[P - 1], roots[c], hf, slope), SA, B, T);
  }
  memcpy(cost, unary, sizeof(double) * D * G);
  for (int j = 0; j < P - 1; j++) {
    int64_t c0 = s[j];
    int m = (int)(s[j + 1] - c0);
    for (int c = 0; c < D; c++) {
      double *pa = PA + c * seg * G, *pb = PB + c * seg * G;
      memset(pa, 0, sizeof(double) * G);
      memset(pb, 0, sizeof(double) * G);
      for (int t = 0; t < m; t++) {
        int64_t col = c0 + t;
        double va = VA[c * seg + t] = prof(xt[col], st[j], roots[c], hf, slope);
        double vb = VB[c * seg + t] = prof(xt[col], st[j + 1], roots[c], hf, slope);
        add_err(pa + (size_t)(t + 1) * G, pa + (size_t)t * G, G, hc[col], persp[col], va, SA, B, T);
        add_err(pb + (size_t)(t + 1) * G, pb + (size_t)t * G, G, hc[col], persp[col], vb, SA, B, T);
      }
    }
    for (int a = 0; a < D; a++)
      for (int b = 0; b < D; b++) {
        int lo = 0, hi = m;
        while (lo < hi) {
          int mid = (lo + hi) / 2;
          if (VA[a * seg + mid] >= VB[b * seg + mid]) hi = mid; else lo = mid + 1;
        }
        cross[a * D + b] = lo;
      }
    for (int b = 0; b < D; b++) {
      double *restrict best = next + (size_t)b * G;
      int32_t *restrict arg = back + ((size_t)(j + 1) * D + b) * G;
      const double *tail = PB + (b * seg + m) * G, *un = unary + ((size_t)(j + 1) * D + b) * G;
      for (int g = 0; g < G; g++) { best[g] = 1e18; arg[g] = 0; }
      for (int a = 0; a < D; a++) {
        const int64_t ex = llabs(codes[a] - codes[b]) - macs;
        if (ex > 0 && over < 0) continue;
        const double w = ex > 0 ? over * n * ex : 0.0;
        int t = cross[a * D + b];
        const double *ca = cost + (size_t)a * G, *pa = PA + (a * seg + t) * G, *pb = PB + (b * seg + t) * G;
        for (int g = 0; g < G; g++) {
          double e = ca[g] + pa[g] + (tail[g] - pb[g]) + w;
          int lt = e < best[g];
          best[g] = lt ? e : best[g];
          arg[g] = lt ? a : arg[g];
        }
      }
      for (int g = 0; g < G; g++) best[g] += un[g];
    }
    double *tmp = cost; cost = next; next = tmp;
  }
  double be = 1e18;
  int bg = 0, bc = 0;
  for (int g = 0; g < G; g++)
    for (int c = 0; c < D; c++) {
      double v = cost[(size_t)c * G + g] / n + pen[g];
      if (v < be) { be = v; bg = g; bc = c; }
    }
  out[P - 1] = bc;
  for (int j = P - 1; j > 0; j--) out[j - 1] = back[((size_t)j * D + out[j]) * G + bg];
  out[P] = bg;
  free(mem); free(back); free(cross);
  return be;
}

// dpdecode.dp_fit for N alignments of one key type: stations, scored columns and dp_core for each. xs_all are
// the crop's column centres (cw of them), h the measured edge. err[i] is NaN where dp_fit returns None.
void dp_batch(int N, const double *sxs, const double *dxs, const double *ks, int cw, const double *xs_all,
              const double *h, double xtip, double xsh, int tip, int P, double first, double spacing, int D,
              const double *roots, const int64_t *codes, int macs, double flat, double slope, double hi_flat,
              double hi_pad, int ramp_mode, double xramp, int stride, int G, const double *A, const double *B,
              const double *T, const double *pen, double over, double *err, int64_t *out) {
  double *mem = malloc(sizeof(double) * (3 * (size_t)cw + 3 * (size_t)P));
  double *hc = mem, *xt = hc + cw, *pe = xt + cw, *xs = pe + cw, *st = xs + P, *xc = malloc(sizeof(double) * cw);
  int64_t *s = malloc(sizeof(int64_t) * P);
  for (int i = 0; i < N; i++) {
    const double sx = sxs[i], dx = dxs[i], k = ks[i], org = tip ? xsh : dx;
    double L = 0.0, lo = INFINITY, mx = -INFINITY;
    err[i] = NAN;
    if (tip) {
      double xm = xtip + (dx - xsh) - xsh;
      L = xm / (sx - k * xm);
    }
    for (int j = 0; j < P; j++) {
      st[j] = tip ? L - (first + (P - 1 - j) * spacing) : first + j * spacing;
      xs[j] = org + sx * st[j] / (1 + k * st[j]);
      if (xs[j] < lo) lo = xs[j];
      if (xs[j] > mx) mx = xs[j];
    }
    if (!(lo >= 0.02) || (!isnan(xtip) && mx > xtip - 0.05)) continue;
    double hi = mx + hi_flat * sx * flat / 2 + hi_pad;
    if (ramp_mode == 1) hi = fmax(hi, xramp - 0.02);
    else if (ramp_mode == 2 && xramp > mx) hi = fmin(hi, xramp);
    int all = 0, n = 0;
    for (int c = 0; c < cw; c++) {
      if (!(xs_all[c] > 0.03) || !(xs_all[c] < hi) || isnan(h[c])) continue;
      all++;
      if (stride > 1 && c % stride) continue;
      double xm = xs_all[c] - org, de = sx - k * xm;
      if (!(de > 0.1)) continue;
      hc[n] = h[c]; xc[n] = xs_all[c]; xt[n] = xm / de; pe[n] = 1 + k * xt[n]; n++;
    }
    if (all < 20) continue;
    for (int j = 0; j < P; j++) {
      int64_t a = 0, b = n;
      while (a < b) { int64_t m = (a + b) / 2; if (xc[m] < xs[j]) a = m + 1; else b = m; }
      s[j] = a;
    }
    err[i] = dp_core(n, P, D, G, hc, xt, pe, s, st, roots, codes, macs, flat, slope, sx, A, B, T, pen, over, out + (size_t)i * (P + 1));
  }
  free(mem); free(xc); free(s);
}
