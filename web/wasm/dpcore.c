// Exact code search for one alignment (the Viterbi pass of web/src/lib/dp.ts dpFit), in WebAssembly
// with 128-bit SIMD over the datum grid: two datums per instruction. The arithmetic follows dp.ts
// operation for operation (built with -ffp-contract=off), so both give the same codes and errors.
// Build: npm run build:wasm (writes src/lib/dpcore.wasm.ts).
#include <stdint.h>
#include <wasm_simd128.h>

#define MAXC 1024
#define MAXP 16
#define MAXD 32
#define MAXG 2048

// Inputs, written by dp.ts before each call.
double colH[MAXC], colXt[MAXC], colP[MAXC];
double xst[MAXP], roots[MAXD];
int32_t sIdx[MAXP], codes[MAXD];
double GA[MAXG], GB[MAXG], GT[MAXG], pen[MAXG];
// Outputs.
int32_t outIdx[MAXP];
int32_t outG;

double *p_colH(void) { return colH; }
double *p_colXt(void) { return colXt; }
double *p_colP(void) { return colP; }
double *p_xst(void) { return xst; }
double *p_roots(void) { return roots; }
int32_t *p_sIdx(void) { return sIdx; }
int32_t *p_codes(void) { return codes; }
double *p_GA(void) { return GA; }
double *p_GB(void) { return GB; }
double *p_GT(void) { return GT; }
double *p_pen(void) { return pen; }
int32_t *p_outIdx(void) { return outIdx; }
int32_t get_outG(void) { return outG; }

// Scratch memory past the static data, grown on demand and reused by every call.
extern unsigned char __heap_base;
static uintptr_t heap_used;

static void *scratch(uintptr_t bytes) {
  uintptr_t base = ((uintptr_t)&__heap_base + 15) & ~(uintptr_t)15;
  uintptr_t start = (base + heap_used + 15) & ~(uintptr_t)15;
  uintptr_t end = start + bytes;
  uintptr_t have = __builtin_wasm_memory_size(0) * 65536u;
  if (end > have) {
    uintptr_t pages = (end - have + 65535u) / 65536u;
    if (__builtin_wasm_memory_grow(0, pages) == (uintptr_t)-1) return 0;
  }
  heap_used = end - base;
  return (void *)start;
}

static inline double vprof(int i, int c, int col, double hf, double slope) {
  double d = __builtin_fabs(colXt[col] - xst[i]) - hf;
  if (d < 0.0) d = 0.0;
  return roots[c] + d * slope;
}

// Returns the best error (inf if the inputs do not fit); outIdx holds the code indices and outG the
// datum index. The datum count is padded to even; padding lanes are never selected.
double dp_core(int n, int P, int D, int G, int macs, double hf, double slope, double over) {
  if (n > MAXC || P > MAXP || D > MAXD || G > MAXG - 1 || P < 2) return __builtin_inf();
  int G2 = (G + 1) & ~1;
  for (int g = G; g < G2; g++) { GA[g] = 0.0; GB[g] = 0.0; GT[g] = 1.0; pen[g] = 0.0; }
  heap_used = 0;
  // unary and back: [(j * D + c) * G2 + g]; cost and next: [c * G2 + g]
  double *unary = scratch(sizeof(double) * (uintptr_t)P * D * G2);
  double *cost = scratch(sizeof(double) * (uintptr_t)D * G2);
  double *next = scratch(sizeof(double) * (uintptr_t)D * G2);
  int32_t *back = scratch(sizeof(int32_t) * (uintptr_t)P * D * G2);
  if (!unary || !cost || !next || !back) return __builtin_inf();
  for (int i = 0; i < P * D * G2; i++) unary[i] = 0.0;

  // Columns before the first station and after the last: single-cut terms.
  for (int c = 0; c < D; c++) {
    for (int pass = 0; pass < 2; pass++) {
      int j = pass ? P - 1 : 0;
      int lo = pass ? sIdx[P - 1] : 0, hi = pass ? n : sIdx[0];
      double *u = unary + ((uintptr_t)j * D + c) * G2;
      for (int col = lo; col < hi; col++) {
        v128_t v = wasm_f64x2_splat(vprof(j, c, col, hf, slope));
        v128_t hv = wasm_f64x2_splat(colH[col]);
        v128_t cp = wasm_f64x2_splat(colP[col]);
        for (int g = 0; g < G2; g += 2) {
          v128_t vc = wasm_f64x2_pmin(v, wasm_v128_load(GT + g));  // v > GT ? GT : v
          v128_t m = wasm_f64x2_add(wasm_v128_load(GB + g), wasm_f64x2_div(wasm_f64x2_mul(wasm_v128_load(GA + g), vc), cp));
          wasm_v128_store(u + g, wasm_f64x2_add(wasm_v128_load(u + g), wasm_f64x2_abs(wasm_f64x2_sub(hv, m))));
        }
      }
    }
  }
  for (int i = 0; i < D * G2; i++) cost[i] = unary[i];

  for (int j = 0; j < P - 1; j++) {
    int c0 = sIdx[j], m = sIdx[j + 1] - c0, stride = m + 1;
    uintptr_t mark = heap_used;
    double *VA = scratch(sizeof(double) * (uintptr_t)D * (m > 0 ? m : 1));
    double *VB = scratch(sizeof(double) * (uintptr_t)D * (m > 0 ? m : 1));
    // Prefix sums of the model error per datum: [(c * stride + t) * G2 + g]
    double *PA = scratch(sizeof(double) * (uintptr_t)D * stride * G2);
    double *PB = scratch(sizeof(double) * (uintptr_t)D * stride * G2);
    int32_t *cross = scratch(sizeof(int32_t) * (uintptr_t)D * D);
    if (!VA || !VB || !PA || !PB || !cross) return __builtin_inf();
    for (int c = 0; c < D; c++)
      for (int t = 0; t < m; t++) {
        VA[c * m + t] = vprof(j, c, c0 + t, hf, slope);
        VB[c * m + t] = vprof(j + 1, c, c0 + t, hf, slope);
      }
    for (int c = 0; c < D; c++) {
      double *pa = PA + (uintptr_t)c * stride * G2, *pb = PB + (uintptr_t)c * stride * G2;
      for (int g = 0; g < G2; g += 2) {
        wasm_v128_store(pa + g, wasm_f64x2_splat(0.0));
        wasm_v128_store(pb + g, wasm_f64x2_splat(0.0));
      }
      for (int t = 0; t < m; t++) {
        int col = c0 + t;
        v128_t hv = wasm_f64x2_splat(colH[col]);
        v128_t ip = wasm_f64x2_splat(1.0 / colP[col]);
        v128_t va = wasm_f64x2_splat(VA[c * m + t]), vb = wasm_f64x2_splat(VB[c * m + t]);
        double *pa0 = pa + (uintptr_t)t * G2, *pa1 = pa0 + G2, *pb0 = pb + (uintptr_t)t * G2, *pb1 = pb0 + G2;
        for (int g = 0; g < G2; g += 2) {
          v128_t ga = wasm_v128_load(GA + g), gb = wasm_v128_load(GB + g), gt = wasm_v128_load(GT + g);
          // gb + ga * min(v, gt) * ip, evaluated as in dp.ts
          v128_t ma = wasm_f64x2_add(gb, wasm_f64x2_mul(wasm_f64x2_mul(ga, wasm_f64x2_pmin(va, gt)), ip));
          v128_t mb = wasm_f64x2_add(gb, wasm_f64x2_mul(wasm_f64x2_mul(ga, wasm_f64x2_pmin(vb, gt)), ip));
          wasm_v128_store(pa1 + g, wasm_f64x2_add(wasm_v128_load(pa0 + g), wasm_f64x2_abs(wasm_f64x2_sub(hv, ma))));
          wasm_v128_store(pb1 + g, wasm_f64x2_add(wasm_v128_load(pb0 + g), wasm_f64x2_abs(wasm_f64x2_sub(hv, mb))));
        }
      }
    }
    for (int a = 0; a < D; a++)
      for (int b = 0; b < D; b++) {
        int lo = 0, hi = m;
        while (lo < hi) {
          int mid = (lo + hi) >> 1;
          if (VA[a * m + mid] >= VB[b * m + mid]) hi = mid; else lo = mid + 1;
        }
        cross[a * D + b] = lo;
      }
    int32_t *bk = back + (uintptr_t)(j + 1) * D * G2;
    double *un = unary + (uintptr_t)(j + 1) * D * G2;
    for (int b = 0; b < D; b++) {
      double *tailB = PB + ((uintptr_t)b * stride + m) * G2;
      for (int g = 0; g < G2; g += 2) {
        v128_t best = wasm_f64x2_splat(1e18);
        v128_t arg = wasm_i64x2_splat(0);
        v128_t tb = wasm_v128_load(tailB + g);
        for (int a = 0; a < D; a++) {
          int dc = codes[a] - codes[b];
          int ex = (dc < 0 ? -dc : dc) - macs;
          int t = cross[a * D + b];
          v128_t e = wasm_f64x2_add(
            wasm_f64x2_add(wasm_v128_load(cost + a * G2 + g), wasm_v128_load(PA + ((uintptr_t)a * stride + t) * G2 + g)),
            wasm_f64x2_sub(tb, wasm_v128_load(PB + ((uintptr_t)b * stride + t) * G2 + g)));
          if (ex > 0) e = wasm_f64x2_add(e, wasm_f64x2_splat(over * n * ex));
          v128_t lt = wasm_f64x2_lt(e, best);
          best = wasm_v128_bitselect(e, best, lt);
          arg = wasm_v128_bitselect(wasm_i64x2_splat(a), arg, lt);
        }
        wasm_v128_store(next + b * G2 + g, wasm_f64x2_add(best, wasm_v128_load(un + b * G2 + g)));
        bk[b * G2 + g] = (int32_t)wasm_i64x2_extract_lane(arg, 0);
        bk[b * G2 + g + 1] = (int32_t)wasm_i64x2_extract_lane(arg, 1);
      }
    }
    double *tmp = cost; cost = next; next = tmp;
    heap_used = mark;
  }
  int bg = 0, bc = 0;
  double be = 1e18;
  for (int g = 0; g < G; g++)
    for (int c = 0; c < D; c++) {
      double v = cost[c * G2 + g] / n + pen[g];
      if (v < be) { be = v; bg = g; bc = c; }
    }
  outIdx[P - 1] = bc;
  for (int j = P - 1; j > 0; j--) outIdx[j - 1] = back[((uintptr_t)j * D + outIdx[j]) * G2 + bg];
  outG = bg;
  return be;
}
