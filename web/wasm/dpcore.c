// The decoder's two inner loops in WebAssembly with 128-bit SIMD: the exact code search for one alignment (the Viterbi pass of
// web/src/lib/dp.ts dpFit), four datums per instruction, and the misfit of a code's shape (rank.ts profile), two columns per
// instruction. The misfit follows the TypeScript operation for operation (built with -ffp-contract=off) and gives the same number.
// The search does the same in single precision: its errors differ from the seventh digit on, its codes are the same.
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

static inline float vprof(int i, int c, int col, double hf, double slope) {
  double d = __builtin_fabs(colXt[col] - xst[i]) - hf;
  if (d < 0.0) d = 0.0;
  return (float)(roots[c] + d * slope);
}

static float ga[MAXG], gb[MAXG], gt[MAXG];

// Returns the best error (inf if the inputs do not fit); outIdx holds the code indices and outG the
// datum index. The datum count is padded to a multiple of four; padding lanes are never selected.
double dp_core(int n, int P, int D, int G, int macs, double hf, double slope, double over) {
  if (n > MAXC || P > MAXP || D > MAXD || G > MAXG - 3 || P < 2) return __builtin_inf();
  int G4 = (G + 3) & ~3;
  for (int g = 0; g < G4; g++) { ga[g] = g < G ? (float)GA[g] : 0.0f; gb[g] = g < G ? (float)GB[g] : 0.0f; gt[g] = g < G ? (float)GT[g] : 1.0f; }
  heap_used = 0;
  // unary and back: [(j * D + c) * G4 + g]; cost and next: [c * G4 + g]
  float *unary = scratch(sizeof(float) * (uintptr_t)P * D * G4);
  float *cost = scratch(sizeof(float) * (uintptr_t)D * G4);
  float *next = scratch(sizeof(float) * (uintptr_t)D * G4);
  int32_t *back = scratch(sizeof(int32_t) * (uintptr_t)P * D * G4);
  if (!unary || !cost || !next || !back) return __builtin_inf();
  for (int i = 0; i < P * D * G4; i++) unary[i] = 0.0f;

  // Columns before the first station and after the last: single-cut terms.
  for (int c = 0; c < D; c++) {
    for (int pass = 0; pass < 2; pass++) {
      int j = pass ? P - 1 : 0;
      int lo = pass ? sIdx[P - 1] : 0, hi = pass ? n : sIdx[0];
      float *u = unary + ((uintptr_t)j * D + c) * G4;
      for (int col = lo; col < hi; col++) {
        v128_t v = wasm_f32x4_splat(vprof(j, c, col, hf, slope));
        v128_t hv = wasm_f32x4_splat((float)colH[col]);
        v128_t ip = wasm_f32x4_splat((float)(1.0 / colP[col]));
        for (int g = 0; g < G4; g += 4) {
          v128_t m = wasm_f32x4_add(wasm_v128_load(gb + g), wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(ga + g), wasm_f32x4_pmin(v, wasm_v128_load(gt + g))), ip));
          wasm_v128_store(u + g, wasm_f32x4_add(wasm_v128_load(u + g), wasm_f32x4_abs(wasm_f32x4_sub(hv, m))));
        }
      }
    }
  }
  for (int i = 0; i < D * G4; i++) cost[i] = unary[i];

  for (int j = 0; j < P - 1; j++) {
    int c0 = sIdx[j], m = sIdx[j + 1] - c0, stride = m + 1;
    uintptr_t mark = heap_used;
    float *VA = scratch(sizeof(float) * (uintptr_t)D * (m > 0 ? m : 1));
    float *VB = scratch(sizeof(float) * (uintptr_t)D * (m > 0 ? m : 1));
    // Prefix sums of the model error per datum: [(c * stride + t) * G4 + g]
    float *PA = scratch(sizeof(float) * (uintptr_t)D * stride * G4);
    float *PB = scratch(sizeof(float) * (uintptr_t)D * stride * G4);
    int32_t *cross = scratch(sizeof(int32_t) * (uintptr_t)D * D);
    if (!VA || !VB || !PA || !PB || !cross) return __builtin_inf();
    for (int c = 0; c < D; c++)
      for (int t = 0; t < m; t++) {
        VA[c * m + t] = vprof(j, c, c0 + t, hf, slope);
        VB[c * m + t] = vprof(j + 1, c, c0 + t, hf, slope);
      }
    for (int c = 0; c < D; c++) {
      float *pa = PA + (uintptr_t)c * stride * G4, *pb = PB + (uintptr_t)c * stride * G4;
      for (int g = 0; g < G4; g += 4) {
        wasm_v128_store(pa + g, wasm_f32x4_splat(0.0f));
        wasm_v128_store(pb + g, wasm_f32x4_splat(0.0f));
      }
      for (int t = 0; t < m; t++) {
        int col = c0 + t;
        v128_t hv = wasm_f32x4_splat((float)colH[col]);
        v128_t ip = wasm_f32x4_splat((float)(1.0 / colP[col]));
        v128_t va = wasm_f32x4_splat(VA[c * m + t]), vb = wasm_f32x4_splat(VB[c * m + t]);
        float *pa0 = pa + (uintptr_t)t * G4, *pa1 = pa0 + G4, *pb0 = pb + (uintptr_t)t * G4, *pb1 = pb0 + G4;
        for (int g = 0; g < G4; g += 4) {
          v128_t a = wasm_f32x4_mul(wasm_v128_load(ga + g), ip), base = wasm_v128_load(gb + g), top = wasm_v128_load(gt + g);
          v128_t ma = wasm_f32x4_add(base, wasm_f32x4_mul(a, wasm_f32x4_pmin(va, top)));
          v128_t mb = wasm_f32x4_add(base, wasm_f32x4_mul(a, wasm_f32x4_pmin(vb, top)));
          wasm_v128_store(pa1 + g, wasm_f32x4_add(wasm_v128_load(pa0 + g), wasm_f32x4_abs(wasm_f32x4_sub(hv, ma))));
          wasm_v128_store(pb1 + g, wasm_f32x4_add(wasm_v128_load(pb0 + g), wasm_f32x4_abs(wasm_f32x4_sub(hv, mb))));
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
    int32_t *bk = back + (uintptr_t)(j + 1) * D * G4;
    float *un = unary + (uintptr_t)(j + 1) * D * G4;
    for (int b = 0; b < D; b++) {
      float *tailB = PB + ((uintptr_t)b * stride + m) * G4;
      for (int g = 0; g < G4; g += 4) {
        v128_t best = wasm_f32x4_splat(1e18f), arg = wasm_i32x4_splat(0), tb = wasm_v128_load(tailB + g);
        for (int a = 0; a < D; a++) {
          int dc = codes[a] - codes[b];
          int ex = (dc < 0 ? -dc : dc) - macs;
          int t = cross[a * D + b];
          v128_t e = wasm_f32x4_add(
            wasm_f32x4_add(wasm_v128_load(cost + a * G4 + g), wasm_v128_load(PA + ((uintptr_t)a * stride + t) * G4 + g)),
            wasm_f32x4_sub(tb, wasm_v128_load(PB + ((uintptr_t)b * stride + t) * G4 + g)));
          if (ex > 0) e = wasm_f32x4_add(e, wasm_f32x4_splat((float)(over * n * ex)));
          v128_t lt = wasm_f32x4_lt(e, best);
          best = wasm_v128_bitselect(e, best, lt);
          arg = wasm_v128_bitselect(wasm_i32x4_splat(a), arg, lt);
        }
        wasm_v128_store(next + b * G4 + g, wasm_f32x4_add(best, wasm_v128_load(un + b * G4 + g)));
        wasm_v128_store(bk + b * G4 + g, arg);
      }
    }
    float *tmp = cost; cost = next; next = tmp;
    heap_used = mark;
  }
  int bg = 0, bc = 0;
  double be = 1e18;
  for (int g = 0; g < G; g++)
    for (int c = 0; c < D; c++) {
      double v = cost[c * G4 + g] / n + pen[g];
      if (v < be) { be = v; bg = g; bc = c; }
    }
  outIdx[P - 1] = bc;
  for (int j = P - 1; j > 0; j--) outIdx[j - 1] = back[((uintptr_t)j * D + outIdx[j]) * G4 + bg];
  outG = bg;
  return be;
}

// The misfit of a code's shape. Inputs, written by rank.ts: the traced edge (height and place of every column), the cuts, the
// cutters to try (half the flat, slope of the sides, how unusual they are) and the blurs (kernels, what they cost).
#define MAXCUT 64
#define MAXBLUR 4
#define MAXTAP 64
double mAct[MAXC], mXt[MAXC], mSt[MAXP], mRoot[MAXP];
double mHalf[MAXCUT], mSlope[MAXCUT], mCost[MAXCUT];
double mKern[MAXBLUR * MAXTAP], mBlur[MAXBLUR];
int32_t mTaps[MAXBLUR]; // 0: not blurred
static double edge[MAXC + 2 * MAXTAP], soft[MAXC + 2];

double *p_mAct(void) { return mAct; }
double *p_mXt(void) { return mXt; }
double *p_mSt(void) { return mSt; }
double *p_mRoot(void) { return mRoot; }
double *p_mHalf(void) { return mHalf; }
double *p_mSlope(void) { return mSlope; }
double *p_mCost(void) { return mCost; }
double *p_mKern(void) { return mKern; }
double *p_mBlur(void) { return mBlur; }
int32_t *p_mTaps(void) { return mTaps; }

// The least misfit over all cutters and blurs. `cap` limits what one column adds, `unit` scales the sum. A trial ends as soon as
// it cannot be the best one, which leaves the minimum as it is.
double misfit(int n, int P, int cutters, int blurs, double cap, double unit) {
  if (n > MAXC || P > MAXP || cutters > MAXCUT || blurs > MAXBLUR) return -1.0;
  double best = __builtin_inf();
  double *E = edge + MAXTAP;
  for (int t = 0; t < cutters; t++) {
    if (mCost[t] >= best) continue;
    v128_t half = wasm_f64x2_splat(mHalf[t]), slope = wasm_f64x2_splat(mSlope[t]), zero = wasm_f64x2_splat(0.0);
    for (int i = 0; i < n; i += 2) {
      v128_t e = wasm_f64x2_splat(1.0), x = wasm_v128_load(mXt + i);
      for (int j = 0; j < P; j++) {
        v128_t d = wasm_f64x2_sub(wasm_f64x2_abs(wasm_f64x2_sub(x, wasm_f64x2_splat(mSt[j]))), half);
        e = wasm_f64x2_pmin(e, wasm_f64x2_add(wasm_f64x2_splat(mRoot[j]), wasm_f64x2_mul(wasm_f64x2_max(d, zero), slope)));
      }
      wasm_v128_store(E + i, e);
    }
    for (int i = 1; i <= MAXTAP; i++) { E[-i] = E[0]; if (i < MAXTAP) E[n - 1 + i] = E[n - 1]; }
    for (int b = 0; b < blurs; b++) {
      if (mCost[t] + mBlur[b] >= best) continue;
      const double *S = E;
      int taps = mTaps[b];
      if (taps) {
        const double *k = mKern + b * MAXTAP, *from = E - (taps - 1) / 2;
        for (int i = 0; i < n; i += 2) {
          v128_t sum = zero;
          for (int j = 0; j < taps; j++) sum = wasm_f64x2_add(sum, wasm_f64x2_mul(wasm_v128_load64_splat(k + j), wasm_v128_load(from + i + j)));
          wasm_v128_store(soft + i, sum);
        }
        S = soft;
      }
      v128_t dots = zero; // of the shape with the edge, and with itself
      for (int i = 0; i < n; i++) {
        v128_t s = wasm_v128_load64_splat(S + i);
        dots = wasm_f64x2_add(dots, wasm_f64x2_mul(s, wasm_v128_load64_lane(S + i, wasm_v128_load64_zero(mAct + i), 1)));
      }
      double q = wasm_f64x2_extract_lane(dots, 0) / wasm_f64x2_extract_lane(dots, 1), sum = 0.0;
      int i = 0;
      while (i < n) {
        int stop = i + 32 < n ? i + 32 : n;
        for (; i < stop; i++) {
          double d = mAct[i] - q * S[i];
          d *= d;
          sum += d < cap ? d : cap;
        }
        if (sum / unit + mCost[t] + mBlur[b] >= best) break;
      }
      double all = sum / unit + mCost[t] + mBlur[b];
      if (i >= n && all < best) best = all;
    }
  }
  return best;
}
