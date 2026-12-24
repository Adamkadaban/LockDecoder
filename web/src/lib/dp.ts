// Exact code search by dynamic programming over cuts. Mirrors train/dpdecode.py.
//
// For a fixed alignment (sx, dx, k) and datum (a, beta), the ideal bitting edge between two adjacent
// stations depends only on those two cuts, so the L1 fit error splits into pairwise terms and the
// best code vector is found exactly with a Viterbi pass. In each segment the left cut's capped
// V-profile is non-decreasing and the right cut's non-increasing, so the ideal edge follows the left
// cut up to their crossover; with per-code prefix sums each code pair costs one binary search
// (independent of the datum) and two lookups per datum. The alignment is searched coarse to fine.
import { CW, XS } from './geometry';
import type { Family } from './decode';
import { OPTS } from './options';
import { DPCORE_WASM } from './dpcore.wasm';

export interface Geometry {
  stationX(f: Family, sx: number, dx: number, k: number, xtip: number, xsh: number): number[];
  stationTrue(f: Family, sx: number, dx: number, k: number, xtip: number, xsh: number): number[];
  origin(f: Family, dx: number, xsh: number): number;
  hi(f: Family, xs: number[], sx: number): number;
}

const DP_SX = [0.9, 1.1, 0.01];
const DP_DX = [-0.08, 0.08, 0.01];
const DP_K = [-0.04, 0.04, 0.01];
const DP_K_TIP = [-0.04, 0.04, 0.005];
const DP_A_DEFAULT = [0.96, 0.98, 1.0, 1.02, 1.04];
const NO_PLATEAU_A = [0.92, 0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06, 1.08];
let DP_A = DP_A_DEFAULT;
const DP_BETA = Array.from({ length: 15 }, (_, i) => +(-0.07 + 0.01 * i).toFixed(3));
const DP_COARSE_A = [1.0];
const DP_COARSE_BETA = [-0.06, -0.03, 0.0, 0.03, 0.06];
const DP_TOPN = 4;
const DP_PATTERN = [0.01, 0.01, 0.01];
const DP_PATTERN_ITERS = 12;
/** Fit every n-th crop column (dpdecode.py DP_COL_STRIDE). */
const DP_COL_STRIDE = 2;
const DP_BETA_PRIOR = 0.3;
/** Fit penalty per depth step beyond the maker's adjacent-cut limit (dpdecode.py DP_OVER). */
const DP_OVER = 0.003;
let DP_A_PRIOR = 1.0;
// Expected depth-to-spacing scale ratio: cos of the measured long-axis tilt (1 without a measurement).
// The datum grid DP_A is relative to it and the horizontal scale grid is divided by it.
let aCenter = 1.0;
export function setACenter(c: number): void { aCenter = c; }
/** No uncut plateau behind the shoulder: wider, weakly tied depth-scale grid (see decode.py no_plateau). */
export function setNoPlateau(on: boolean): void {
  DP_A = on ? NO_PLATEAU_A : DP_A_DEFAULT;
  DP_A_PRIOR = on ? 0.1 : 1.0;
}

export interface DpFit { err: number; idx: number[]; a: number; beta: number }

// The Viterbi pass in WebAssembly with SIMD (wasm/dpcore.c): same arithmetic as the JavaScript below,
// several times faster. Instantiated on first use, in a worker or Node; null where unavailable.
interface Core {
  run: (n: number, P: number, D: number, G: number, macs: number, hf: number, slope: number, over: number) => number;
  mem: WebAssembly.Memory; ptr: Record<string, number>; outG: () => number;
}
let core: Core | null | undefined;
let useWasm = true;
/** For tests: run the JavaScript pass instead of WebAssembly. */
export function setWasm(on: boolean): void { useWasm = on; }
export function wasmActive(): boolean { return useWasm && getCore() !== null; }
function getCore(): Core | null {
  if (core !== undefined) return core;
  try {
    const bytes = Uint8Array.from(atob(DPCORE_WASM), (ch) => ch.charCodeAt(0));
    const ex = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports as any;
    const ptr: Record<string, number> = {};
    for (const k of ['colH', 'colXt', 'colP', 'xst', 'roots', 'sIdx', 'codes', 'GA', 'GB', 'GT', 'pen', 'outIdx']) ptr[k] = ex[`p_${k}`]();
    core = { run: ex.dp_core, mem: ex.memory, ptr, outG: ex.get_outG };
  } catch {
    core = null;
  }
  return core;
}

// Views of the core's input arrays, remade when its memory grows (the old buffer is detached).
interface Views { buf: ArrayBuffer; f: Record<string, Float64Array>; i: Record<string, Int32Array> }
let views: Views | null = null;
function coreViews(c: Core): Views {
  if (views && views.buf === c.mem.buffer) return views;
  const buf = c.mem.buffer;
  const f: Record<string, Float64Array> = {}, i: Record<string, Int32Array> = {};
  for (const k of ['colH', 'colXt', 'colP']) f[k] = new Float64Array(buf, c.ptr[k], 1024);
  for (const k of ['GA', 'GB', 'GT', 'pen']) f[k] = new Float64Array(buf, c.ptr[k], 2048);
  for (const k of ['xst', 'roots']) f[k] = new Float64Array(buf, c.ptr[k], 32);
  for (const k of ['sIdx', 'codes', 'outIdx']) i[k] = new Int32Array(buf, c.ptr[k], 32);
  views = { buf, f, i };
  return views;
}

/** Runs the core; dpFit has written the columns and datums straight into its memory. */
function wasmFit(c: Core, n: number, P: number, D: number, G: number, xst: number[], sIdx: Int32Array,
  f: Family): { err: number; idx: number[]; ga: number; gb: number } | null {
  const v = coreViews(c);
  v.f.xst.set(xst);
  v.f.roots.set(f.roots);
  v.i.sIdx.set(sIdx);
  v.i.codes.set(f.codes);
  const err = c.run(n, P, D, G, f.macs, f.flat / 2, f.slope, DP_OVER);
  if (!Number.isFinite(err)) return null;
  const w = coreViews(c);  // fresh views: the call may have grown the memory
  const idx = new Array<number>(P);
  for (let j = 0; j < P; j++) idx[j] = w.i.outIdx[j];
  const g = c.outG();
  return { err, idx, ga: w.f.GA[g], gb: w.f.GB[g] };
}

// Columns of the current profile that can be fitted (inside the blade, measured), found once per
// profile: XS increases with the column, so the columns left of a bound are a prefix of this list.
let colsFor: Float64Array | null = null;
let validAll = new Int32Array(CW), nValid = 0, validStrided = new Int32Array(CW), nStrided = 0;
function validColumns(h: Float64Array): void {
  if (colsFor === h) return;
  nValid = 0; nStrided = 0;
  for (let u = 0; u < CW; u++) {
    if (!(XS[u] > 0.03) || isNaN(h[u])) continue;
    validAll[nValid++] = u;
    if (u % DP_COL_STRIDE === 0) validStrided[nStrided++] = u;
  }
  colsFor = h;
}

/** numpy.arange(lo, hi + st / 2, st) */
function grid(lo: number, hi: number, st: number): number[] {
  const out: number[] = [];
  const n = Math.ceil((hi + st / 2 - lo) / st);
  for (let i = 0; i < n; i++) out.push(lo + i * st);
  return out;
}

// Reused buffers (the decoder runs in a single worker).
const colH = new Float64Array(CW), colXt = new Float64Array(CW), colP = new Float64Array(CW), colX = new Float64Array(CW);
let fbuf = new Float64Array(1 << 16);
function fb(n: number): Float64Array {
  if (fbuf.length < n) fbuf = new Float64Array(n * 2);
  return fbuf;
}

export function dpFit(f: Family, h: Float64Array, xtip: number, xsh: number, sx: number, dx: number, k: number,
  As: number[], Bs: number[], geo: Geometry, coarse = false): DpFit | null {
  const xs = geo.stationX(f, sx, dx, k, xtip, xsh);
  const P = f.pins;
  let xmin = Infinity, xmax = -Infinity;
  for (const x of xs) { if (x < xmin) xmin = x; if (x > xmax) xmax = x; }
  if (xmin < 0.02 || (!isNaN(xtip) && xmax > xtip - 0.05)) return null;
  const xst = geo.stationTrue(f, sx, dx, k, xtip, xsh);
  const hiX = geo.hi(f, xs, sx);
  const o = geo.origin(f, dx, xsh);
  validColumns(h);
  let anyCols = 0;
  while (anyCols < nValid && XS[validAll[anyCols]] < hiX) anyCols++;
  if (anyCols < 20) return null;
  const c = useWasm && OPTS.mcap <= 0 ? getCore() : null;
  const v = c ? coreViews(c) : null;
  const cH = v ? v.f.colH : colH, cXt = v ? v.f.colXt : colXt, cP = v ? v.f.colP : colP;
  let n = 0;
  for (let q = 0; q < nStrided; q++) {
    const u = validStrided[q];
    if (!(XS[u] < hiX)) break;
    const xm = XS[u] - o;
    const den = sx - k * xm;
    if (!(den > 0.1)) continue;
    const t = xm / den;
    cH[n] = h[u]; cXt[n] = t; cP[n] = 1 + k * t; colX[n] = XS[u]; n++;
  }
  const sIdx = new Int32Array(P);
  for (let i = 0; i < P; i++) { let c = 0; while (c < n && colX[c] < xs[i]) c++; sIdx[i] = c; }
  // The coarse grid fits the catalog top only; the candidate tops are tried in the fine search.
  const tops = OPTS.mcap > 0 || coarse ? [1.0] : OPTS.tops;
  const G = As.length * Bs.length * tops.length;
  const GA = v ? v.f.GA : new Float64Array(G), GB = v ? v.f.GB : new Float64Array(G);
  const GT = v ? v.f.GT : new Float64Array(G), pen = v ? v.f.pen : new Float64Array(G);
  for (let ia = 0, g = 0; ia < As.length; ia++) for (let ib = 0; ib < Bs.length; ib++) for (let it = 0; it < tops.length; it++, g++) {
    const A = As[ia] * aCenter;
    GA[g] = sx * A; GB[g] = Bs[ib]; GT[g] = tops[it];
    pen[g] = DP_BETA_PRIOR * Bs[ib] * Bs[ib] + DP_A_PRIOR * (A - aCenter) ** 2 + OPTS.topPrior * (tops[it] - 1) ** 2;
  }
  if (c) {
    const r = wasmFit(c, n, P, f.roots.length, G, xst, sIdx, f);
    if (r) return { err: r.err, idx: r.idx, a: r.ga / sx, beta: r.gb };
    // The core could not run: fall back to JavaScript with copies of its inputs.
    const w = coreViews(c);
    colH.set(w.f.colH.subarray(0, n)); colXt.set(w.f.colXt.subarray(0, n)); colP.set(w.f.colP.subarray(0, n));
    return jsFit(n, P, sIdx, xst, f, Float64Array.from(w.f.GA.subarray(0, G)), Float64Array.from(w.f.GB.subarray(0, G)),
      Float64Array.from(w.f.GT.subarray(0, G)), Float64Array.from(w.f.pen.subarray(0, G)), G, sx);
  }
  return jsFit(n, P, sIdx, xst, f, GA, GB, GT, pen, G, sx);
}

/** The Viterbi pass in JavaScript (also the reference for wasm/dpcore.c). */
function jsFit(n: number, P: number, sIdx: Int32Array, xst: number[], f: Family, GA: Float64Array, GB: Float64Array,
  GT: Float64Array, pen: Float64Array, G: number, sx: number): DpFit {
  const D = f.roots.length;
  const hf = f.flat / 2, slope = f.slope, roots = f.roots, codes = f.codes, macs = f.macs;
  // V-profile of station i, code c at column col, uncapped: the blade top depends on the datum (GT)
  // and is applied in err, or in the measured frame when the top is measured (OPTS.mcap).
  const mcap = OPTS.mcap, mcapMax = OPTS.mcapMax;
  const vcap = (i: number, c: number, col: number): number => {
    let d = Math.abs(colXt[col] - xst[i]) - hf;
    if (d < 0) d = 0;
    return roots[c] + d * slope;
  };
  // |h - model| for datum g at column col, where v is the profile (perspective applied here).
  const err = (g: number, col: number, v: number, hv: number): number => {
    if (mcap <= 0 && v > GT[g]) v = GT[g];
    let m = GB[g] + GA[g] * v / colP[col];
    if (mcap > 0) {
      let top = mcap / colP[col];
      if (mcapMax) { const st = GB[g] + GA[g] / colP[col]; if (st > top) top = st; }
      if (m > top) m = top;
    }
    return Math.abs(hv - m);
  };
  const unary = new Float64Array(G * P * D);
  for (let c = 0; c < D; c++) {
    for (let col = 0; col < sIdx[0]; col++) {
      const v = vcap(0, c, col), hv = colH[col];
      for (let g = 0; g < G; g++) unary[(g * P) * D + c] += err(g, col, v, hv);
    }
    for (let col = sIdx[P - 1]; col < n; col++) {
      const v = vcap(P - 1, c, col), hv = colH[col];
      for (let g = 0; g < G; g++) unary[(g * P + P - 1) * D + c] += err(g, col, v, hv);
    }
  }
  let cost = new Float64Array(G * D);
  for (let g = 0; g < G; g++) for (let c = 0; c < D; c++) cost[g * D + c] = unary[(g * P) * D + c];
  const back = new Int32Array(G * P * D);
  const cross = new Int32Array(D * D);
  for (let j = 0; j < P - 1; j++) {
    const c0 = sIdx[j], m = sIdx[j + 1] - c0, stride = m + 1;
    // Capped profiles of the two cuts over the segment, then prefix sums of the model error per datum.
    const VA = fb(2 * D * m + 2 * G * D * stride);
    const offVB = D * m, offPA = 2 * D * m, offPB = offPA + G * D * stride;
    for (let c = 0; c < D; c++) for (let t = 0; t < m; t++) {
      VA[c * m + t] = vcap(j, c, c0 + t);
      VA[offVB + c * m + t] = vcap(j + 1, c, c0 + t);
    }
    for (let g = 0; g < G; g++) {
      const ga = GA[g], gb = GB[g], gt = GT[g];
      for (let c = 0; c < D; c++) {
        let pa = offPA + (g * D + c) * stride, pb = offPB + (g * D + c) * stride;
        let sa = 0, sb = 0;
        VA[pa] = 0; VA[pb] = 0;
        for (let t = 0; t < m; t++) {
          const col = c0 + t, hv = colH[col], ip = 1 / colP[col];
          if (mcap > 0) {
            sa += err(g, col, VA[c * m + t], hv);
            sb += err(g, col, VA[offVB + c * m + t], hv);
          } else {
            const va = VA[c * m + t], vb = VA[offVB + c * m + t];
            sa += Math.abs(hv - (gb + ga * (va < gt ? va : gt) * ip));
            sb += Math.abs(hv - (gb + ga * (vb < gt ? vb : gt) * ip));
          }
          VA[++pa] = sa; VA[++pb] = sb;
        }
      }
    }
    for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) {
      let lo = 0, hi = m;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (VA[a * m + mid] >= VA[offVB + b * m + mid]) hi = mid; else lo = mid + 1;
      }
      cross[a * D + b] = lo;
    }
    const next = new Float64Array(G * D);
    for (let g = 0; g < G; g++) for (let b = 0; b < D; b++) {
      let best = 1e18, arg = 0;
      const pbBase = offPB + (g * D + b) * stride;
      const tailB = VA[pbBase + m];
      for (let a = 0; a < D; a++) {
        const ex = Math.abs(codes[a] - codes[b]) - macs;
        const t = cross[a * D + b];
        const e = cost[g * D + a] + VA[offPA + (g * D + a) * stride + t] + (tailB - VA[pbBase + t]) + (ex > 0 ? DP_OVER * n * ex : 0);
        if (e < best) { best = e; arg = a; }
      }
      next[g * D + b] = best + unary[(g * P + j + 1) * D + b];
      back[(g * P + j + 1) * D + b] = arg;
    }
    cost = next;
  }
  let bg = 0, bc = 0, be = 1e18;
  for (let g = 0; g < G; g++) for (let c = 0; c < D; c++) {
    const v = cost[g * D + c] / n + pen[g];
    if (v < be) { be = v; bg = g; bc = c; }
  }
  const idx = new Array<number>(P);
  idx[P - 1] = bc;
  for (let j = P - 1; j > 0; j--) idx[j - 1] = back[(bg * P + j) * D + idx[j]];
  return { err: be, idx, a: GA[bg] / sx, beta: GB[bg] };
}

/** A code the exact search saw, its best error and where. */
export interface Seen { err: number; codes: number[]; at: [number, number, number] }

export interface DpResult {
  seen?: Seen[]; // the best distinct codes at any visited alignment (rank.ts)
  err: number; sx: number; dx: number; k: number; a: number; beta: number; idx: number[];
}

/** Coarse alignment grid (reduced datum set), candidates sorted by error. */
export function dpCoarse(f: Family, h: Float64Array, xtip: number, xsh: number, geo: Geometry): DpResult[] {
  const cands: DpResult[] = [];
  const kg = f.stop === 'tip' ? DP_K_TIP : DP_K;
  for (const k of grid(kg[0], kg[1], kg[2]))
    for (const sx of grid(DP_SX[0] / aCenter, DP_SX[1] / aCenter, DP_SX[2]))
      for (const dx of grid(xsh + DP_DX[0], xsh + DP_DX[1], DP_DX[2])) {
        const r = dpFit(f, h, xtip, xsh, sx, dx, k, DP_COARSE_A, DP_COARSE_BETA, geo, true);
        if (r) cands.push({ err: r.err, sx, dx, k, a: r.a, beta: r.beta, idx: r.idx });
      }
  return cands.sort((p, q) => p.err - q.err);
}

/** Pattern search over (sx, dx, k) from the best `topn` distinct coarse minima, with exact codes and
 * the full datum grid at every point. */
export function dpDecode(f: Family, h: Float64Array, xtip: number, xsh: number, geo: Geometry,
  coarse?: DpResult[], topn = DP_TOPN): DpResult | null {
  const cands = coarse ?? dpCoarse(f, h, xtip, xsh, geo);
  if (!cands.length) return null;
  const picked: DpResult[] = [];
  for (const c of cands) {
    if (picked.every((p) => Math.abs(c.sx - p.sx) > 0.015 || Math.abs(c.dx - p.dx) > 0.015 || Math.abs(c.k - p.k) > 0.015)) picked.push(c);
    if (picked.length === topn) break;
  }
  // The pattern search revisits points; cache full-datum fits by alignment.
  const memo = new Map<string, { fit: DpFit; at: [number, number, number] } | null>();
  const fitFull = (sx: number, dx: number, k: number): DpFit | null => {
    const key = sx + ',' + dx + ',' + k;
    let r = memo.get(key);
    if (r === undefined) {
      const fit = dpFit(f, h, xtip, xsh, sx, dx, k, DP_A, DP_BETA, geo);
      r = fit && { fit, at: [sx, dx, k] };
      memo.set(key, r);
    }
    return r && r.fit;
  };
  let best: DpResult | null = null;
  for (const c of picked) {
    const r0 = fitFull(c.sx, c.dx, c.k);
    if (!r0) continue;
    let cur: DpResult = { err: r0.err, sx: c.sx, dx: c.dx, k: c.k, a: r0.a, beta: r0.beta, idx: r0.idx };
    let st = DP_PATTERN.slice();
    for (let it = 0; it < DP_PATTERN_ITERS; it++) {
      let nb = cur;
      for (const dk of [-st[2], 0, st[2]]) for (const dsx of [-st[0], 0, st[0]]) for (const ddx of [-st[1], 0, st[1]]) {
        if (dk === 0 && dsx === 0 && ddx === 0) continue;
        const r = fitFull(cur.sx + dsx, cur.dx + ddx, cur.k + dk);
        if (r && r.err < nb.err - 1e-9) nb = { err: r.err, sx: cur.sx + dsx, dx: cur.dx + ddx, k: cur.k + dk, a: r.a, beta: r.beta, idx: r.idx };
      }
      if (nb === cur) {
        if (st[0] <= DP_PATTERN[0] / 4) break;
        st = st.map((x) => x / 2);
      }
      cur = nb;
    }
    if (!best || cur.err < best.err) best = cur;
  }
  if (best) {
    const seen = new Map<string, Seen>();
    for (const r of memo.values()) {
      if (!r) continue;
      const key = r.fit.idx.join(), was = seen.get(key);
      if (!was) seen.set(key, { err: r.fit.err, codes: r.fit.idx.map((j) => f.codes[j]), at: r.at });
      else if (r.fit.err < was.err) { was.err = r.fit.err; was.at = r.at; }
    }
    best.seen = [...seen.values()].sort((a, b) => a.err - b.err).slice(0, 24);
  }
  return best;
}
