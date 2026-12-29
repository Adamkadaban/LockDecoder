// Choose between the codes that fit a traced edge, and between key types. Mirrors train/rank.py (see its
// description): every plausible code is scored on how well its shape fits and on what up to two rulers
// say about its depth, and the best code of every type competes with those of the other types.
import { coreViews, getCore } from './core';
import { CW, PX, XS } from './geometry';
import type { Family, Ruled, View } from './decode';
import type { Geometry, Seen } from './dp';
import type { StampCandidate } from './stamp';

// Fitted by train/fit_rank.py, in the order of FEATURES and TYPE_FEATURES in rank.py.
export const WEIGHTS = [-2.611, -0.283, -1.492, -0.315, -0.146, -1.162, -0.647, -1.004, -0.138];
export const TYPE_WEIGHTS = [0.155, -0.924, 0.311, -1.870, 0.876, 0.812, -0.100];
/** Steps by which each ruler has the edge above the true code, per maker: the uncut blade, then the ruler network on a key seen from
 * the back and from the front. */
const CENTRES: Record<string, [number, number, number]> = { SC: [0.23, 0.21, 0.38], KW: [-0.05, 0.03, -0.12], AM: [-0.03, -0.16, 0.23], BE: [0.21, 0.00, 0.00], NA: [0.00, 0.15, 0.15] };
/** Share of a step by which deep cuts read shallower than they are, per step of depth. */
const CONTRAST = -0.025;
/** How uncommon a type is: 0 everyday, 1 its longer sibling or the key of many apartment mailboxes, 2 the rest, 3 a look-alike of one
 * of those. */
const RARE: Record<string, number> = { KW1: 0, SC1: 0, AM5: 0, KW10: 1, SC4: 1, AM: 1, NA5: 1, LSA5: 3, Y1B: 3, Y2B: 3 };
export const rarity = (f: Family): number => RARE[f.id] ?? 2;
/** No looks rule a type out: copies come with off-brand heads. */
const LOOKS_FLOOR = 0.02;
/** The types the network that looks at the head and the blade tells apart, in the order of its output (train/keytype.py). */
export const LOOKS = ['SC1', 'SC4', 'KW1', 'KW10', 'Y1', 'Y2', 'WR5', 'M1', 'SA', 'AR', 'AM', 'AM5', 'BEST7', 'SA5', 'WR6', 'CR6', 'KW1P', 'LW4', 'LW5', 'NA5'];
/** Keys that look alike before they are cut. */
const SAME_BLANK: Record<string, string> = { KW1P: 'KW1', LSA5: 'SA5', Y1B: 'Y1', Y2B: 'Y2' };
/** The type whose blank a type is cut on, and whose head its keys have: the maker, by the first letters. */
const blank = (id: string) => SAME_BLANK[id] ?? id, maker = (id: string) => blank(id).slice(0, id[0] === 'Y' ? 1 : 2);

const SEEN = 14;
const SCALES = Array.from({ length: 33 }, (_, i) => 0.84 + i * 0.01);
const SLOPES = [-0.35, 0, 0.35];
const NEGLIGIBLE = 12;

// One cutter leaves the whole edge: its flat, the slope of its sides and the photo's blur are fitted per code.
const FLATS = [0.6, 0.9, 1.2, 1.5, 1.9];
const SIDES = [0.74, 0.8, 0.87, 0.94, 1.0, 1.08];
const BLURS = [0, 0.018, 0.035], BLUR_COST = [0, 0.1, 0.3];
const CUTTERS = FLATS.flatMap((flat) => SIDES.map((side) => ({ flat, side, cost: Math.log(flat / 1.1) ** 2 + 12 * Math.log(side / 0.97) ** 2 })));
/** What one column can add to the misfit at most, and the unit it is counted in. */
const COLUMN_MOST = 0.0025, MISFIT_UNIT = 2 * 0.012 ** 2 * 8;
const KERNELS = BLURS.map((b) => {
  if (!b) return null;
  const s = b * PX, r = Math.floor(4 * s + 0.5), k = new Float64Array(2 * r + 1);
  let t = 0;
  for (let i = -r; i <= r; i++) t += k[i + r] = Math.exp(-0.5 * (i / s) ** 2);
  return k.map((v) => v / t);
});

type Align = [number, number, number]; // sx, dx, k

export interface Candidate {
  codes: number[]; at: Align; view: View; z: number;
  stamp: number; // evidence of the digits read on the head, part of z
  behind: number; // how far the edge alone puts it behind the best code
}

/** What a code measures at an alignment, kept for when the digits on the head are known: its score without the profile's misfit,
 * and that once it was needed, as it takes longest. */
export interface Row { codes: number[]; at: Align; view: View; base: number; r: number[]; M: Measured; misfit?: number }

const soft = (v: number, width: number) => Math.log1p((v / width) ** 2);

export function median(v: number[]): number {
  const s = v.slice().sort((a, b) => a - b), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// Digits read on the key's head, as measured on real photos (train/rank.py): how often a number with a digit per cut is the key's
// code and how often one of another length is part of it; the least share of misread digits, which otherwise is what the text
// reader's confidence lacks to 1; how often digits are missing at an end or one is added, and how often a code is stamped tip
// first. Less evidence than STAMP_MIN does not count.
/** The traced edge agrees with a stamped code that it puts less than this behind the best one. */
export const STAMP_AGREES = 8;
const STAMP_WHOLE = 0.7, STAMP_OTHER = 0.3, STAMP_ERROR = 0.01, STAMP_PART = 0.06, STAMP_BACK = 0.03, STAMP_MIN = 2;

/** How much likelier the digits read on the head are if this code is stamped there than if they are some other number (a
 * log); the best of `stamps` counts. */
export function stampEvidence(codes: number[], stamps: StampCandidate[]): number {
  const n = codes.length, code = codes.map((c) => c % 10), back = code.slice().reverse();
  let best = 0;
  for (const { digits, conf } of stamps) {
    const extra = digits.length - n;
    if (digits.length < 4 || extra > 1) continue;
    const p = (extra ? STAMP_OTHER : STAMP_WHOLE) * Math.min(Math.max((conf - 0.45) / 0.45, 0.02), 1), wrong = Math.min(Math.max(1 - conf, STAMP_ERROR), 0.5);
    const ways: [number[], number, number][] = extra ? [[code, 0, STAMP_PART], [code, -extra, STAMP_PART]] : [[code, 0, 1], [back, 0, STAMP_BACK]];
    for (const [c, at, share] of ways) { // the digits start at cut `at` of c
      let r = share;
      for (let i = 0; i < digits.length; i++) if (at + i >= 0 && at + i < n) r *= +digits[i] === c[at + i] ? 10 * (1 - wrong) : (10 * wrong) / 9;
      best = Math.max(best, Math.log1p((p / (1 - p)) * r));
    }
  }
  return best >= STAMP_MIN ? best : 0;
}

/** How much the makers' names and numbers of blanks read on the head speak for a type (a log). */
export const nameEvidence = (f: Family, stamps: StampCandidate[]): number => stamps.reduce((s, c) => s + (c.types?.includes(f.id) ? c.conf : 0), 0);

/** Types whose keys never carry their code, so that digits on the head are some other number. */
const UNCODED = ['NA5'];
/** What is read on the head as far as it can concern a type. */
export const stampsFor = (f: Family, stamps: StampCandidate[]): StampCandidate[] => (UNCODED.includes(f.id) ? stamps.filter((s) => s.types) : stamps);

/** The least a code of a type can score, as the traced edge may not be the key's at all: another key's, a shadow, on a wrong
 * scale. That is the likelier the worse even the best code scores. */
const edgeFloor = (f: Family, best: number) => best + Math.min(-0.56 * (best + 10), 3) - f.pins * Math.log(f.codes.length);

/** The digits read on the head that are a whole code of a type, tip first too, or one with a digit added. Depth 10 is stamped
 * as 0. */
export function stampedCodes(f: Family, stamps: StampCandidate[]): number[][] {
  const depths = (d: string) => f.codes.filter((c) => c % 10 === +d), n = f.pins, whole = new Set<string>();
  for (const { digits: s } of stampsFor(f, stamps)) {
    if (s.length === n) whole.add(s).add([...s].reverse().join(''));
    else if (s.length === n + 1) whole.add(s.slice(0, n)).add(s.slice(-n));
  }
  return [...whole].flatMap((s) => [...s].reduce<number[][]>((codes, d) => codes.flatMap((c) => depths(d).map((v) => [...c, v])), [[]]));
}

interface Measured { m: number[]; act: Float64Array; xt: Float64Array; n: number; st: number[] }

/** Cut heights and everything else that depends only on the alignment. */
function measure(f: Family, v: View, p: Align, geo: Geometry): Measured {
  const [sx, dx, k] = p, h = v.h, xsh = v.usual ? v.xsh : 0;
  const st = geo.stationTrue(f, sx, dx, k, v.xtip, xsh), o = geo.origin(f, dx, xsh);
  const hi = geo.hi(f, geo.stationX(f, sx, dx, k, v.xtip, xsh), sx), half = Math.max(f.flat / 2, 0.03);
  const at: number[][] = st.map(() => []), act = new Float64Array(CW), xs = new Float64Array(CW);
  let n = 0;
  for (let u = 0; u < CW; u++) {
    const xm = XS[u] - o, den = sx - k * xm;
    if (!(den > 0.1) || isNaN(h[u])) continue;
    const xt = xm / den, a = h[u] * (1 + k * xt);
    for (let j = 0; j < st.length; j++) if (Math.abs(xt - st[j]) < half) at[j].push(a);
    if (!(XS[u] > 0.03 && XS[u] < hi)) continue;
    act[n] = a;
    xs[n++] = xt;
  }
  return { m: at.map((q) => (q.length > 1 ? median(q) : NaN)), act, xt: xs, n, st };
}

export const OPTIMIZED = 12;

/** Misfit of the traced edge against the best edge one cutter can leave at these depths. */
function profile(f: Family, r: number[], M: Measured): number {
  const { st, act, xt } = M, P = st.length, core = getCore(), views = core && coreViews(core), v = views?.f;
  const X = v ? v.mXt : new Float64Array(M.n), A = v ? v.mAct : new Float64Array(M.n);
  let n = 0;
  for (let i = 0; i < M.n; i++) if (xt[i] > st[0] - 0.3 && xt[i] < st[P - 1] + 0.12) { X[n] = xt[i]; A[n++] = act[i]; }
  if (n <= 40) return 10;
  if (!core || !views || !v) return Math.min(shapeMisfit(f, r, st, X, A, n) / 6, 20);
  v.mSt.set(st);
  v.mRoot.set(r);
  CUTTERS.forEach(({ flat, side, cost }, i) => { v.mHalf[i] = (f.flat * flat) / 2; v.mSlope[i] = f.slope * side; v.mCost[i] = cost; });
  if (!views.i.mTaps[1]) KERNELS.forEach((k, b) => { v.mBlur[b] = BLUR_COST[b]; if (k) { v.mKern.set(k, b * 64); views.i.mTaps[b] = k.length; } });
  return Math.min(core.misfit(n, P, CUTTERS.length, KERNELS.length, COLUMN_MOST, MISFIT_UNIT) / 6, 20);
}

/** The least misfit over all cutters and blurs, in TypeScript (also the reference for misfit in wasm/dpcore.c). */
function shapeMisfit(f: Family, r: number[], st: number[], X: Float64Array, A: Float64Array, n: number): number {
  const E = new Float64Array(n), B = new Float64Array(n);
  let best = Infinity;
  for (const { flat, side, cost } of CUTTERS) {
    const half = (f.flat * flat) / 2, slope = f.slope * side;
    for (let i = 0; i < n; i++) {
      let e = 1;
      for (let j = 0; j < st.length; j++) { const v = r[j] + Math.max(Math.abs(X[i] - st[j]) - half, 0) * slope; if (v < e) e = v; }
      E[i] = e;
    }
    for (let b = 0; b < KERNELS.length; b++) {
      const k = KERNELS[b];
      let S = E;
      if (k) {
        S = B;
        const half = (k.length - 1) / 2;
        for (let i = 0; i < n; i++) {
          let t = 0;
          for (let j = 0; j < k.length; j++) { const q = i + j - half; t += k[j] * E[q < 0 ? 0 : q >= n ? n - 1 : q]; }
          B[i] = t;
        }
      }
      let ea = 0, ee = 0;
      for (let i = 0; i < n; i++) { ea += S[i] * A[i]; ee += S[i] * S[i]; }
      const q = ea / ee;
      let sum = 0;
      for (let i = 0; i < n; i++) { const d = A[i] - q * S[i]; sum += Math.min(d * d, COLUMN_MOST); }
      best = Math.min(best, sum / MISFIT_UNIT + cost + BLUR_COST[b]);
    }
  }
  return best;
}

/** How many times as fast WebAssembly does the same work as JavaScript here. More than OPTIMIZED times means that the browser runs
 * JavaScript without its optimizing compiler, as Chrome does where "JavaScript optimization & security" is set to security. */
export function wasmGain(): number {
  const f = { flat: 0.1, slope: 1 } as Family, n = 400, st = [0.7, 1.15, 1.6, 2.05, 2.5], r = [0.9, 0.7, 0.8, 0.6, 0.7];
  const xt = Float64Array.from({ length: n }, (_, i) => 0.45 + i * 0.005), act = xt.map((x) => 0.75 + 0.2 * Math.sin(9 * x));
  const M: Measured = { m: [], act, xt, n, st };
  const speed = (work: () => void) => {
    let runs = 0, ms = 0;
    for (const t = performance.now(); ms < 8; ms = performance.now() - t) { work(); runs++; } // some browsers' clocks only count whole milliseconds
    return runs / ms;
  };
  // An optimizing compiler that has much else to do may take a while, so JavaScript that seems slow gets more time.
  let js = 0, wasm = 0;
  for (let i = 0, end = performance.now() + 600; i < 3 || (wasm > OPTIMIZED * js && performance.now() < end); i++) {
    js = Math.max(js, speed(() => shapeMisfit(f, r, st, xt, act, n)));
    wasm = Math.max(wasm, speed(() => profile(f, r, M)));
  }
  return wasm / js;
}

/** What the search saw, whole-key shifts of its best, single-cut changes, and codes read off the cut heights. */
function candidates(f: Family, seen: Seen[], heights: (p: Align) => number[]): { codes: number[]; at: Align; err: number | null }[] {
  const found = new Map<string, { codes: number[]; at: Align; err: number | null }>();
  const lo = f.codes[0], hi = f.codes[f.codes.length - 1], st = f.codes[1] - f.codes[0];
  const clip = (v: number) => Math.min(hi, Math.max(lo, v));
  const add = (codes: number[], at: Align, err: number | null = null) => {
    const key = codes.join();
    if (!found.has(key) && codes.every((v) => v >= lo && v <= hi)) found.set(key, { codes, at, err });
  };
  for (const s of seen.slice(0, SEEN)) add(s.codes, s.at, s.err);
  for (const s of seen.slice(0, 5)) for (const by of [-2, -1, 1, 2]) {
    add(s.codes.map((v) => v + by * st), s.at);
    add(s.codes.map((v) => clip(v + by * st)), s.at);
  }
  for (const c of [...found.values()].slice(0, 2)) for (let i = 0; i < c.codes.length; i++) for (const by of [-st, st]) {
    add(c.codes.map((v, j) => (j === i ? v + by : v)), c.at);
  }
  const tried = new Map<string, Align>();
  for (const s of seen.slice(0, 8)) if (!tried.has(s.at.join())) tried.set(s.at.join(), s.at);
  for (const p of [...tried.values()].slice(0, 4)) {
    const m = heights(p);
    if (m.some(isNaN)) continue;
    for (const q of SCALES) for (const sl of SLOPES) {
      add(m.map((v, j) => {
        const t = v / q - sl * (-1 + (2 * j) / (f.pins - 1)) * f.increment;
        let b = 0;
        for (let i = 1; i < f.roots.length; i++) if (Math.abs(f.roots[i] - t) < Math.abs(f.roots[b] - t)) b = i;
        return f.codes[b];
      }), p);
    }
  }
  return [...found.values()];
}

/** Median height of the edge at every cut, in the ruler's key coordinates, for the shifts that cover all of them. */
function rulerHeights(f: Family, X: Float64Array, Y: Float64Array): { d: number; m: number[] }[] {
  const w = Math.max(f.flat / 2, 0.03), out: { d: number; m: number[] }[] = [];
  for (let a = 0; a < 25; a++) {
    const d = -0.12 + a * 0.01, m: number[] = [];
    for (let j = 0; j < f.pins; j++) {
      const s = f.first + j * f.spacing, q: number[] = [];
      for (let i = 0; i < X.length; i++) if (Math.abs(X[i] - d - s) < w) q.push(Y[i]);
      if (!q.length) break;
      m.push(median(q));
    }
    if (m.length === f.pins) out.push({ d, m });
  }
  return out;
}

/** Depth steps by which the edge lies above a code, by the ruler, and how much that differs between the cuts. */
function rulerDepth(f: Family, rows: { d: number; m: number[] }[], roots: number[]): [number, number] {
  let best = Infinity, at = 0, spread = 0;
  for (const { d, m } of rows) {
    const e = m.map((v, j) => (v - roots[j]) / f.increment), c = median(e);
    const r = Math.sqrt(e.reduce((s, v) => s + (v - c) ** 2, 0) / e.length), q = r + 3 * Math.abs(d);
    if (q < best) { best = q; at = c; spread = r; }
  }
  return [Math.min(6, Math.max(-6, at)), spread];
}

/** The same for types whose cuts are placed from the tip, which the ruler does not place: from the height it gives the edge at
 * every cut, or null where the edge does not show them all. */
function depthBeside(f: Family, tall: number[], roots: number[]): [number, number] | null {
  return tall.some(isNaN) ? null : rulerDepth(f, [{ d: 0, m: tall }], roots);
}

/** Where the shoulder on the bitting side was traced, in the type's own frame, for blanks on which it can lie ahead. */
function stepAt(f: Family, v: View, [sx, dx, k]: Align): number {
  const x = v.step - dx;
  return f.ahead ? x / Math.max(sx - k * x, 0.1) : 0;
}

/** The candidate codes of one type over all views, or only the code `only`, with what they measure. `ruler`: where it puts the
 * edge, or for types whose cuts are placed from the tip the height it gives every column. */
export function measureCodes(f: Family, views: { view: View; seen: Seen[] }[], ruler: Ruled | Float64Array | null, front: boolean, geo: Geometry,
  only?: string): Row[] {
  const W = WEIGHTS, centre = CENTRES[f.id.slice(0, 2)] ?? [0, 0, 0];
  const steps = ruler && 'x' in ruler ? rulerHeights(f, ruler.x, ruler.y) : [], half = Math.max(f.flat / 2, 0.03);
  const all: Row[] = [];
  for (const { view, seen } of views) {
    const memo = new Map<string, Measured>(), beside = new Map<string, number[]>();
    const tall = (p: Align, y: Float64Array): number[] => {
      const key = p.join();
      let r = beside.get(key);
      if (!r) beside.set(key, (r = geo.stationX(f, ...p, view.xtip, view.xsh).map((x) => median([...y].filter((v, u) => Math.abs(XS[u] - x) < half && isFinite(v))))));
      return r;
    };
    const at = (p: Align): Measured => {
      const key = p.join();
      let r = memo.get(key);
      if (!r) memo.set(key, (r = measure(f, view, p, geo)));
      return r;
    };
    const miss = seen[Math.min(seen.length, SEEN) - 1].err;
    for (const c of candidates(f, seen, (p) => at(p).m)) {
      if (only !== undefined && c.codes.join() !== only) continue;
      const k = c.at[2], M = at(c.at);
      const roots = c.codes.map((v) => f.roots[f.codes.indexOf(v)]);
      const js = M.m.map((_, j) => j).filter((j) => !isNaN(M.m[j]));
      if (js.length < f.pins - 1) continue;
      const m = js.map((j) => M.m[j]), r = js.map((j) => roots[j]), n = js.length;
      // The uncut blade behind the shoulder: where even the first cut's side has run out.
      const free: number[] = [], from = Math.max(stepAt(f, view, c.at), 0) + 0.05;
      for (let i = 0; i < M.n; i++) {
        const x = M.xt[i];
        if (!(x < M.st[0] && x > from)) continue;
        let e = Infinity;
        for (let j = 0; j < f.pins; j++) e = Math.min(e, roots[j] + Math.max(Math.abs(x - M.st[j]) - f.flat / 2, 0) * f.slope);
        if (e > 1.03) free.push(M.act[i]);
      }
      const top = free.length >= 5 ? median(free) : NaN;
      const height = median(m.map((v, i) => v / top - r[i])) / f.increment;
      // Residuals after one scale (depth steps): a slope along the blade, a slope with depth, the rest.
      let rr = 0, mr = 0, mean = 0;
      for (let i = 0; i < n; i++) { rr += r[i] * r[i]; mr += m[i] * r[i]; mean += r[i] / n; }
      let xx = 0.3, dd = 0.3, xd = 0, xe = 0, de = 0;
      const x = js.map((j) => (j / (f.pins - 1)) * 2 - 1), z = r.map((v) => (v - mean) / f.increment / 3);
      const res = m.map((v, i) => ((v * rr) / mr - r[i]) / f.increment);
      for (let i = 0; i < n; i++) { xx += x[i] * x[i]; dd += z[i] * z[i]; xd += x[i] * z[i]; xe += x[i] * res[i]; de += z[i] * res[i]; }
      const det = xx * dd - xd * xd, a = (xe * dd - de * xd) / det, b = (de * xx - xe * xd) / det;
      let rest = 0;
      for (let i = 0; i < n; i++) rest += (res[i] - a * x[i] - b * z[i]) ** 2 / n;
      const spread = Math.min(3 * Math.sqrt((dd - 0.3) / n), 2.5);
      let u = W[0] * Math.min(rest / 0.0144 / 5, 20) + W[1] * Math.min((c.err ?? miss) / 0.005, 20) + W[2] * Math.min((k / 0.03) ** 2 / 5, 20);
      u += W[4] * soft((b / 3 - CONTRAST) * spread, 0.09);
      u += isNaN(top) ? W[8] : W[6] * soft(height - centre[0], 0.4);
      const said = steps.length ? rulerDepth(f, steps, roots) : ruler instanceof Float64Array ? depthBeside(f, tall(c.at, ruler), roots) : null;
      if (said) {
        const [deep, spread] = said;
        u += W[5] * soft(spread, 0.2) + W[7] * soft(deep - centre[front ? 2 : 1], 0.4);
      }
      all.push({ codes: c.codes, at: c.at, view, base: u, r: roots, M });
    }
  }
  return all;
}

/** The codes among `rows`, each once, best first. `stamps`: digits read on the head. */
export function rankCodes(f: Family, rows: Row[], stamps: StampCandidate[] = []): Candidate[] {
  // The profile's misfit only lowers a score: codes that have no chance go without.
  let best = -Infinity;
  stamps = stampsFor(f, stamps);
  const kept: (Candidate & { edge: number })[] = [], out = new Map<string, Candidate>();
  for (const c of rows.slice().sort((p, q) => q.base - p.base)) {
    const stamp = stampEvidence(c.codes, stamps);
    if (c.base < best - NEGLIGIBLE && !stamp) continue;
    const edge = c.base + WEIGHTS[3] * (c.misfit ??= profile(f, c.r, c.M));
    best = Math.max(best, edge);
    kept.push({ codes: c.codes, at: c.at, view: c.view, z: edge, stamp, behind: 0, edge });
  }
  const floor = kept.some((c) => c.stamp) ? edgeFloor(f, best) : -Infinity;
  for (const { edge, ...c } of kept) {
    const z = Math.max(edge, floor) + Math.log1p(Math.exp(-Math.abs(edge - floor))) + c.stamp, key = c.codes.join(), was = out.get(key);
    if (!was || z > was.z) out.set(key, { ...c, z, behind: best - edge });
  }
  return [...out.values()].sort((p, q) => q.z - p.z);
}

/** Log-probabilities of a type's maker by the looks of the key's head, and of its blank by those of the blade (p: both in the order
 * of LOOKS), each relative to the likeliest one's. */
export function looksScores(f: Family, p: number[][] | null | undefined): number[] {
  return p?.map((row, view) => {
    const group = view ? blank : maker, q = new Map<string, number>();
    LOOKS.forEach((id, i) => q.set(group(id), (q.get(group(id)) ?? 0) + row[i]));
    return Math.log(Math.max(q.get(group(f.id))!, LOOKS_FLOOR) / Math.max(...q.values(), LOOKS_FLOOR));
  }) ?? [0, 0];
}

/** How deep the last cut is (tenths of a blade height) if the edge does not rise again beyond it, as it does after any
 * real cut: then it is the slope of the tip. */
function oneSide(f: Family, c: Candidate, geo: Geometry): number {
  const v = c.view, [sx, dx, k] = c.at, { m } = measure(f, v, c.at, geo);
  const x = geo.stationX(f, sx, dx, k, v.xtip, v.usual ? v.xsh : 0)[f.pins - 1] + (sx * f.flat) / 2, y: number[] = [];
  for (let u = 0; u < CW; u++) if (XS[u] > x && XS[u] < v.xtip - 0.02 && isFinite(v.h[u])) y.push(v.h[u]);
  if (y.length < 12 || m.some(isNaN)) return 0;
  const r = c.codes.map((q) => f.roots[f.codes.indexOf(q)]), n = y.length;
  let mr = 0, mm = 0, top = -Infinity, start = 0;
  for (let j = 0; j < m.length; j++) { mr += m[j] * r[j]; mm += m[j] * m[j]; }
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = i - 2; j <= i + 2; j++) s += y[Math.min(Math.max(j, 0), n - 1)] / 5;
    if (i === 0) start = s;
    top = Math.max(top, s);
  }
  return 10 * Math.max(0, 1 - r[r.length - 1]) * Math.min(Math.max(1 - ((top - start) * mr) / mm / 0.03, 0), 1);
}

/** Score of a type's best code against those of other types, without the evidence of a stamp. */
export function typeScore(f: Family, c: Candidate, looks: number[][] | null | undefined, geo: Geometry): number {
  const v = c.view, [sx, dx, k] = c.at, tip = v.xtip - dx; // the blade's length as it is, not as perspective shows it
  const far = f.stop !== 'tip' && isFinite(tip) ? tip / Math.max(sx - k * tip, 0.1) - (f.first + (f.pins - 1) * f.spacing + f.tail) : 0;
  const F = [c.z - c.stamp, soft(Math.max(far, 0), 0.2), Math.max(0, f.pins - 5), rarity(f), ...looksScores(f, looks),
    f.stop === 'tip' ? 0 : oneSide(f, c, geo)];
  return F.reduce((s, x, i) => s + x * TYPE_WEIGHTS[i], 0);
}
