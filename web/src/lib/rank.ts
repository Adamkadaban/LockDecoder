// Choose between the codes that fit a traced edge, and between key types. Mirrors train/rank.py (see its
// description): every plausible code is scored on how well its shape fits and on what up to two rulers
// say about its depth, and the best code of every type competes with those of the other types.
import { CW, PX, XS } from './geometry';
import type { Family, View } from './decode';
import type { Geometry, Seen } from './dp';
import type { StampCandidate } from './stamp';

// Fitted by train/fit_rank.py, in the order of FEATURES and TYPE_FEATURES in rank.py.
export const WEIGHTS = [-2.611, -0.283, -1.492, -0.315, -0.146, -1.162, -0.647, -1.004, -0.138];
export const TYPE_WEIGHTS = [0.684, -1.964, -0.002, 0.970, -1.952, 1.000, 0.572, -0.488];
/** Steps each ruler reads too deep at the true code, per maker: the uncut blade, then the ruler network on a key seen from
 * the back and from the front. */
const CENTRES: Record<string, [number, number, number]> = { SC: [0.10, 0.09, 0.19], KW: [-0.05, 0.03, -0.12], AM: [-0.03, -0.16, 0.23], BE: [0.21, 0.00, 0.00] };
/** Share of a step by which deep cuts read shallower than they are, per step of depth. */
const CONTRAST = -0.025;
/** How uncommon a type is: 0 everyday, 1 its longer sibling, 2 the rest, 3 a look-alike of one of those. */
const RARE: Record<string, number> = { KW1: 0, SC1: 0, AM5: 0, KW10: 1, SC4: 1, AM: 1, LSA5: 3 };
/** No head rules a type out: copies come with off-brand heads. */
const HEAD_FLOOR = 0.05;
const MAKERS = ['Kwikset', 'Schlage', 'American'];

const SEEN = 14;
const SCALES = Array.from({ length: 33 }, (_, i) => 0.84 + i * 0.01);
const SLOPES = [-0.35, 0, 0.35];
const NEGLIGIBLE = 12;

// One cutter leaves the whole edge: its flat, the slope of its sides and the photo's blur are fitted per code.
const FLATS = [0.6, 0.9, 1.2, 1.5, 1.9];
const SIDES = [0.74, 0.8, 0.87, 0.94, 1.0, 1.08];
const BLURS = [0, 0.018, 0.035], BLUR_COST = [0, 0.1, 0.3];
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

/** The least a code of a type can score, as the traced edge may not be the key's at all: another key's, a shadow, on a wrong
 * scale. That is the likelier the worse even the best code scores. */
const edgeFloor = (f: Family, best: number) => best + Math.min(-0.56 * (best + 10), 3) - f.pins * Math.log(f.codes.length);

/** The digits read on the head that are a whole code of a type, tip first too, or one with a digit added. Depth 10 is stamped
 * as 0. */
function stampedCodes(f: Family, stamps: StampCandidate[]): number[][] {
  const depths = (d: string) => f.codes.filter((c) => c % 10 === +d), n = f.pins, whole = new Set<string>();
  for (const { digits: s } of stamps) {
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

/** Misfit of the traced edge against the best edge one cutter can leave at these depths. */
function profile(f: Family, r: number[], M: Measured): number {
  const { st, act, xt } = M, P = st.length, idx: number[] = [];
  for (let i = 0; i < M.n; i++) if (xt[i] > st[0] - 0.3 && xt[i] < st[P - 1] + 0.12) idx.push(i);
  const n = idx.length;
  if (n <= 40) return 10;
  const E = new Float64Array(n), B = new Float64Array(n);
  let best = Infinity;
  for (const flat of FLATS) for (const side of SIDES) {
    const half = (f.flat * flat) / 2, slope = f.slope * side;
    for (let i = 0; i < n; i++) {
      let e = 1;
      const x = xt[idx[i]];
      for (let j = 0; j < P; j++) { const v = r[j] + Math.max(Math.abs(x - st[j]) - half, 0) * slope; if (v < e) e = v; }
      E[i] = e;
    }
    const cost = Math.log(flat / 1.1) ** 2 + 12 * Math.log(side / 0.97) ** 2;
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
      for (let i = 0; i < n; i++) { ea += S[i] * act[idx[i]]; ee += S[i] * S[i]; }
      const q = ea / ee;
      let sum = 0;
      for (let i = 0; i < n; i++) { const d = act[idx[i]] - q * S[i]; sum += Math.min(d * d, 0.0025); }
      best = Math.min(best, sum / (2 * 0.012 ** 2 * 8) + cost + BLUR_COST[b]);
    }
  }
  return Math.min(best / 6, 20);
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

/** Depth steps by which the edge lies below a code, by the ruler, and how much that differs between the cuts. */
function rulerDepth(f: Family, rows: { d: number; m: number[] }[], roots: number[]): [number, number] {
  let best = Infinity, at = 0, spread = 0;
  for (const { d, m } of rows) {
    const e = m.map((v, j) => (v - roots[j]) / f.increment), c = median(e);
    const r = Math.sqrt(e.reduce((s, v) => s + (v - c) ** 2, 0) / e.length), q = r + 3 * Math.abs(d);
    if (q < best) { best = q; at = c; spread = r; }
  }
  return [Math.min(6, Math.max(-6, at)), spread];
}

/** Where a code fits best among the views and alignments the search tried, and its error there (decode.ts placed). */
export type Place = (codes: number[]) => { view: View; at: Align; err: number };

/** The candidate codes of one type over all views, each once, best first. `stamps`: digits read on the head; those that are
 * a whole code are candidates themselves. */
export function rankCodes(f: Family, views: { view: View; seen: Seen[] }[], ruler: { x: Float64Array; y: Float64Array } | null, front: boolean, geo: Geometry,
  stamps: StampCandidate[] = [], placed?: Place): Candidate[] {
  const W = WEIGHTS, centre = CENTRES[f.id.slice(0, 2)] ?? [0, 0, 0];
  const steps = ruler && f.stop !== 'tip' ? rulerHeights(f, ruler.x, ruler.y) : [];
  const all: (Candidate & { r: number[]; M: Measured })[] = [];
  const add = (view: View, seen: Seen[], only?: string) => {
    const memo = new Map<string, Measured>();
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
      const free: number[] = [];
      for (let i = 0; i < M.n; i++) {
        const x = M.xt[i];
        if (!(x < M.st[0] && x > 0.05)) continue;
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
      if (steps.length) {
        const [deep, spread] = rulerDepth(f, steps, roots);
        u += W[5] * soft(spread, 0.2) + W[7] * soft(deep - centre[front ? 2 : 1], 0.4);
      }
      all.push({ codes: c.codes, at: c.at, view, z: u, stamp: stampEvidence(c.codes, stamps), behind: 0, r: roots, M });
    }
  };
  for (const { view, seen } of views) add(view, seen);
  if (placed && views.length) for (const codes of stampedCodes(f, stamps)) {
    const key = codes.join();
    if (all.some((c) => c.codes.join() === key)) continue;
    const { view, at, err } = placed(codes);
    add(view, [{ err, codes, at }], key);
  }
  // The profile's misfit takes longest and only lowers a score: codes that have no chance go without.
  all.sort((p, q) => q.z - p.z);
  let best = -Infinity;
  const kept: typeof all = [], out = new Map<string, Candidate>();
  for (const c of all) {
    if (c.z < best - NEGLIGIBLE && !c.stamp) continue;
    c.z += W[3] * profile(f, c.r, c.M);
    best = Math.max(best, c.z);
    kept.push(c);
  }
  const floor = kept.some((c) => c.stamp) ? edgeFloor(f, best) : -Infinity;
  for (const c of kept) {
    const z = Math.max(c.z, floor) + Math.log1p(Math.exp(-Math.abs(c.z - floor))) + c.stamp, key = c.codes.join(), was = out.get(key);
    if (!was || z > was.z) out.set(key, { codes: c.codes, at: c.at, view: c.view, z, stamp: c.stamp, behind: best - c.z });
  }
  return [...out.values()].sort((p, q) => q.z - p.z);
}

/** Log-probability of a type's maker in p (Kwikset, Schlage, American, other), relative to the likeliest maker's. */
export function makerScore(f: Family, p: number[] | null | undefined): number {
  if (!p) return 0;
  const q = p.map((v) => Math.log(Math.min(Math.max(v, HEAD_FLOOR), 1))), i = MAKERS.indexOf(f.brand);
  return q[i < 0 ? 3 : i] - Math.max(...q);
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
export function typeScore(f: Family, c: Candidate, head: number[] | null | undefined, grooves: number[] | null | undefined, geo: Geometry): number {
  const v = c.view, [sx, dx, k] = c.at;
  let far = 0, off = 0;
  if (f.stop !== 'tip') {
    off = (dx - v.xsh) / sx;
    const tip = v.xtip - dx; // the blade's length as it is, not as perspective shows it
    if (isFinite(tip)) far = tip / Math.max(sx - k * tip, 0.1) - (f.first + (f.pins - 1) * f.spacing + f.tail);
  }
  const F = [c.z - c.stamp, soft(Math.max(far, 0), 0.2), soft(off, 0.05), Math.max(0, f.pins - 5), RARE[f.id] ?? 2, makerScore(f, head), makerScore(f, grooves),
    f.stop === 'tip' ? 0 : oneSide(f, c, geo)];
  return F.reduce((s, x, i) => s + x * TYPE_WEIGHTS[i], 0);
}
