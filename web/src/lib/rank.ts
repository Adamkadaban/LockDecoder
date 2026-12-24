// Choose between the codes that fit a traced edge. Mirrors train/rank.py (see its description): every
// plausible code of a key type is scored on the depth scale it implies by the cut spacing and by the
// blade height, on errors that grow along the blade or with depth, on what is left, and on the fit.
import { CW, XS } from './geometry';
import type { Family } from './decode';
import type { Geometry, Seen } from './dp';

/** Fitted by train/fit_rank.py, in the order of rank.FEATURES; the last one weighs the head's log-probability. */
export const WEIGHTS = [-0.1593, 0.3454, -0.6689, -0.2018, -0.2261, 0.0000, -0.8985, -4.2374, -1.1847, -0.5803, -0.5311, -0.3167, -0.0915, -2.2790, -0.4115, 1.0000];

/** Weight of the head's log-probability (withHead in decode.ts). */
export const HEAD_WEIGHT = WEIGHTS[15];

const SEEN = 14;
const SCALES = Array.from({ length: 33 }, (_, i) => 0.84 + i * 0.01);
const SLOPES = [-0.35, 0, 0.35];
type Align = [number, number, number]; // sx, dx, k

export interface Candidate { codes: number[]; at: Align | null; util: number }

function median(v: number[]): number {
  const s = v.slice().sort((a, b) => a - b), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

interface Measured { m: number[]; act: Float64Array; d: Float64Array; n: number }

/** Every candidate code of one key type with its score, best first. `kind` is what the type itself
 * costs (prior and geometry); without `seen` the search's own code stands alone. */
export function rankCodes(f: Family, h: Float64Array, H0: number, xtip: number, xsh: number, aCenter: number, seen: Seen[] | undefined,
  own: { codes: number[]; err: number }, kind: number, geo: Geometry): Candidate[] {
  const W = WEIGHTS, clip = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
  const kindCost = W[13] * clip(kind / 0.005, -10, 10);
  const memo = new Map<string, Measured>();
  const measure = (p: Align): Measured => {
    const key = p.join();
    let r = memo.get(key);
    if (r) return r;
    const [sx, dx, k] = p;
    const st = geo.stationTrue(f, sx, dx, k, xtip, xsh), o = geo.origin(f, dx, xsh);
    const hi = geo.hi(f, geo.stationX(f, sx, dx, k, xtip, xsh), sx), half = Math.max(f.flat / 2, 0.03);
    const at: number[][] = st.map(() => []);
    const act = new Float64Array(CW), d = new Float64Array(CW * f.pins);
    let n = 0;
    for (let u = 0; u < CW; u++) {
      const xm = XS[u] - o, den = sx - k * xm;
      if (!(den > 0.1) || isNaN(h[u])) continue;
      const xt = xm / den, a = h[u] * (1 + k * xt);
      for (let j = 0; j < st.length; j++) if (Math.abs(xt - st[j]) < half) at[j].push(a);
      if (!(XS[u] > 0.03 && XS[u] < hi)) continue;
      act[n] = a;
      for (let j = 0; j < st.length; j++) d[n * f.pins + j] = Math.max(Math.abs(xt - st[j]) - f.flat / 2, 0) * f.slope;
      n++;
    }
    r = { m: at.map((v) => (v.length > 1 ? median(v) : NaN)), act, d, n };
    memo.set(key, r);
    return r;
  };

  const found = new Map<string, { codes: number[]; at: Align; err: number | null }>();
  const lo = f.codes[0], hi = f.codes[f.codes.length - 1], st = f.codes[1] - f.codes[0];
  const add = (codes: number[], at: Align, err: number | null = null) => {
    const key = codes.join();
    if (!found.has(key) && codes.every((v) => v >= lo && v <= hi)) found.set(key, { codes, at, err });
  };
  if (seen?.length) {
    for (const s of seen.slice(0, SEEN)) add(s.codes, s.at, s.err);
    for (const s of seen.slice(0, 5)) for (const by of [-2, -1, 1, 2]) {
      add(s.codes.map((v) => v + by * st), s.at);
      add(s.codes.map((v) => clip(v + by * st, lo, hi)), s.at);
    }
    for (const c of [...found.values()].slice(0, 2)) for (let i = 0; i < c.codes.length; i++) for (const by of [-st, st]) {
      add(c.codes.map((v, j) => (j === i ? v + by : v)), c.at);
    }
    const tried = new Map<string, Align>();
    for (const s of seen.slice(0, 8)) if (!tried.has(s.at.join())) tried.set(s.at.join(), s.at);
    for (const p of [...tried.values()].slice(0, 4)) {
      const { m } = measure(p);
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
  }

  const out: Candidate[] = [];
  const miss = seen?.length ? seen[Math.min(seen.length, SEEN) - 1].err : 0;
  for (const c of found.values()) {
    const [sx, dx, k] = c.at, M = measure(c.at);
    const all = c.codes.map((v) => f.roots[f.codes.indexOf(v)]);
    const js = M.m.map((_, j) => j).filter((j) => !isNaN(M.m[j]));
    if (js.length < f.pins - 1) continue;
    const m = js.map((j) => M.m[j]), r = js.map((j) => all[j]), n = js.length;
    const q = median(m.map((v, i) => v / r[i]));
    let fit = 0;
    for (let i = 0; i < M.n; i++) {
      let e = Infinity;
      for (let j = 0; j < f.pins; j++) e = Math.min(e, all[j] + M.d[i * f.pins + j]);
      fit += Math.min(Math.abs(M.act[i] - Math.min(e * q, 1)), 0.08);
    }
    fit /= M.n;
    const u = median(m.map((v, i) => (v * H0) / (sx * aCenter) - r[i])) / f.increment;
    const w = median(m.map((v, i) => v - r[i])) / f.increment;
    let rr = 0, mr = 0, mean = 0;
    for (let i = 0; i < n; i++) { rr += r[i] * r[i]; mr += m[i] * r[i]; mean += r[i] / n; }
    let xx = 0.3, dd = 0.3, xd = 0, xe = 0, de = 0, worst = 0;
    const x = js.map((j) => (j / (f.pins - 1)) * 2 - 1), z = r.map((v) => (v - mean) / f.increment / 3);
    const res = m.map((v, i) => ((v * rr) / mr - r[i]) / f.increment);
    for (let i = 0; i < n; i++) {
      xx += x[i] * x[i]; dd += z[i] * z[i]; xd += x[i] * z[i]; xe += x[i] * res[i]; de += z[i] * res[i];
      worst = Math.max(worst, Math.abs(res[i]));
    }
    const det = xx * dd - xd * xd, a = (xe * dd - de * xd) / det, b = (de * xx - xe * xd) / det;
    let rest = 0;
    for (let i = 0; i < n; i++) rest += (res[i] - a * x[i] - b * z[i]) ** 2 / n;
    const off = f.stop === 'tip' ? 0 : dx - xsh;
    const F = [u, w, (u * u) / 2, (w * w) / 2, u * w, (a / 0.15) ** 2 / 5, (b / 0.15) ** 2 / 5, rest / 0.0144 / 5, fit / 0.005,
      (c.err ?? miss) / 0.005, (off / 0.05) ** 2 / 5, (k / 0.03) ** 2 / 5, Math.max(worst - 0.35, 0) * 5];
    let util = kindCost;
    for (let i = 0; i < F.length; i++) util += W[i] * clip(F[i], -20, 20);
    out.push({ codes: c.codes, at: c.at, util });
  }
  if (!out.length) {
    const util = W[5] * 0.0889 + W[6] * 0.0889 + W[7] * 0.3125 + W[8] * 2.4 + W[9] * Math.min(own.err / 0.005, 20) + kindCost + W[14];
    return [{ codes: own.codes, at: null, util }];
  }
  return out.sort((p, q) => q.util - p.util);
}
