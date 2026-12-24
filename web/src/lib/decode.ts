// Profile extraction and spec decoding. Mirrors train/keyprofile.py and train/decode.py.
import catalog from './catalog.json';
import { CH, CW, PX, XS, Y1, percentile, polyfit1 } from './geometry';
import { type DpResult, type Seen, dpCoarse, dpDecode, setACenter, setNoPlateau } from './dp';
import { OPTS } from './options';
import { HEAD_WEIGHT, rankCodes } from './rank';

export interface Family {
  id: string; name: string; brand: string; pins: number; stop: 'shoulder' | 'tip';
  first: number; spacing: number; codes: number[]; roots: number[]; macs: number;
  slope: number; flat: number; status: string; increment: number;
  tail: number; // nominal last-cut-to-tip distance (bh), shoulder-stop families; NaN otherwise
  thick: number; // blank thickness / blade height, for the tilt implied by the far-face offset
}

export interface Decode {
  family: string; name: string; brand: string; status: string; codes: number[];
  err: number; score: number; sx: number; dx: number; k: number; sy: number;
  stations: number[]; measured: number[]; margins: number[]; xtip: number;
  line?: [number, number]; H0?: number; xsh?: number;
  beta: number; gamma: number; penalty: number;
  util: number; // score of the code (rank.ts); the higher the better, comparable between key types
  lse: number; // log of the summed exp(score) of every candidate code of this key type
  altCodes?: number[]; // the runner-up code of this key type
  altUtil?: number; // and its score
  stamped?: boolean; // the code stamped on the head was read and agrees with the traced edge
  neck?: [number, number]; // decoded from the edge re-anchored at a neck step: crop x = x / r + s, y = y / r
}

// Decoder settings shared with train/decode.py (see comments there).
const ANISO_PRIOR = 0.5;
const BETA_PRIOR = 0.1;
const BETA_HIRES = 1.0;
const GAMMA_PRIOR = 0.1;
let aniso = ANISO_PRIOR;
let betaPrior = BETA_PRIOR;
let xramp = NaN;
let dipThr = 0.05;
let aCenter = 1.0; // expected depth/horizontal scale ratio (cos of the measured long-axis tilt)

function setCenter(c: number): void {
  aCenter = c;
  setACenter(c);
}

/** Mirrors decode.plateau_can_vanish. */
function plateauCanVanish(f: Family): boolean {
  const half = f.flat / 2 + (1 - Math.min(...f.roots)) / f.slope;
  return f.first - half < 0.12;
}

function noPlateau(h: Float64Array, xsh: number): boolean {
  const seg: number[] = [];
  for (let u = 0; u < CW; u++) if (XS[u] > xsh + 0.02 && XS[u] < xsh + 0.12 && !isNaN(h[u])) seg.push(h[u]);
  return seg.length > 3 && seg[0] - seg[seg.length - 1] > 0.04;
}

/** cos(long-axis tilt) from the far-face offset (bh) and the blank's thickness/blade-height ratio. */
export function cosFromOffset(farOffset: number, thick: number): number {
  const t = farOffset / thick;
  return 1 / Math.sqrt(1 + t * t);
}

/** Far-face offset (bh) perpendicular to the blade: median difference between the far- and near-face
 * edges along the blade back and the uncut plateau. Mirrors decode.tilt_from_faces. */
export function farFaceOffset(top: Float64Array, bot: Float64Array, farTop: Float64Array, farBot: Float64Array): number | null {
  const d: number[] = [];
  for (let u = 0; u < CW; u++) {
    const x = XS[u];
    if (x > 0.1 && x < 2.5) { const v = farBot[u] - bot[u]; if (!isNaN(v)) d.push(v); }
  }
  for (let u = 0; u < CW; u++) {
    const x = XS[u];
    if (x > 0.02 && x < 0.12) { const v = farTop[u] - top[u]; if (!isNaN(v)) d.push(v); }
  }
  if (d.length < 30) return null;
  return percentile(d, 50);
}

function resFactor(ppb?: number): number {
  if (!ppb || !isFinite(ppb)) return 1;
  return Math.min(16, Math.max(1, (ppb / 45) ** 2));
}

const PRIOR: Record<string, number> = { KW1: 0, SC1: 0, KW10: 0.001, SC4: 0.001, WR5: 0.012, WR6: 0.012, Y1: 0.003, M1: 0.003 };

const DEFAULT_THICKNESS = 0.080; // in; typical pin-tumbler blank

export const FAMILIES: Family[] = (catalog as any).families.map((f: any) => {
  const H = f.blade_h;
  const [lo, hi] = f.depths;
  const codes: number[] = [];
  for (let c = lo; c <= hi; c += f.depth_step ?? 1) codes.push(c);
  const last = f.first_cut + (f.pins - 1) * f.spacing;
  const bladeLen = f.blade_len ?? last + 0.17;
  return {
    id: f.id, name: f.name, brand: f.brand, pins: f.pins, stop: f.stop,
    first: f.first_cut / H, spacing: f.spacing / H, codes,
    roots: codes.map((c) => (f.root0 - (c - lo) * f.increment) / H),
    macs: f.macs, slope: 1 / Math.tan(((f.angle / 2) * Math.PI) / 180), flat: f.flat / H,
    status: f.status, increment: f.increment / H,
    tail: f.stop === 'shoulder' ? (bladeLen - last) / H : NaN,
    thick: (f.thickness ?? DEFAULT_THICKNESS) / H,
  } as Family;
});

/** Per-column top and bottom blade edges (bh) from a CH x CW probability map. */
export function edges(prob: Float32Array, thr = 0.5): { top: Float64Array; bot: Float64Array } {
  const top = new Float64Array(CW).fill(NaN);
  const bot = new Float64Array(CW).fill(NaN);
  for (let u = 0; u < CW; u++) {
    let first = -1, last = -1;
    for (let v = 0; v < CH; v++) {
      if (prob[v * CW + u] >= thr) { if (first < 0) first = v; last = v; }
    }
    if (first < 0) continue;
    let vt = first;
    if (first > 0) {
      const a = prob[(first - 1) * CW + u], b = prob[first * CW + u];
      vt = first - (b - thr) / Math.max(b - a, 1e-6);
    }
    top[u] = Y1 - (vt + 0.5) / PX;
    let vb = last;
    if (last < CH - 1) {
      const a = prob[last * CW + u], b = prob[(last + 1) * CW + u];
      vb = last + (a - thr) / Math.max(a - b, 1e-6);
    }
    bot[u] = Y1 - (vb + 0.5) / PX;
  }
  return { top, bot };
}

function backLine(top: Float64Array, bot: Float64Array): [number, number] | null {
  let xs: number[] = [], ys: number[] = [];
  for (let u = 0; u < CW; u++) {
    if (!isNaN(top[u]) && !isNaN(bot[u]) && XS[u] > 0.1 && XS[u] < 2.6) { xs.push(XS[u]); ys.push(bot[u]); }
  }
  if (xs.length < 50) return null;
  let [a, b] = polyfit1(xs, ys);
  for (let it = 0; it < 3; it++) {
    const r = xs.map((x, i) => Math.abs(ys[i] - (a * x + b)));
    const lim = Math.max(percentile(r, 80) * 2, 0.01);
    const kx: number[] = [], ky: number[] = [];
    r.forEach((v, i) => { if (v < lim) { kx.push(xs[i]); ky.push(ys[i]); } });
    [a, b] = polyfit1(kx, ky);
  }
  return [a, b];
}

/** Heights above the back line normalised to the uncut blade, plus the detected shoulder x. */
export function bladeHeights(top: Float64Array, bot: Float64Array): { h: Float64Array; xsh: number; line: [number, number]; H0: number } | null {
  const line = backLine(top, bot);
  if (!line) return null;
  const [a, b] = line;
  const h = new Float64Array(CW);
  for (let u = 0; u < CW; u++) h[u] = isNaN(top[u]) || isNaN(bot[u]) ? NaN : top[u] - (a * XS[u] + b);
  const body: number[] = [];
  for (let u = 0; u < CW; u++) if (XS[u] > 0.35 && XS[u] < 2.4 && !isNaN(h[u])) body.push(h[u]);
  if (body.length < 20) return null;
  const Hpk = percentile(body, 97);
  let xsh = 0;
  const k = 4;
  for (let u = 0; u < CW - k; u++) {
    if (XS[u] > -0.3 && XS[u] < 0.9 && top[u] - top[u + k] > 0.06) xsh = XS[Math.min(u + k, CW - 1)];
  }
  const seg: number[] = [];
  for (let u = 0; u < CW; u++) if (XS[u] > xsh + 0.02 && XS[u] < xsh + 0.08 && !isNaN(h[u])) seg.push(h[u]);
  let H0 = seg.length >= 3 ? percentile(seg, 80) : NaN;
  // The uncut plateau must be at least as high as the highest peak between cuts; it can be far
  // higher (about 1.5x for keys whose cuts are all deep), so only implausible plateaus are rejected,
  // using the crop's nominal scale (uncut height ~1 bh) as the reference.
  if (isNaN(H0) || H0 < 0.9 * Hpk || H0 > 1.6 * Hpk || !(H0 > 0.75 && H0 < 1.35)) H0 = Hpk;
  if (!(H0 > 0)) return null;
  for (let u = 0; u < CW; u++) h[u] /= H0;
  return { h, xsh, line, H0 };
}

function tipX(h: Float64Array): number {
  for (let u = CW - 1; u >= 0; u--) if (!isNaN(h[u]) && h[u] > 0.15 && XS[u] > 0.5) return XS[u];
  return NaN;
}

function measure(h: Float64Array, xs: number[], w: number): number[] {
  return xs.map((x) => {
    const seg: number[] = [];
    const u0 = Math.max(0, Math.floor((x - w - XS[0]) * PX));
    const u1 = Math.min(CW - 1, Math.ceil((x + w - XS[0]) * PX));
    for (let u = u0; u <= u1; u++) if (XS[u] >= x - w && XS[u] <= x + w && !isNaN(h[u])) seg.push(h[u]);
    return seg.length ? percentile(seg, 25) : NaN;
  });
}

function rampStart(h: Float64Array, xtip: number, slope = 0.25, skip = 0.2): number {
  if (isNaN(xtip)) return NaN;
  let u = -1;
  for (let i = 0; i < CW; i++) if (!isNaN(h[i]) && XS[i] <= xtip) u = i;
  if (u < 0) return NaN;
  const step = 6;
  const steep = (v: number) => v - step >= 0 && !isNaN(h[v - step]) && (h[v - step] - h[v]) / (XS[v] - XS[v - step]) >= slope;
  const u0 = u;
  while (!steep(u) && XS[u0] - XS[u] < skip && u - step >= 0) u -= step;
  if (!steep(u)) return XS[u0];
  while (steep(u)) u -= step;
  return XS[u];
}

/** Sustained drop below the running peak between x0 and the tip-ramp start: an unexplained cut. */
function unexplainedDip(h: Float64Array, x0: number, x1: number, minLen = 0.08): boolean {
  if (isNaN(x1) || x1 <= x0) return false;
  let peak = -Infinity, start: number | null = null, n = 0;
  for (let u = 0; u < CW; u++) {
    if (!(XS[u] > x0 && XS[u] < x1) || isNaN(h[u])) continue;
    n++;
    peak = Math.max(peak, h[u]);
    if (h[u] < peak - dipThr) {
      if (start === null) start = XS[u];
      if (XS[u] - start >= minLen) return n >= 4;
    } else start = null;
  }
  return false;
}

let xshG = 0; // detected shoulder of the profile being decoded (set by decode)

/** Measured-frame origin of the key frame: dx for shoulder-stop keys; the detected shoulder for
 * tip-stop keys, where dx - shoulder acts as a correction to the tip. */
function origin(f: Family, dx: number, xsh = xshG): number {
  return f.stop === 'tip' ? xsh : dx;
}

/** Station positions in the key frame (bh from the shoulder). */
function stationTrue(f: Family, sx: number, dx: number, k: number, xtip: number, xsh = xshG): number[] {
  const out: number[] = [];
  if (f.stop === 'tip') {
    const xmTip = xtip + (dx - xsh) - xsh;
    const L = xmTip / (sx - k * xmTip);
    for (let i = 0; i < f.pins; i++) out.push(L - (f.first + (f.pins - 1 - i) * f.spacing));
  } else for (let i = 0; i < f.pins; i++) out.push(f.first + i * f.spacing);
  return out;
}

/** Measured-frame stations: x -> origin + sx x / (1 + k x), the inverse of the map in idealProfile. */
function stationX(f: Family, sx: number, dx: number, k: number, xtip: number, xsh = xshG): number[] {
  const o = origin(f, dx, xsh);
  return stationTrue(f, sx, dx, k, xtip, xsh).map((x) => o + (sx * x) / (1 + k * x));
}

const HI_PAD = 0.03;
function hiX(f: Family, xs: number[], sx: number): number {
  return Math.max(...xs) + (sx * f.flat) / 2 + HI_PAD;
}

const GEOM = {
  stationX, stationTrue, origin: (f: Family, dx: number, xsh: number) => origin(f, dx, xsh),
  hi: hiX,
};

/** Penalty for a fit whose blade past the last cut does not look like this family's (decode.py _tail_penalty). */
function tailPenalty(f: Family, h: Float64Array, xs: number[], sx: number, xtip: number): number {
  if (isNaN(xtip)) return 0;
  let penalty = 0;
  const sp = sx * f.spacing;
  const last = xs[xs.length - 1];
  if (f.stop === 'shoulder') {
    const tail = (xtip - last) / sx;
    if (tail < 0.25 || tail > 0.85) penalty += OPTS.tailPen;
  }
  if (OPTS.extraCutCheck && extraCut(h, last + 0.5 * sp, xtip - 0.03)) penalty += OPTS.extraPen;
  else if (OPTS.dipCheck && f.stop === 'shoulder' && unexplainedDip(h, last + 0.5 * sp, xramp)) penalty += OPTS.dipPen;
  return penalty;
}

function extraCut(h: Float64Array, x0: number, x1: number, thr = 0.06): boolean {
  let peak = -1e9, valley: number | null = null;
  for (let u = 0; u < CW; u++) {
    if (!(XS[u] > x0 && XS[u] < x1) || isNaN(h[u])) continue;
    const v = h[u];
    if (valley === null) {
      if (v > peak) peak = v;
      else if (peak - v > thr) valley = v;
    } else {
      valley = Math.min(valley, v);
      if (v - valley > thr) return true;
    }
  }
  return false;
}

function fitFamily(f: Family, h: Float64Array, xtip: number, sxs: number[], dxs: number[], ks: number[], sys: number[], all?: Decode[]): Decode | null {
  let best: Decode | null = null;
  for (const k of ks) for (const sx of sxs) for (const dx of dxs) {
    const xs = stationX(f, sx, dx, k, xtip);
    const xmin = Math.min(...xs), xmax = Math.max(...xs);
    if (xmin < 0.02 || (!isNaN(xtip) && xmax > xtip - 0.05)) continue;
    const xsTrue = stationTrue(f, sx, dx, k, xtip);
    const r = measure(h, xs, Math.max((sx * f.flat) / 2, 0.025));
    if (r.some(isNaN)) continue;
    const penalty = tailPenalty(f, h, xs, sx, xtip);
    const hi = hiX(f, xs, sx);
    // Ideal profile in the measured frame (independent of sy).
    for (const sy of sys) {
      const target = r.map((v, i) => v * sy * (1 + k * xsTrue[i]));
      const idx = target.map((t) => {
        let bi = 0, bd = Infinity;
        f.roots.forEach((root, j) => { const d = Math.abs(t - root); if (d < bd) { bd = d; bi = j; } });
        return bi;
      });
      const roots = idx.map((j) => f.roots[j]);
      let sum = 0, n = 0;
      for (let u = 0; u < CW; u++) {
        if (!(XS[u] > 0.03 && XS[u] < hi) || isNaN(h[u])) continue;
        const xm = XS[u] - origin(f, dx);
        const den = sx - k * xm;
        if (den <= 0.1) continue;
        const xt = xm / den;
        let prof = 1.0;
        for (let i = 0; i < f.pins; i++) {
          const d = Math.abs(xt - xsTrue[i]) - f.flat / 2;
          prof = Math.min(prof, roots[i] + Math.max(d, 0) * f.slope);
        }
        sum += Math.abs(h[u] * sy - prof / (1 + k * xt));
        n++;
      }
      let err = sum / Math.max(n, 1) + penalty;
      const codes = idx.map((j) => f.codes[j]);
      for (let i = 1; i < codes.length; i++) if (Math.abs(codes[i] - codes[i - 1]) > f.macs) { err += 0.02; break; }
      if (all || !best || err < best.err) {
        const cand: Decode = {
          family: f.id, name: f.name, brand: f.brand, status: f.status, codes, err, score: err,
          sx, dx, k, sy, stations: xs, measured: target,
          margins: target.map((t, i) => Math.abs(t - roots[i]) / f.increment), xtip,
          beta: 0, gamma: 1, penalty, util: 0, lse: 0,
        };
        if (!best || err < best.err) best = cand;
        if (all) all.push(cand);
      }
    }
  }
  return best;
}

/** Ideal bitting edge (bh, uncut = 1) at each column for codes indexed by idx. */
function idealProfile(f: Family, xsTrue: number[], roots: number[], sx: number, dx: number, k: number,
  cap = true, persp?: Float64Array, top = 1.0): Float64Array {
  const out = new Float64Array(CW).fill(NaN);
  const o = origin(f, dx);
  for (let u = 0; u < CW; u++) {
    const xm = XS[u] - o;
    const den = sx - k * xm;
    if (den <= 0.1) continue;
    const xt = xm / den;
    let prof = cap ? top : Infinity;
    for (let i = 0; i < f.pins; i++) prof = Math.min(prof, roots[i] + Math.max(Math.abs(xt - xsTrue[i]) - f.flat / 2, 0) * f.slope);
    out[u] = prof / (1 + k * xt);
    if (persp) persp[u] = 1 + k * xt;
  }
  return out;
}

/** Coordinate descent over codes using only the cut edge; datum (beta, gamma) solved per candidate. */
function refineCodes(f: Family, h: Float64Array, best: Decode, xtip: number, passes = 3, withMargins = true): Decode {
  const { sx, dx, k } = best;
  const xs = stationX(f, sx, dx, k, xtip);
  const xsTrue = stationTrue(f, sx, dx, k, xtip);
  const hiCol = hiX(f, xs, sx);
  const cols: number[] = [];
  for (let u = 0; u < CW; u++) if (XS[u] > 0.03 && XS[u] < hiCol && !isNaN(h[u])) cols.push(u);
  const cache = new Map<string, [number, number, number]>();
  const solve = (idx: number[]): [number, number, number] => {
    const key = idx.join(',');
    const hit = cache.get(key);
    if (hit) return hit;
    const mcap = OPTS.mcap > 0;
    let bestT: [number, number, number] | null = null;
    for (const top of mcap ? [1.0] : OPTS.tops) {
      const persp = new Float64Array(CW).fill(1);
      const ideal = idealProfile(f, xsTrue, idx.map((j) => f.roots[j]), sx, dx, k, !mcap, persp, top);
      // With a measured top, the datum is fitted on the columns below it (the cut region).
      let fitCols = mcap ? cols.filter((u) => ideal[u] < 0.995 / persp[u]) : cols;
      if (fitCols.length < 8) fitCols = cols;
      let n = 0, sI = 0, sH = 0, sII = 0, sIH = 0;
      for (const u of fitCols) {
        const I = ideal[u];
        if (isNaN(I)) continue;
        n++; sI += I; sH += h[u]; sII += I * I; sIH += I * h[u];
      }
      // h = beta + sx * a * ideal: depth scale tied to the spacing scale, ridge prior on a - 1.
      const g1 = sx * sI, g2 = sx * sx * sII, gh = sx * sIH;
      const reg = aniso * n * 0.02;
      const A00 = n, A01 = g1, A11 = g2 + reg, b0 = sH, b1 = gh + reg * aCenter;
      const det = A00 * A11 - A01 * A01;
      let a = det !== 0 ? (A00 * b1 - A01 * b0) / det : aCenter;
      a = Math.min(aCenter + 0.15, Math.max(aCenter - 0.15, a));
      const gamma = sx * a;
      let beta = (sH - gamma * sI) / Math.max(n, 1);
      beta = Math.min(0.2, Math.max(-0.2, beta));
      let e = 0, ne = 0;
      for (const u of cols) {
        if (isNaN(ideal[u])) continue;
        let m = beta + gamma * ideal[u];
        if (mcap) {
          const top = OPTS.mcap / persp[u];
          m = Math.min(m, OPTS.mcapMax ? Math.max(top, beta + gamma / persp[u]) : top);
        }
        e += Math.abs(h[u] - m);
        ne++;
      }
      e = e / Math.max(ne, 1) + GAMMA_PRIOR * (a - aCenter) ** 2 + betaPrior * beta * beta;
      for (let i = 1; i < idx.length; i++) if (Math.abs(f.codes[idx[i]] - f.codes[idx[i - 1]]) > f.macs) { e += 0.02; break; }
      e += OPTS.topPrior * (top - 1) ** 2;
      if (!bestT || e < bestT[0]) bestT = [e, beta, gamma];
    }
    const [e, beta, gamma] = bestT!;
    const r: [number, number, number] = [e, beta, gamma];
    cache.set(key, r);
    return r;
  };
  let idx = best.codes.map((c) => {
    let bi = 0;
    f.codes.forEach((cc, j) => { if (Math.abs(cc - c) < Math.abs(f.codes[bi] - c)) bi = j; });
    return bi;
  });
  let e = solve(idx)[0];
  for (let p = 0; p < passes; p++) {
    let changed = false;
    for (let j = 0; j < f.pins; j++) {
      for (let c = 0; c < f.codes.length; c++) {
        if (c === idx[j]) continue;
        const trial = idx.slice();
        trial[j] = c;
        const et = solve(trial)[0];
        if (et < e - 1e-6) { e = et; idx = trial; changed = true; }
      }
    }
    if (!changed) break;
  }
  const [err, beta, gamma] = solve(idx);
  const cutMargins = !withMargins ? best.margins : idx.map((_, j) => {
    let m = Infinity;
    for (let c = 0; c < f.codes.length; c++) {
      if (c === idx[j]) continue;
      const t = idx.slice();
      t[j] = c;
      m = Math.min(m, solve(t)[0] - err);
    }
    return m;
  });
  const raw = measure(h, xs, Math.max((sx * f.flat) / 2, 0.025));
  return {
    ...best, err: err + best.penalty, beta, gamma, codes: idx.map((j) => f.codes[j]),
    measured: raw.map((v) => (v - beta) / gamma), margins: cutMargins,
  };
}

function aligned(f: Family, h: Float64Array, xtip: number, c: Decode, sx: number, dx: number, k: number): Decode | null {
  const xs = stationX(f, sx, dx, k, xtip);
  if (Math.min(...xs) < 0.02 || (!isNaN(xtip) && Math.max(...xs) > xtip - 0.05)) return null;
  const penalty = tailPenalty(f, h, xs, sx, xtip);
  const r = measure(h, xs, Math.max((sx * f.flat) / 2, 0.025));
  if (r.some(isNaN)) return null;
  return { ...c, sx, dx, k, stations: xs, measured: r, penalty, sy: 1.0 };
}

function range(a: number, b: number, step: number): number[] {
  const out: number[] = [];
  for (let x = a; x <= b + 1e-9; x += step) out.push(+x.toFixed(6));
  return out;
}

// Family ranking: fit error, a frequency prior (half weight) and, on sharp photos, the geometric
// plausibility of the fit (local scale mid-blade, shoulder offset, tip distance). See
// _family_score in train/decode.py.
const PRIOR_SCALE = 0.5;
export const FULL_FAMILIES = 6;
const REST_TOPN = 1;
const GEO_W = { tail: 0.05, sx: 0.3, dx: 0.1 };
const GEO_TOL = { tail: 0.15, sx: 0.02, dx: 0.04 };
const DX_CENTER = -0.02;
const GEO_XMID = 1.5;
let geoS = 0;

function familyScore(f: Family, r: Decode, xsh: number): number {
  let s = r.err + PRIOR_SCALE * ((PRIOR[f.id] ?? 0.004) + (f.status !== 'verified' ? 0.002 : 0));
  if (geoS > 0) {
    const sMid = r.sx / (1 + r.k * GEO_XMID) ** 2;
    let g = GEO_W.sx * Math.max(0, Math.abs(sMid * aCenter - 1) - GEO_TOL.sx);
    g += GEO_W.dx * Math.max(0, Math.abs(r.dx - xsh - DX_CENTER) - GEO_TOL.dx);
    if (isFinite(f.tail) && isFinite(r.xtip)) {
      const tail = (r.xtip - r.stations[r.stations.length - 1]) / r.sx;
      g += GEO_W.tail * Math.max(0, Math.abs(tail - f.tail) - GEO_TOL.tail);
    }
    s += geoS * g;
  }
  return s;
}

/** Ranked decodes. Each family (or only `fixed`) is fitted by the exact search in dp.ts; `joint`
 * false gives the fast single-pass decode instead. */
// American Lock keys have a neck taller than the blade before the shoulder; see NECK_FAMS in
// train/decode.py. A sharp step at x in NECK_X is taken as the shoulder for these types, the edge is
// re-anchored there and rescaled by NECK_R, and the re-anchored decode is kept if it fits better.
const NECK_FAMS = ['AM', 'AM5'];
const NECK_X = [0.3, 1.7];
const NECK_R = [1.2, 1.3];

/** x of the rightmost near-vertical drop in the top edge within NECK_X, or null (decode.py neck_step). */
export function neckStep(top: Float64Array): number | null {
  const k = 4;
  for (let i = top.length - k - 1; i >= 0; i--) {
    if (top[i] - top[i + k] > 0.05 && XS[i] > NECK_X[0] && XS[i] < NECK_X[1]) return XS[Math.min(i + k, XS.length - 1)];
  }
  return null;
}

/** np.interp(x, xp, fp, left=NaN, right=NaN) for increasing xp. */
function interp(x: number, xp: number[], fp: number[]): number {
  if (!(x >= xp[0] && x <= xp[xp.length - 1])) return NaN;
  let lo = 0, hi = xp.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m] <= x) lo = m; else hi = m; }
  if (xp[hi] === xp[lo]) return fp[lo];
  return fp[lo] + ((fp[hi] - fp[lo]) * (x - xp[lo])) / (xp[hi] - xp[lo]);
}

/** Edge resampled so crop x = s becomes x = 0 and lengths scale by r (decode.py reframe). */
export function reframe(arr: Float64Array, s: number, r: number): Float64Array {
  const out = new Float64Array(arr.length).fill(NaN);
  const xp: number[] = [], fp: number[] = [];
  for (let i = 0; i < arr.length; i++) if (!isNaN(arr[i])) { xp.push(XS[i]); fp.push(arr[i] * r); }
  if (xp.length < 10) return out;
  const xa = Array.from(XS), miss = Array.from(arr, (v) => (isNaN(v) ? 1 : 0));
  for (let i = 0; i < arr.length; i++) {
    const src = XS[i] / r + s;
    const m = src >= xa[0] && src <= xa[xa.length - 1] ? interp(src, xa, miss) : 1;
    if (!(m > 0.5)) out[i] = interp(src, xp, fp);
  }
  return out;
}

/** A decode point (x, y in its own frame) in crop-frame bh units. */
export function toCrop(d: Decode, x: number, y: number): [number, number] {
  return d.neck ? [x / d.neck[1] + d.neck[0], y / d.neck[1]] : [x, y];
}

export function decode(top: Float64Array, bot: Float64Array, fixed?: string, joint = true, pxPerBh?: number,
  opts: { quick?: boolean; coarseOnly?: boolean; farOffset?: number | null; stamp?: string[]; coarseStore?: Map<string, DpResult[]> } = {}): Decode[] {
  const results = decodeFrame(top, bot, fixed, joint, pxPerBh, opts);
  if (opts.coarseOnly) return results;
  const fams = FAMILIES.filter((f) => NECK_FAMS.includes(f.id) && (!fixed || f.id === fixed));
  const s = fams.length ? neckStep(top) : null;
  if (s === null) return results;
  for (const f of fams) {
    let alt: Decode | null = null;
    for (const r of NECK_R) {
      const d = decodeFrame(reframe(top, s, r), reframe(bot, s, r), f.id, joint, pxPerBh,
        { farOffset: opts.farOffset, stamp: opts.stamp })[0];
      if (d && (!alt || d.util > alt.util)) { d.neck = [s, r]; alt = d; }
    }
    if (!alt) continue;
    const cur = results.findIndex((d) => d.family === f.id);
    if (cur < 0 || alt.util > results[cur].util) {
      if (cur >= 0) results.splice(cur, 1);
      results.push(alt);
    }
  }
  return results.sort((a, b) => b.util - a.util);
}

function decodeFrame(top: Float64Array, bot: Float64Array, fixed?: string, joint = true, pxPerBh?: number,
  opts: { quick?: boolean; coarseOnly?: boolean; farOffset?: number | null; stamp?: string[]; coarseStore?: Map<string, DpResult[]> } = {}): Decode[] {
  // With a far-face measurement the tilt is derived per family from its blank thickness.
  const center = (f: Family): number => (opts.farOffset == null ? 1 : cosFromOffset(opts.farOffset, f.thick));
  const rf = resFactor(pxPerBh);
  aniso = Math.min(8, Math.max(ANISO_PRIOR, ANISO_PRIOR * rf));
  betaPrior = BETA_PRIOR + ((BETA_HIRES - BETA_PRIOR) * (rf - 1)) / 15;
  geoS = (rf - 1) / 15;
  dipThr = pxPerBh ? Math.max(0.05, 3 / pxPerBh) : 0.07;
  const bh = bladeHeights(top, bot);
  if (!bh) return [];
  const { h, xsh } = bh;
  xshG = xsh;
  // A deep first cut can remove the uncut blade behind the shoulder: the height normalisation then
  // rests on a cutter flank, so the depth scale is not tied to the spacing (decode.py no_plateau).
  // Applied per family, only to types whose deepest first cut can reach the shoulder.
  const observed = noPlateau(h, xsh);
  const aniso0 = aniso;
  const familySetup = (f: Family) => {
    const loose = observed && plateauCanVanish(f);
    setCenter(center(f));
    setNoPlateau(loose);
    aniso = loose ? 0.05 : aniso0;
  };
  const xtip = tipX(h);
  xramp = rampStart(h, xtip);
  const results: Decode[] = [];
  // Tip-stop stations are placed from the tip; without one they are undefined.
  // Coarse grid for every family; full refinement only for the FULL_FAMILIES with the lowest coarse
  // error (a one-start refinement for the rest). A fixed family is always refined fully.
  const fams = FAMILIES.filter((f) => (!fixed || f.id === fixed) && !(f.stop === 'tip' && isNaN(xtip)));
  // A caller decoding the same photo twice (the worker pool) passes a store so the coarse grid of
  // each family is searched once.
  const coarse = new Map(fams.map((f) => {
    familySetup(f);
    if (!joint) return [f.id, []];
    let c = opts.coarseStore?.get(f.id);
    if (!c) { c = dpCoarse(f, h, xtip, xsh, GEOM); opts.coarseStore?.set(f.id, c); }
    return [f.id, c];
  }));
  const order = fams.map((f) => [coarse.get(f.id)![0]?.err ?? 9, f.id] as [number, string]).sort((a, b) => a[0] - b[0]);
  const full = new Set(order.slice(0, FULL_FAMILIES).map((o) => o[1]));
  if (opts.quick) full.clear();
  if (opts.coarseOnly) {
    // Family ranking input for a parallel caller: the best coarse error per family, as `err`.
    return order.map(([err, id]) => ({ family: id, err } as Decode));
  }
  for (const f of fams) {
    familySetup(f);
    let out: Decode | null = null;
    const c = coarse.get(f.id)!;
    const dp = joint && c.length ? dpDecode(f, h, xtip, xsh, GEOM, c, full.has(f.id) ? undefined : REST_TOPN) : null;
    if (dp) {
      const blank: Decode = {
        family: f.id, name: f.name, brand: f.brand, status: f.status, codes: dp.idx.map((j) => f.codes[j]),
        err: 0, score: 0, sx: dp.sx, dx: dp.dx, k: dp.k, sy: 1, stations: [], measured: [], margins: [], xtip,
        beta: 0, gamma: 1, penalty: 0, util: 0, lse: 0,
      };
      const al = aligned(f, h, xtip, blank, dp.sx, dp.dx, dp.k);
      if (al) out = refineCodes(f, h, al, xtip, 0, true);
    }
    if (!out) {
      const coarse = fitFamily(f, h, xtip, range(0.9, 1.1, 0.025), range(xsh - 0.06, xsh + 0.06, 0.02), [-0.04, 0, 0.04], [1.0]);
      if (!coarse) continue;
      const fine = fitFamily(f, h, xtip, range(coarse.sx - 0.0125, coarse.sx + 0.0125, 0.00625),
        range(coarse.dx - 0.01, coarse.dx + 0.01, 0.005), range(coarse.k - 0.03, coarse.k + 0.03, 0.01),
        range(0.97, 1.03, 0.015));
      if (!fine) continue;
      out = { ...fine, ...refineCodes(f, h, fine, xtip) };
    }
    out.family = f.id; out.name = f.name; out.brand = f.brand; out.status = f.status; out.xtip = xtip;
    out.line = bh.line; out.H0 = bh.H0; out.xsh = xsh;
    out.score = familyScore(f, out, xsh);
    out = ranked(f, h, bh.H0, xtip, xsh, out, dp?.seen);
    if (fixed && opts.stamp?.length) {
      out = withStamp(f, h, xtip, out, opts.stamp);
      if (out.stamped) out.score = familyScore(f, out, xsh);
    }
    results.push(out);
  }
  return results.sort((a, b) => b.util - a.util);
}

/** The decode of one key type with the code rank.ts prefers (decode.py _ranked). */
function ranked(f: Family, h: Float64Array, H0: number, xtip: number, xsh: number, r: Decode, seen?: Seen[]): Decode {
  const list = rankCodes(f, h, H0, xtip, xsh, aCenter, seen, r, r.score - r.err, GEOM);
  const [top, next] = list;
  let out = r;
  if (top.at && top.codes.join() !== r.codes.join()) {
    const a = aligned(f, h, xtip, { ...r, codes: top.codes }, ...top.at);
    out = a ? { ...r, ...refineCodes(f, h, a, xtip, 0, true) } : { ...r, codes: top.codes };
  }
  return { ...out, util: top.util, lse: top.util + Math.log(list.reduce((s, c) => s + Math.exp(c.util - top.util), 0)),
    altCodes: next?.codes, altUtil: next?.util };
}

// Classes of the head recogniser (train/head.py); every other brand is the last one.
const HEAD_BRANDS = ['Kwikset', 'Schlage', 'American'];
/** No head rules a type out: copies come with off-brand heads (rank.py HEAD_FLOOR). */
const HEAD_FLOOR = 0.15;

/** Decodes re-ranked with the probabilities of the key's head (rank.py with_head). */
export function withHead(rows: Decode[], head: number[] | null | undefined): Decode[] {
  if (!head) return rows;
  const lp = head.map((p) => Math.log(Math.min(Math.max(p, HEAD_FLOOR), 1))), top = Math.max(...lp);
  return rows.map((r) => {
    const i = HEAD_BRANDS.indexOf(r.brand), add = HEAD_WEIGHT * (lp[i < 0 ? 3 : i] - top);
    return { ...r, util: r.util + add, lse: r.lse + add, altUtil: r.altUtil == null ? r.altUtil : r.altUtil + add };
  }).sort((a, b) => b.util - a.util);
}

/** Probability of the first decode's code among every candidate of every key type (decode.py probability). */
export function probability(results: Decode[]): number {
  if (!results.length) return 0;
  const m = Math.max(...results.map((r) => r.lse));
  return Math.exp(results[0].util - m) / results.reduce((s, r) => s + Math.exp(r.lse - m), 0);
}

/** A stamped code is accepted when it fits the traced edge within this much of the best decode
 * (train/stamp_check.py --tol; on KeyNet 145 of 146 accepted stamps were right). */
export const STAMP_TOL = 0.003;

function validCodes(f: Family, codes: number[]): boolean {
  return codes.length === f.pins && codes.every((c) => f.codes.includes(c));
}

/** Best fit of a fixed bitting near an alignment (train/truth_fit.py fit_codes). */
function fitCodes(f: Family, h: Float64Array, xtip: number, codes: number[], near: Decode): Decode | null {
  const blank = { ...near, codes };
  const at = (sx: number, dx: number, k: number) => {
    const a = aligned(f, h, xtip, blank, sx, dx, k);
    return a ? refineCodes(f, h, a, xtip, 0, false) : null;
  };
  const g = (c: number, st: number) => [-1, -0.5, 0, 0.5, 1].map((t) => c + t * st);
  let best: Decode | null = null;
  for (const k of g(near.k, 0.01)) for (const sx of g(near.sx, 0.02)) for (const dx of g(near.dx, 0.02)) {
    const r = at(sx, dx, k);
    if (r && (!best || r.err < best.err)) best = r;
  }
  if (!best) return null;
  let step = [0.005, 0.005, 0.005];
  for (let it = 0; it < 20; it++) {
    let moved = false;
    for (const [dsx, ddx, dk] of [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]]) {
      const r = at(best.sx + dsx * step[0], best.dx + ddx * step[1], best.k + dk * step[2]);
      if (r && r.err < best.err - 1e-7) { best = r; moved = true; }
    }
    if (!moved) {
      step = step.map((v) => v / 2);
      if (step[0] < 0.001) break;
    }
  }
  return best;
}

/** The decode with a stamped code read on the head, if one agrees with the traced edge. */
function withStamp(f: Family, h: Float64Array, xtip: number, best: Decode, stamp: string[]): Decode {
  for (const s of stamp) {
    const codes = [...s].map(Number);
    if (!validCodes(f, codes)) continue;
    if (codes.join() === best.codes.join()) return { ...best, stamped: true };
    const r = fitCodes(f, h, xtip, codes, best);
    if (r && r.err <= best.err + STAMP_TOL) return { ...best, ...r, codes, stamped: true, altCodes: undefined, altUtil: undefined };
  }
  return best;
}

export function familyById(id: string): Family | undefined {
  return FAMILIES.find((f) => f.id === id);
}

/** Ideal bitting edge for a decode (optionally with edited codes) as crop-frame bh points. */
export function profilePoints(d: Decode, codes: number[] = d.codes): [number, number][] {
  const f = familyById(d.family);
  if (!f || !d.line || !d.H0) return [];
  const [a, b] = d.line;
  const roots = codes.map((c) => f.roots[f.codes.indexOf(c)] ?? f.roots[0]);
  const xsTrue = stationTrue(f, d.sx, d.dx, d.k, d.xtip, d.xsh ?? 0);
  const o = origin(f, d.dx, d.xsh ?? 0);
  const x0 = (d.xsh ?? 0) + 0.01;
  const x1 = d.stations[d.stations.length - 1] + 0.45 * d.sx * f.spacing;
  const pts: [number, number][] = [];
  for (let x = x0; x <= x1; x += 0.004) {
    const xm = x - o;
    const den = d.sx - d.k * xm;
    if (den <= 0.1) continue;
    const xt = xm / den;
    let prof = 1.0;
    for (let i = 0; i < f.pins; i++) prof = Math.min(prof, roots[i] + Math.max(Math.abs(xt - xsTrue[i]) - f.flat / 2, 0) * f.slope);
    pts.push(toCrop(d, x, a * x + b + d.H0 * (d.beta + (d.gamma * prof) / (1 + d.k * xt))));
  }
  return pts;
}

/** Root height (crop-frame bh) of a code at station i, for drawing depth ladders. */
export function rootY(d: Decode, i: number, code: number): number {
  const f = familyById(d.family)!;
  const [a, b] = d.line!;
  const x = d.stations[i];
  const xt = stationTrue(f, d.sx, d.dx, d.k, d.xtip, d.xsh ?? 0)[i];
  const r = f.roots[f.codes.indexOf(code)];
  return toCrop(d, x, a * x + b + d.H0! * (d.beta + (d.gamma * r) / (1 + d.k * xt)))[1];
}

/** Station i's x in crop-frame bh units. */
export function stationCropX(d: Decode, i: number): number {
  return toCrop(d, d.stations[i], 0)[0];
}

/** The shoulder x in crop-frame bh units. */
export function shoulderCropX(d: Decode): number {
  return toCrop(d, d.xsh ?? 0, 0)[0];
}

export type Tier = 'high' | 'medium' | 'low';

// Tiers on the probability of the first decode, set by train/fit_rank.py; mirrors decode.py.
const CONF_HIGH = 0.61;
const CONF_MEDIUM = 0.37;

const tierOf = (p: number): Tier => (p >= CONF_HIGH ? 'high' : p >= CONF_MEDIUM ? 'medium' : 'low');

/** Confidence tier; mirrors confidence() in train/decode.py. */
export function confidence(results: Decode[]): Tier {
  return tierOf(probability(results));
}

/** True when the runner-up code is what holds the tier down: without it the top result would rank
 * higher. The app then shows both readings instead of a generic warning. */
export function altLimits(results: Decode[]): boolean {
  const r = results[0];
  if (!r?.altCodes || r.altUtil == null) return false;
  const p = probability(results), q = p * Math.exp(r.altUtil - r.util);
  const rank: Record<Tier, number> = { low: 0, medium: 1, high: 2 };
  return rank[tierOf(p / (1 - q))] > rank[tierOf(p)];
}
