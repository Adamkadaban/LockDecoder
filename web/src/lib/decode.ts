// Profile extraction and spec decoding. Mirrors train/keyprofile.py and train/decode.py.
import catalog from './catalog.json';
import { CH, CW, PX, XS, Y1, percentile, polyfit1 } from './geometry';
import { type DpResult, type Seen, TOPS, TOP_PRIOR, dpCoarse, dpSearch, dpTry, setACenter, setNoPlateau } from './dp';
import { type Candidate, type Row, STAMP_AGREES, looksScores, measureCodes, nameEvidence, rankCodes, rarity, stampedCodes, stampsFor, typeScore } from './rank';
import { solve } from './ruler';
import type { StampCandidate } from './stamp';

export interface Family {
  id: string; name: string; brand: string; pins: number; stop: 'shoulder' | 'tip';
  first: number; spacing: number; codes: number[]; roots: number[]; macs: number;
  slope: number; flat: number; status: string; increment: number;
  tail: number; // nominal last-cut-to-tip distance (bh), shoulder-stop families; NaN otherwise
  thick: number; // blank thickness / blade height, for the tilt implied by the far-face offset
  ahead: number; // how much nearer the tip the shoulder on the bitting side can lie than where the cuts are measured from (bh)
}

/** The traced edge under one assumption about where the key sits: heights h above the blade's back over x
 * from the shoulder. The usual view takes the shoulder step and the uncut blade beside it as traced; views
 * from the tip lay the type's nominal length back from the tip instead; the ruler's view has every point where the
 * ruler puts it on the key (train/decode.py View). */
export interface View {
  h: Float64Array; xtip: number; xsh: number;
  H0: number; // crop units per unit of h in the usual view, 1 from the tip
  usual: boolean;
  shift: number; scale: number; // crop x of the view's origin, crop units per unit of its x
  step: number; // the shoulder as traced on the bitting side, which on some blanks is not where xsh is
  chart?: number[][]; // the ruler's view: where its points lie in the crop (onChart)
}

/** What a type scores in one layout of the edge: against the other types, and its codes, each once, best first. */
export interface Reading { family: string; util: number; codes: Candidate[]; loose: boolean; line: [number, number] }

/** Key coordinates of a traced edge, by the ruler (ruler.ts). */
export interface Ruled { x: Float64Array; y: Float64Array }

/** What decoding needs of a read photo. */
export interface Edges {
  top: Float64Array; bot: Float64Array; pxPerBh?: number;
  farOffset?: number | null; // how far the far face shows beside the near one (bh)
  looks?: number[][] | null; // how likely each type is by the looks of the head and of the blade (rank.ts LOOKS)
  ruler?: Ruled | null;
  tail?: { top: Float64Array; bot: Float64Array; ruler?: Ruled | null } | null; // a crop further along a blade too long for the first
  front: boolean; // the key is seen from the front, with the tip to the right when the cuts are up
  blur?: number; // how blurred the cuts are to the reader (blurOf)
}

/** Best reading of one key type. */
export interface Decode {
  family: string; name: string; brand: string; status: string; codes: number[];
  p: number; // probability of the type and the code
  altCodes?: number[]; altP: number; // the type's runner-up
  alt?: Drawing; // where that lies in the photo, if it is likely enough to be shown
  util: number; fit: number; // score of the type, and of its code alone, by which places in the photo are compared
  sx: number; dx: number; k: number; beta: number; gamma: number; err: number; xtip: number;
  stations: number[]; measured: number[]; margins: number[];
  xsh: number; // the shoulder, in the view's x
  shift: number; scale: number; // the view: crop x = shift + scale * x
  unit: number; // crop units per blade height
  line: [number, number]; // the blade's back in the crop, y = a x + b
  chart?: number[][]; // where points of the ruler's view lie in the crop
  stamp: number; // evidence of the digits read on the head for this code, part of util
  stamped: boolean; // those digits are this very code, and the edge agrees with it
  behind: number; // how far the edge alone puts it behind the best code of the type
  named: number; // what the maker's name on the head adds to util
  blur?: number; // how blurred the cuts were to the reader
}

/** Where a code lies in the photo. */
type Drawing = Pick<Decode, 'sx' | 'dx' | 'k' | 'beta' | 'gamma' | 'err' | 'xtip' | 'stations' | 'measured' | 'margins' | 'xsh' | 'shift' | 'scale' | 'unit' | 'chart' | 'line'>;

// Decoder settings shared with train/decode.py (see comments there).
const ANISO_PRIOR = 0.5;
const BETA_PRIOR = 0.1;
const BETA_HIRES = 1.0;
const GAMMA_PRIOR = 0.1;
let aniso = ANISO_PRIOR;
let betaPrior = BETA_PRIOR;
let aCenter = 1.0; // expected depth/horizontal scale ratio (cos of the measured long-axis tilt)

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

/** How uncommon a type is, in fit error (decode.py PRIOR), for the shortlist. */
const PRIOR: Record<string, number> = { KW1: 0, SC1: 0, KW10: 0.001, SC4: 0.001, WR5: 0.012, WR6: 0.012, Y1: 0.003, M1: 0.003 };

const DEFAULT_THICKNESS = 0.080; // in; typical pin-tumbler blank
const USUAL_TAIL = 0.20; // in; last cut to tip where the catalog has no blade length

export const FAMILIES: Family[] = (catalog as any).families.map((f: any) => {
  const H = f.blade_h;
  const [lo, hi] = f.depths;
  const codes: number[] = [];
  for (let c = lo; c <= hi; c += f.depth_step ?? 1) codes.push(c);
  const last = f.first_cut + (f.pins - 1) * f.spacing;
  const bladeLen = f.blade_len ?? last + USUAL_TAIL;
  return {
    id: f.id, name: f.name, brand: f.brand, pins: f.pins, stop: f.stop,
    // Tip-stop cuts are placed from the notch below the tip; the outline's own end is the nose beyond it.
    first: (f.first_cut + (f.nose ?? 0)) / H, spacing: f.spacing / H, codes,
    roots: codes.map((c) => (f.root0 - (c - lo) * f.increment) / H),
    macs: f.macs, slope: 1 / Math.tan(((f.angle / 2) * Math.PI) / 180), flat: f.flat / H,
    status: f.status, increment: f.increment / H,
    tail: f.stop === 'shoulder' ? (bladeLen - last) / H : NaN,
    thick: (f.thickness ?? DEFAULT_THICKNESS) / H, ahead: (f.shoulder_ahead ?? 0) / H,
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

/** How blurred the cuts are to the reader: the height (bh) over which the outline fades from .85 to .15, on average. */
export function blurOf(prob: Float32Array): number {
  let sum = 0, n = 0;
  for (let u = 0; u < CW; u++) {
    if (!(XS[u] > 0.35 && XS[u] < 2.4)) continue;
    let first = 0;
    while (first < CH && prob[first * CW + u] < 0.5) first++;
    if (first === CH) continue;
    n++;
    for (let v = Math.max(first - 60, 0); v < Math.min(first + 40, CH); v++) if (prob[v * CW + u] > 0.15 && prob[v * CW + u] < 0.85) sum++;
  }
  return n ? sum / n / PX : NaN;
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

export function tipX(h: Float64Array): number {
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

/** Origin of the key frame in the view: dx for shoulder-stop keys; the detected shoulder for
 * tip-stop keys, where dx - shoulder acts as a correction to the tip. */
function origin(f: Family, dx: number, xsh: number): number {
  return f.stop === 'tip' ? xsh : dx;
}

/** Station positions in the key frame (bh from the shoulder). */
function stationTrue(f: Family, sx: number, dx: number, k: number, xtip: number, xsh: number): number[] {
  const out: number[] = [];
  if (f.stop === 'tip') {
    const xmTip = xtip + (dx - xsh) - xsh;
    const L = xmTip / (sx - k * xmTip);
    for (let i = 0; i < f.pins; i++) out.push(L - (f.first + (f.pins - 1 - i) * f.spacing));
  } else for (let i = 0; i < f.pins; i++) out.push(f.first + i * f.spacing);
  return out;
}

/** Stations in the view: x -> origin + sx x / (1 + k x), the inverse of the map in idealProfile. */
function stationX(f: Family, sx: number, dx: number, k: number, xtip: number, xsh: number): number[] {
  const o = origin(f, dx, xsh);
  return stationTrue(f, sx, dx, k, xtip, xsh).map((x) => o + (sx * x) / (1 + k * x));
}

const HI_PAD = 0.03;
function hiX(f: Family, xs: number[], sx: number): number {
  return Math.max(...xs) + (sx * f.flat) / 2 + HI_PAD;
}

const GEOM = { stationX, stationTrue, origin, hi: hiX };

/** The edge of a code at an alignment of a view, for drawing and for its depth datum (decode.py describe). */
class Fitter {
  xs: number[]; xsTrue: number[]; cols: number[] = []; xt: number[] = [];
  constructor(readonly f: Family, readonly v: View, readonly at: [number, number, number]) {
    const [sx, dx, k] = at, xsh = v.usual ? v.xsh : 0;
    this.xs = stationX(f, sx, dx, k, v.xtip, xsh);
    this.xsTrue = stationTrue(f, sx, dx, k, v.xtip, xsh);
    const hi = hiX(f, this.xs, sx), o = origin(f, dx, xsh);
    for (let u = 0; u < CW; u++) {
      const xm = XS[u] - o, den = sx - k * xm;
      if (XS[u] > 0.03 && XS[u] < hi && !isNaN(v.h[u]) && den > 0.1) { this.cols.push(u); this.xt.push(xm / den); }
    }
  }

  /** Whether every cut lies on the measured edge. */
  get inside(): boolean {
    return Math.min(...this.xs) >= 0.02 && !(!isNaN(this.v.xtip) && Math.max(...this.xs) > this.v.xtip - 0.05);
  }

  /** Fit error of a code, with the blade's datum (offset beta, depth scale gamma) solved on the cut edge alone. */
  solve(roots: number[]): { e: number; beta: number; gamma: number } {
    const { f, cols, xt, xsTrue } = this, [sx, , k] = this.at, h = this.v.h, n = cols.length, reg = aniso * n * 0.02;
    const raw = xt.map((x) => {
      let p = Infinity;
      for (let i = 0; i < f.pins; i++) p = Math.min(p, roots[i] + Math.max(Math.abs(x - xsTrue[i]) - f.flat / 2, 0) * f.slope);
      return p;
    });
    let best = { e: Infinity, beta: 0, gamma: 1 };
    for (const top of TOPS) {
      const g = raw.map((p, i) => (sx * Math.min(p, top)) / (1 + k * xt[i]));
      let sg = 0, sh = 0, gg = reg, gh = reg * aCenter;
      for (let i = 0; i < n; i++) { sg += g[i]; sh += h[cols[i]]; gg += g[i] * g[i]; gh += g[i] * h[cols[i]]; }
      const a = Math.min(aCenter + 0.15, Math.max(aCenter - 0.15, (n * gh - sg * sh) / (n * gg - sg * sg)));
      const beta = Math.min(0.2, Math.max(-0.2, (sh - a * sg) / n));
      let e = 0;
      for (let i = 0; i < n; i++) e += Math.abs(h[cols[i]] - beta - a * g[i]);
      e = e / n + GAMMA_PRIOR * (a - aCenter) ** 2 + betaPrior * beta * beta + TOP_PRIOR * (top - 1) ** 2;
      if (e < best.e) best = { e, beta, gamma: sx * a };
    }
    return best;
  }

  /** Everything the interface shows of a code here. */
  describe(codes: number[]): Omit<Drawing, 'line'> {
    const { f, v } = this, [sx, dx, k] = this.at, roots = codes.map((c) => f.roots[f.codes.indexOf(c)]);
    const { e, beta, gamma } = this.solve(roots);
    const margins = codes.map((_, j) => {
      let m = Infinity;
      for (const r of f.roots) if (r !== roots[j]) m = Math.min(m, this.solve(roots.map((q, i) => (i === j ? r : q))).e - e);
      return m;
    });
    return {
      sx, dx, k, beta, gamma, err: e, xtip: v.xtip, stations: this.xs, margins, xsh: v.usual ? v.xsh : 0, shift: v.shift, scale: v.scale,
      measured: measure(v.h, this.xs, Math.max((sx * f.flat) / 2, 0.025)).map((q) => (q - beta) / gamma),
      unit: v.usual ? v.H0 : v.scale, chart: v.chart,
    };
  }
}

/** np.interp(x, xp, fp, left=NaN, right=NaN) for increasing xp. */
function interp(x: number, xp: ArrayLike<number>, fp: ArrayLike<number>): number {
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
  const miss = Float64Array.from(arr, (v) => (isNaN(v) ? 1 : 0));
  for (let i = 0; i < arr.length; i++) {
    const src = XS[i] / r + s, m = interp(src, XS, miss);
    if (m <= 0.5) out[i] = interp(src, xp, fp);
  }
  return out;
}

// Sizes of the key, relative to the crop's, tried from the tip; how many of them are read; how many key types
// are read in full; and the weight of the looks of the key in choosing those (decode.py).
const TIP_SCALES = Array.from({ length: 23 }, (_, i) => 0.58 * (1.42 / 0.58) ** (i / 22));
const TIP_VIEWS = 2;
const SHORTLIST = 4, COMMON = ['KW1', 'SC1', 'AM5'];
/** Read only when asked for, or when a stamped code fits them: they look like a commoner type. */
export const CLONES = ['LSA5', 'Y1B', 'Y2B'];
const COARSE_LOOKS = 0.004;

/** Set the search up for one key type: tilt, which the ruler has taken out of its view, and how precisely the blade height
 * ties the depth scale. */
function prepare(f: Family, e: Edges, loose: boolean, byRuler = false): void {
  const rf = resFactor(e.pxPerBh);
  aCenter = e.farOffset == null || byRuler ? 1 : cosFromOffset(e.farOffset, f.thick);
  setACenter(aCenter);
  betaPrior = BETA_PRIOR + ((BETA_HIRES - BETA_PRIOR) * (rf - 1)) / 15;
  aniso = loose ? 0.05 : Math.min(8, Math.max(ANISO_PRIOR, ANISO_PRIOR * rf));
  setNoPlateau(loose);
}

/** Alignments tried first in the ruler's view. */
const RULER_AT: [number, number, number][] = [-0.02, 0, 0.02].flatMap((k) => [0.97, 1, 1.03].flatMap((sx) => Array.from({ length: 9 }, (_, i) => [sx, -0.08 + i * 0.02, k] as [number, number, number])));

/** The terms in which a point of the ruler's view gives its place in the crop. */
const onChart = (x: number, h: number) => [1, x - 1.4, h - 0.8, (x - 1.4) ** 2, (x - 1.4) * (h - 0.8)];

/** The height the ruler gives the traced edge in every column of the crop, or null. */
function across(top: Float64Array, ruler: Ruled | null | undefined): Float64Array | null {
  const out = new Float64Array(CW).fill(NaN);
  let n = 0;
  for (let u = 0; u < CW; u++) if (isFinite(top[u])) out[u] = ruler?.y[n++] ?? NaN;
  return ruler && n === ruler.y.length ? out : null;
}

/** The edge laid out by the ruler, or null if it shows too little (decode.py _ruler_view). `xsh`: the shoulder as traced. */
function rulerView(e: Edges, xsh: number): View | null {
  const at: number[] = [];
  for (let u = 0; u < CW; u++) if (isFinite(e.top[u])) at.push(u);
  if (!e.ruler || at.length !== e.ruler.x.length) return null;
  const x: number[] = [], h: number[] = [], cols: number[] = [];
  let tip = NaN;
  for (let i = 0; i < at.length; i++) {
    const [p, q] = [e.ruler.x[i], e.ruler.y[i]];
    if (x.length && !(p > x[x.length - 1])) continue;
    x.push(p); h.push(q); cols.push(at[i]);
    if (q > 0.15 && p > 0.5) tip = p;
  }
  const n = x.length;
  if (n < 100 || x[n - 1] - x[0] < 1 || isNaN(tip)) return null;
  const edge = new Float64Array(CW).fill(NaN);
  for (let u = 0, i = 0; u < CW; u++) {
    if (XS[u] < x[0] || XS[u] > x[n - 1]) continue;
    while (i < n - 2 && x[i + 1] <= XS[u]) i++;
    if (x[i + 1] - x[i] > 0.06 && XS[u] > x[i] && XS[u] < x[i + 1]) continue;
    edge[u] = h[i] + ((h[i + 1] - h[i]) * (XS[u] - x[i])) / (x[i + 1] - x[i]);
  }
  const [scale, shift] = polyfit1(x, cols.map((u) => XS[u]));
  const chart = [(u: number) => XS[u], (u: number) => e.top[u]].map((place) => {
    // The ridge only matters for an edge without cuts, which leaves the terms undetermined.
    const A = Array.from({ length: 5 }, (_, r) => Array.from({ length: 5 }, (_, c) => (r === c ? 1e-9 * n : 0))), b = new Array(5).fill(0);
    for (let i = 0; i < n; i++) {
      const q = onChart(x[i], h[i]), t = place(cols[i]);
      for (let r = 0; r < 5; r++) { b[r] += q[r] * t; for (let c = 0; c < 5; c++) A[r][c] += q[r] * q[c]; }
    }
    return solve(A, b);
  });
  let i = 0;
  while (i < n - 2 && XS[cols[i + 1]] < xsh) i++;
  const [a, b] = [XS[cols[i]], XS[cols[i + 1]]], step = x[i] + (x[i + 1] - x[i]) * Math.min(Math.max((xsh - a) / (b - a), 0), 1);
  return { h: edge, xtip: tip, xsh: 0, H0: 1, usual: false, shift, scale, step, chart };
}

interface First { view: View; line: [number, number]; H0: number; loose: boolean; coarse: DpResult[] }

/** What was searched and measured of one photo, kept for its later requests: by type, in the edge as traced and in the ruler's view. */
export class Store {
  traced = new Map<string, First | null>(); ruled = new Map<string, First | null>(); view?: View | null;
  full = new Map<string, { views: { view: View; seen: Seen[] }[]; rows: Row[] }>();
}

/** A type's usual view and its coarse search; `byRuler`: in the ruler's view. That does not see the crop on which types whose
 * cuts are placed from the tip are read, so these are read as traced there too. */
function first(f: Family, e: Edges, store: Store, byRuler = false): First | null {
  if (store.view === undefined) { const bh = bladeHeights(e.top, e.bot); store.view = bh && rulerView(e, bh.xsh); }
  if (byRuler && f.stop === 'tip') byRuler = false;
  const kept = byRuler ? store.ruled : store.traced, had = kept.get(f.id);
  if (had !== undefined) return had;
  const { top, bot } = f.stop === 'tip' && e.tail ? e.tail : e, bh = bladeHeights(top, bot);
  let out: First | null = null;
  if (bh && byRuler) {
    if (store.view) {
      prepare(f, e, false, true);
      out = { view: store.view, line: bh.line, H0: bh.H0, loose: false, coarse: dpTry(f, store.view.h, store.view.xtip, 0, RULER_AT, GEOM) };
    }
  } else if (bh) {
    const xtip = tipX(bh.h), view: View = { h: bh.h, xtip, xsh: bh.xsh, H0: bh.H0, usual: true, shift: 0, scale: 1, step: bh.xsh };
    if (!(f.stop === 'tip' && isNaN(xtip))) {
      const loose = noPlateau(bh.h, bh.xsh) && plateauCanVanish(f);
      prepare(f, e, loose);
      out = { view, line: bh.line, H0: bh.H0, loose, coarse: dpCoarse(f, bh.h, xtip, bh.xsh, GEOM) };
      if (f.ahead) { // or the step seen is the one that lies ahead, and the first cut may leave no uncut blade behind it
        const xsh = bh.xsh - f.ahead;
        prepare(f, e, true);
        const coarse = dpCoarse(f, bh.h, xtip, xsh, GEOM);
        if (coarse.length && !(out.coarse[0]?.err <= coarse[0].err)) out = { ...out, view: { ...view, xsh }, loose: true, coarse };
      }
    }
  }
  kept.set(f.id, out);
  return out;
}

/** The best placements of the type's nominal length back from the tip, with their coarse searches. */
function tipViews(f: Family, e: Edges, a: First): { view: View; coarse: DpResult[] }[] {
  const { top, bot } = e, [s0, b0] = a.line, y = new Float64Array(CW).fill(NaN);
  let xt = NaN;
  for (let u = 0; u < CW; u++) {
    if (isNaN(top[u]) || isNaN(bot[u])) continue;
    y[u] = top[u] - (s0 * XS[u] + b0);
    if (y[u] > 0.15 * a.H0 && XS[u] > 0.5) xt = XS[u];
  }
  if (f.stop === 'tip' || isNaN(xt)) return [];
  setNoPlateau(false);
  const length = f.first + (f.pins - 1) * f.spacing + f.tail, al: [number, number, number][] = [];
  for (const k of [-0.03, 0, 0.03]) for (const sx of [0.98, 1, 1.02]) for (let i = 0; i < 13; i++) al.push([sx, -0.12 + i * 0.02, k]);
  const found: { q: number; view: View; coarse: DpResult[] }[] = [];
  for (const q of TIP_SCALES) {
    const shift = xt - q * length;
    if (shift < XS[0] - 0.55 * q || shift > 1.7) continue;
    const view: View = { h: reframe(y, shift, 1 / q), xtip: (xt - shift) / q, xsh: (a.view.step - shift) / q, H0: 1, usual: false, shift, scale: q, step: (a.view.step - shift) / q };
    const coarse = dpTry(f, view.h, view.xtip, 0, al, GEOM);
    if (coarse.length) found.push({ q, view, coarse });
  }
  found.sort((p, r) => p.coarse[0].err - r.coarse[0].err);
  const out: typeof found = [];
  for (const v of found) {
    if (out.every((w) => Math.abs(Math.log(v.q / w.q)) > 0.07)) out.push(v);
    if (out.length === TIP_VIEWS) break;
  }
  return out;
}

/** Lowest coarse fit error of a type (9 where it cannot be placed), for the shortlists: in the edge as traced, and in the
 * ruler's view, or null if there is none. */
export function coarseErrors(f: Family, e: Edges, store = new Store()): [number, number | null] {
  const traced = first(f, e, store)?.coarse[0]?.err ?? 9;
  return [traced, store.view ? first(f, e, store, true)?.coarse[0]?.err ?? 9 : null];
}

/** The types worth reading in full, by coarse error, how common they are, and the looks of the key. */
export function shortlist(errors: { id: string; err: number }[], e: Edges): string[] {
  const ranked = errors.filter((r) => !CLONES.includes(r.id)).map(({ id, err }) => {
    const f = familyById(id)!;
    return { id, s: err + 0.5 * (PRIOR[id] ?? 0.006) - COARSE_LOOKS * looksScores(f, e.looks).reduce((a, b) => a + b, 0) };
  }).sort((a, b) => a.s - b.s).map((r) => r.id);
  return ranked.filter((id, i) => i < SHORTLIST || COMMON.includes(id));
}

/** What one key type scores in the edge as traced, or laid out by the ruler. `stamps`: digits and names read on the head, which
 * are evidence for the codes and types they agree with. */
export function readType(f: Family, e: Edges, byRuler: boolean, stamps: StampCandidate[] = [], store = new Store()): Reading | null {
  const a = first(f, e, store, byRuler);
  if (!a) return null;
  const ruled = !!a.view.chart, key = `${f.id} ${ruled}`;
  prepare(f, e, a.loose, ruled);
  // The ruler does not place types whose cuts are placed from the tip, but it gives their edge its height.
  const ruler = f.stop !== 'tip' ? e.ruler ?? null : e.tail ? across(e.tail.top, e.tail.ruler) : across(e.top, e.ruler);
  let had = store.full.get(key);
  if (!had) {
    const views: { view: View; seen: Seen[] }[] = [];
    if (a.coarse.length) views.push({ view: a.view, seen: dpSearch(f, a.view.h, a.view.xtip, a.view.xsh, GEOM, a.coarse, ruled ? 2 : undefined) });
    if (!ruled) for (const t of tipViews(f, e, a)) views.push({ view: t.view, seen: dpSearch(f, t.view.h, t.view.xtip, 0, GEOM, t.coarse, 2) });
    const used = views.filter((v) => v.seen.length);
    store.full.set(key, (had = { views: used, rows: measureCodes(f, used, ruler, e.front, GEOM) }));
  }
  const { views, rows } = had, known = new Set(rows.map((r) => r.codes.join()));
  // Stamped codes the search did not find, each where it fits best among the views and alignments tried.
  const more = !views.length ? [] : stampedCodes(f, stamps).filter((codes) => !known.has(codes.join())).flatMap((codes) => {
    const roots = codes.map((c) => f.roots[f.codes.indexOf(c)]);
    let best = { view: views[0].view, at: views[0].seen[0].at, err: Infinity };
    for (const { view, seen } of views) for (const at of new Map(seen.map((s) => [s.at.join(), s.at])).values()) {
      const err = new Fitter(f, view, at).solve(roots).e;
      if (err < best.err) best = { view, at, err };
    }
    return measureCodes(f, [{ view: best.view, seen: [{ err: best.err, codes, at: best.at }] }], ruler, e.front, GEOM, codes.join());
  });
  const codes = rankCodes(f, [...rows, ...more], stamps);
  return codes.length ? { family: f.id, util: typeScore(f, codes[0], e.looks, GEOM) + codes[0].stamp + nameEvidence(f, stamps), codes, loose: a.loose, line: a.line } : null;
}

/** A type's readings in the layouts wanted: the edge as traced, and by the ruler. Types read from the tip are the same in both. */
export function readLayouts(f: Family, e: Edges, wanted: boolean[], stamps: StampCandidate[] = [], store = new Store()): (Reading | null)[] {
  const once = f.stop === 'tip' && wanted.some(Boolean) ? readType(f, e, false, stamps, store) : null;
  return wanted.map((w, k) => (!w ? null : f.stop === 'tip' ? once : readType(f, e, k === 1, stamps, store)));
}

const digitsOf = (codes: number[]) => codes.map((c) => c % 10).join('');

/** Every type's likeliest reading, best first, from what the types and their codes score in each layout of the edge: the mean
 * of the probabilities the layouts give. They go wrong on different photos, so it is right more often than either. */
export function together(layouts: Reading[][], e: Edges, stamps: StampCandidate[] = []): Decode[] {
  type Chance = { p: number; most: number; c: Candidate; from: Reading; behind: number };
  const chance = new Map<string, Map<string, Chance>>(), said = layouts.filter((l) => l.length);
  for (const found of said) {
    const m = Math.max(...found.map((r) => r.util)), all = found.reduce((s, r) => s + Math.exp(r.util - m), 0);
    for (const r of found) {
      const sum = r.codes.reduce((s, c) => s + Math.exp(c.z - r.codes[0].z), 0), codes = chance.get(r.family) ?? new Map<string, Chance>();
      chance.set(r.family, codes);
      for (const c of r.codes) {
        const q = ((Math.exp(r.util - m) / all) * Math.exp(c.z - r.codes[0].z)) / sum / said.length, key = c.codes.join(), had = codes.get(key);
        // Drawn as the layout that speaks for it most has it.
        if (!had) codes.set(key, { p: q, most: q, c, from: r, behind: c.behind });
        else Object.assign(had, { p: had.p + q, behind: Math.min(had.behind, c.behind) }, q > had.most ? { most: q, c, from: r } : {});
      }
    }
  }
  return [...chance].map(([id, codes]) => {
    const f = familyById(id)!, [first, next] = [...codes.values()].sort((a, b) => b.p - a.p), { p, c, behind } = first, read = said.flatMap((l) => l.filter((r) => r.family === id)), mean = (of: (r: Reading) => number) => read.reduce((s, r) => s + of(r), 0) / read.length;
    const draw = ({ c, from }: Chance): Drawing => { prepare(f, e, from.loose, !!c.view.chart); return { line: from.line, ...new Fitter(f, c.view, c.at).describe(c.codes) }; };
    return {
      family: f.id, name: f.name, brand: f.brand, status: f.status, codes: c.codes, p, altCodes: next?.c.codes, altP: next?.p ?? 0,
      util: mean((r) => r.util), fit: mean((r) => r.codes[0].z - r.codes[0].stamp), stamp: c.stamp, behind, named: nameEvidence(f, stamps.filter((s) => !s.blank)), stamped: behind < STAMP_AGREES && stampsFor(f, stamps).some((s) => s.digits === digitsOf(c.codes)),
      blur: e.blur, alt: next && 2 * next.p >= p ? draw(next) : undefined, ...draw(first),
    };
  }).sort((a, b) => b.p - a.p);
}

/** The types not yet read in each layout that carry a name read on the head, or whose code the digits there may be, or all but one
 * digit of it if no reading so far (`best`) fits them and its edge. */
export function stampTypes(ids: string[], found: Reading[][], best: Decode[], stamps: StampCandidate[]): string[][] {
  const fits = best.some((r) => r.stamped);
  const may = ids.filter((id) => {
    const f = familyById(id)!, digits = (n: number) => stampsFor(f, stamps).some((s) => s.digits.length === n);
    return digits(f.pins) || (!fits && digits(f.pins - 1)) || nameEvidence(f, stamps) > 0;
  });
  return found.map((l) => may.filter((id) => !l.some((r) => r.family === id)));
}

/** The readings so far with those of `more` that the digits or a name read on the head speak for. */
export const joined = (found: Reading[][], more: Reading[][], stamps: StampCandidate[]) =>
  found.map((l, k) => [...l, ...more[k].filter((r) => r.codes[0].stamp > 0 || nameEvidence(familyById(r.family)!, stamps) > 0)]);

/** Readings of a traced edge, best first: of every type on a shortlist, or only of type `fixed`. */
export function decode(e: Edges, fixed?: string, stamps: StampCandidate[] = []): Decode[] {
  const store = new Store(), ids = FAMILIES.filter((f) => !fixed || f.id === fixed).map((f) => f.id);
  const errors = ids.map((id) => coarseErrors(familyById(id)!, e, store));
  const lists = ([0, 1] as const).filter((k) => errors.some((v) => v[k] !== null)).map((k) => (fixed ? ids : shortlist(ids.map((id, i) => ({ id, err: errors[i][k]! })), e)));
  const read = (which: string[][]) => {
    const all = [...new Set(which.flat())].map((id) => readLayouts(familyById(id)!, e, which.map((l) => l.includes(id)), stamps, store));
    return which.map((_, k) => all.map((r) => r[k]).filter((r): r is Reading => r !== null));
  };
  const found = read(lists), best = together(found, e, stamps), more = stampTypes(ids, found, best, stamps);
  return more.some((l) => l.length) ? together(joined(found, read(more), stamps), e, stamps) : best;
}

/** Probability of the first reading, its key type and its code. */
export const probability = (results: Decode[]): number => results[0]?.p ?? 0;

// A reading that puts the key's size (log scale) or shoulder (blade heights) this far from where the crop put them is
// taken again from a crop placed by it (train/pipeline.py placed_by).
const AGAIN_SIZE = 0.09, AGAIN_SHOULDER = 0.16;

/** Where a reading puts the key in the crop, if that is far from where the crop put it: the shoulder, the head side of the
 * blade above it, and a point along the back, in blade heights. */
export function misplaced(d: Decode): { sb: [number, number]; sh: [number, number]; bt: [number, number] } | null {
  const x = d.shift + d.scale * d.dx, size = d.scale * d.sx;
  if (familyById(d.family)!.stop === 'tip' || (Math.abs(Math.log(size)) <= AGAIN_SIZE && Math.abs(x) <= AGAIN_SHOULDER)) return null;
  const [a, b] = d.line, n = Math.hypot(1, a), y = a * x + b;
  return { sb: [x, y], sh: [x - (size * a) / n, y + size / n], bt: [x + (2.5 * size) / n, y + (2.5 * size * a) / n] };
}

export function familyById(id: string): Family | undefined {
  return FAMILIES.find((f) => f.id === id);
}

/** A point of a reading (x and height in its view) in the crop, in blade heights. */
function toCrop(d: Decode, x: number, h: number): [number, number] {
  if (d.chart) { const q = onChart(x, h); return d.chart.map((m) => m.reduce((s, v, i) => s + v * q[i], 0)) as [number, number]; }
  const X = d.shift + d.scale * x;
  return [X, d.line[0] * X + d.line[1] + d.unit * h];
}

/** The share of a cut's flat over which the drawn edge keeps to the depth that was read; the way (blade heights) on which it returns to
 * the traced edge before the first cut and after the last; how far the metal can lie above the type's shape; and a fall of the
 * traced edge, within 5 points that lie STEP apart, that only a shoulder has. */
const FLAT_KEPT = 0.6, REACH = 0.25, ABOVE = 0.04, FALL = 0.05, STEP = 0.004;

/** The bitting edge of a decode (optionally with edited codes) as crop-frame bh points: the traced edge `top`, led through the depths
 * that were read. Between the cuts keys are worn and filed in ways that no type's shape has. Where a code was edited, the edge
 * moves by as much as the type's shape does. */
export function profilePoints(d: Decode, codes: number[], top: ArrayLike<number>): [number, number][] {
  const f = familyById(d.family);
  if (!f) return [];
  const at = d.stations, last = at.length - 1, half = (d.sx * f.flat) / 2, kept = FLAT_KEPT * half, root = (c: number) => f.roots[f.codes.indexOf(c)] ?? f.roots[0];
  const xsTrue = stationTrue(f, d.sx, d.dx, d.k, d.xtip, d.xsh), o = origin(f, d.dx, d.xsh);
  const shape = (xt: number, code: number[]) => code.reduce((p, c, i) => Math.min(p, root(c) + Math.max(Math.abs(xt - xsTrue[i]) - f.flat / 2, 0) * f.slope), 1);
  let edge: { x: number; y: number; most: number; read: (i: number) => number; point: (y: number) => [number, number] }[] = [];
  for (let x = (f.stop === 'tip' ? d.xsh : Math.max(d.xsh, d.dx)) + 0.01; x <= at[last] + 0.45 * d.sx * f.spacing; x += STEP) {
    const xm = x - o, den = d.sx - d.k * xm;
    if (den <= 0.1) continue;
    const xt = xm / den, inCrop = (p: number) => toCrop(d, x, d.beta + (d.gamma * p) / (1 + d.k * xt));
    const [X, Y] = inCrop(shape(xt, d.codes)), [backX, backY] = inCrop(0), y = interp(X, XS, top), moved = inCrop(shape(xt, codes))[1] - Y;
    if (!isNaN(y)) edge.push({ x, y, most: Y + ABOVE, read: (i) => inCrop(root(d.codes[i]))[1], point: (v) => [X + ((v + moved - Y) * (backX - X)) / (backY - Y), v + moved] });
  }
  // The shoulder may lie a little nearer to the tip than it was read: the line starts below it.
  let start = 0;
  for (let i = 5; i < edge.length && edge[i].x < at[0] - half; i++) if (edge[i - 5].y - edge[i].y > FALL) start = i;
  while (start + 1 < edge.length && edge[start].y - edge[start + 1].y > 1.5 * f.slope * STEP) start++;
  edge = edge.slice(start).map((q) => ({ ...q, y: Math.min(q.y, q.most) }));
  if (!edge.length) return [];
  // By how much the trace misses the depths read, on both sides of every cut, is taken out on the way to the next one.
  const miss = (x: number, i: number) => { const q = edge.reduce((a, b) => (Math.abs(b.x - x) < Math.abs(a.x - x) ? b : a)); return q.read(i) - q.y; };
  const before = at.map((x, i) => miss(x - kept, i)), after = at.map((x, i) => miss(x + kept, i));
  return edge.map(({ x, y, read, point }) => {
    const i = at.findIndex((v) => v > x), j = i < 0 ? last : i - 1; // the cuts on both sides
    if (j >= 0 && x <= at[j] + kept) return point(read(j));
    if (i >= 0 && x >= at[i] - kept) return point(read(i));
    const way = i < 0 || j < 0 ? REACH : at[i] - at[j] - 2 * kept, left = (gone: number) => Math.max(1 - gone / way, 0) ** 2;
    return point(y + (j < 0 ? 0 : after[j] * left(x - at[j] - kept)) + (i < 0 ? 0 : before[i] * left(at[i] - kept - x)));
  });
}

/** Where the bottom of a cut of this depth at station i lies in the crop. */
function rootPoint(d: Decode, i: number, code: number): [number, number] {
  const f = familyById(d.family)!, xt = stationTrue(f, d.sx, d.dx, d.k, d.xtip, d.xsh)[i];
  return toCrop(d, d.stations[i], d.beta + (d.gamma * f.roots[f.codes.indexOf(code)]) / (1 + d.k * xt));
}

/** Root height (crop-frame bh) of a code at station i, for drawing depth ladders. */
export const rootY = (d: Decode, i: number, code: number): number => rootPoint(d, i, code)[1];

/** Station i's x in crop-frame bh units, where a cut of this depth has its bottom. */
export const stationCropX = (d: Decode, i: number, code = d.codes[i]): number => rootPoint(d, i, code)[0];

/** The tip's x in crop-frame bh units. */
export const tipCropX = (d: Decode): number => toCrop(d, d.xtip, 0.4)[0];

/** The shoulder x in crop-frame bh units. */
export function shoulderCropX(d: Decode): number {
  return toCrop(d, familyById(d.family)!.stop === 'tip' ? d.xsh : d.dx, 1)[0];
}

export type Tier = 'high' | 'medium' | 'low';

// How sure the first reading is follows from its probability and the blur by a logistic model: a blurred edge is traced worse
// than the fit shows. Set by train/fit_rank.py, and so are the tiers; mirrors decode.py.
const CERTAINTY = [0.18, 1.20, -1.65], BLUR = 0.019;
const CONF_HIGH = 0.88;
const CONF_MEDIUM = 0.53;

/** How much more blurred than usual the cuts are (a log). */
export const blurred = (blur?: number): number => Math.log(Math.max(blur || BLUR, 0.005) / BLUR);

/** How likely the first reading is right, given its probability. */
export function certainty(results: Decode[], p = probability(results)): number {
  if (!results.length) return 0;
  const q = Math.min(Math.max(p, 0.01), 0.99), soft = Math.min(Math.max(blurred(results[0].blur), -1), 1.5);
  return 1 / (1 + Math.exp(-(CERTAINTY[0] + CERTAINTY[1] * Math.log(q / (1 - q)) + CERTAINTY[2] * soft)));
}

const tierOf = (p: number): Tier => (p >= CONF_HIGH ? 'high' : p >= CONF_MEDIUM ? 'medium' : 'low');

/** The digits on the head decided a reading that the traced edge speaks against. */
export const againstEdge = (d: Decode) => d.behind >= STAMP_AGREES;

// A key is of no type in the catalog if the score of the best one is below UNLIKE, with UNLIKE_P times the log of its probability and
// UNLIKE_RARE per level of rarity (half of what that costs a type) added. Set on 173 photos of keys of other types and 333 of known
// keys read right (docs/TRAINING.md, Decoder).
const UNLIKE = -4.6, UNLIKE_P = 2.5, UNLIKE_RARE = 0.93;

/** Whether the key is of none of the types: even the best suits it badly, or hardly better than others do, or its cuts contradict the
 * number on its head. A maker's name does not count, as makers have more types than the catalog. */
export const unlikeAny = (d: Decode) => !d.stamped && (againstEdge(d)
  || d.util - d.named + UNLIKE_P * Math.log(Math.max(d.p, 1e-9)) + UNLIKE_RARE * rarity(familyById(d.family)!) < UNLIKE);

/** Confidence tier, "medium" at most for a reading against the edge; mirrors confidence() in train/decode.py. */
export function confidence(results: Decode[]): Tier {
  const t = tierOf(certainty(results));
  return t === 'high' && againstEdge(results[0]) ? 'medium' : t;
}

/** True when the runner-up code is what holds the tier down, as the top result would rank higher without it, and is at
 * least half as likely: less likely ones are rarely right. The app then shows both readings instead of a generic warning. */
export function altLimits(results: Decode[]): boolean {
  const r = results[0];
  if (!r?.altCodes || 2 * r.altP < r.p) return false;
  const rank: Record<Tier, number> = { low: 0, medium: 1, high: 2 };
  return rank[tierOf(certainty(results, r.p / (1 - r.altP)))] > rank[tierOf(certainty(results))];
}
