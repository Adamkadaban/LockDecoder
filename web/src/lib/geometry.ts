// Canonical frames and small linear-algebra helpers shared by the pipeline.
// Must stay in sync with train/common.py.

export const PX = 180.0;
export const CW = 768;
export const CH = 320;
export const X0 = -0.3;
export const Y1 = 1.428;
export const LOC_SIZE = 512;
export const LOC_STRIDE = 4;

/** 2x3 affine [a, b, c, d, e, f]: x' = a*x + b*y + c, y' = d*x + e*y + f */
export type Affine = [number, number, number, number, number, number];
export type Pt = [number, number];

export function applyAffine(M: Affine, x: number, y: number): Pt {
  return [M[0] * x + M[1] * y + M[2], M[3] * x + M[4] * y + M[5]];
}

export function invertAffine(M: Affine): Affine {
  const [a, b, c, d, e, f] = M;
  const det = a * e - b * d;
  const ia = e / det, ib = -b / det, id = -d / det, ie = a / det;
  return [ia, ib, -(ia * c + ib * f), id, ie, -(id * c + ie * f)];
}

/** Maps canonical crop pixels (u, v) to image pixels. sb = shoulder_back, sh = shoulder_bit, bt = back_tip. */
/** Crop affine from the shoulder_back, shoulder_bit and back_tip landmarks. The vertical axis is
 * perpendicular to the blade back (sb to bt), with only the height taken from sh: a flat key has no
 * shear, and sh - sb from an uncertain shoulder_back landmark sheared real-photo crops by 5-25
 * degrees. Mirrors train/common.py crop_affine(ortho=True). */
export function cropAffine(sb: Pt, sh: Pt, bt: Pt): Affine {
  const d: Pt = [bt[0] - sb[0], bt[1] - sb[1]];
  const dn = Math.hypot(d[0], d[1]) + 1e-9;
  const n: Pt = [d[1] / dn, -d[0] / dn];
  const h = (sh[0] - sb[0]) * n[0] + (sh[1] - sb[1]) * n[1];
  const ey: Pt = [n[0] * h, n[1] * h];
  const eyn = Math.hypot(ey[0], ey[1]);
  const ex: Pt = [(d[0] / dn) * eyn, (d[1] / dn) * eyn];
  return [
    ex[0] / PX, -ey[0] / PX, sb[0] + X0 * ex[0] + Y1 * ey[0],
    ex[1] / PX, -ey[1] / PX, sb[1] + X0 * ex[1] + Y1 * ey[1],
  ];
}

/** Letterbox affine mapping image px to the square locator input (no augmentation). */
export function letterboxAffine(w: number, h: number, size = LOC_SIZE): Affine {
  const s = size / Math.max(w, h);
  return [s, 0, size / 2 - (w / 2) * s, 0, s, size / 2 - (h / 2) * s];
}

export function bhToCrop(x: number, y: number): Pt {
  return [(x - X0) * PX - 0.5, (Y1 - y) * PX - 0.5];
}

export function cropToBh(u: number, v: number): Pt {
  return [X0 + (u + 0.5) / PX, Y1 - (v + 0.5) / PX];
}

/** Column centres of the canonical crop, in blade-height units. */
export const XS: Float64Array = (() => {
  const a = new Float64Array(CW);
  for (let u = 0; u < CW; u++) a[u] = X0 + (u + 0.5) / PX;
  return a;
})();

export function polyfit1(x: number[], y: number[]): [number, number] {
  const n = x.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i];
  }
  const den = n * sxx - sx * sx;
  const a = (n * sxy - sx * sy) / den;
  return [a, (sy - a * sx) / n];
}

/** numpy-style linear-interpolated percentile. */
export function percentile(values: number[], q: number): number {
  if (!values.length) return NaN;
  const s = [...values].sort((a, b) => a - b);
  const pos = (q / 100) * (s.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}
