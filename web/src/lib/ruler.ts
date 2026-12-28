// The ruler laid on a read crop. A network (train/calib.py) lets every part of the crop vote on its own place on the
// key; a smooth map fitted to the votes turns the traced edge into cut depths. Mirrors calib.solve and calib.measure.
import { CH, CW, PX, X0, XS, Y1 } from './geometry';

const STRIDE = 8, GW = CW / STRIDE, GH = CH / STRIDE;
const NEAR = 12; // px around the blade whose votes count

/** Share of every grid cell that lies on the traced blade or close to it. */
function seenCells(top: Float64Array, bot: Float64Array): Float64Array {
  const near = new Uint8Array(CW * CH);
  for (let u = 0; u < CW; u++) {
    if (isNaN(top[u]) || isNaN(bot[u])) continue;
    const a = (Y1 - top[u]) * PX - 0.5, b = (Y1 - bot[u]) * PX - 0.5, v0 = Math.floor(a) + 1, v1 = Math.ceil(b) - 1;
    if (v1 < v0) continue;
    for (let v = Math.max(0, v0 - NEAR); v <= Math.min(CH - 1, v1 + NEAR); v++) near[v * CW + u] = 1;
  }
  const cells = new Float64Array(GW * GH);
  for (let v = 0; v < CH; v++) {
    let n = 0; // marked columns within NEAR of u
    for (let u = 0; u < NEAR; u++) n += near[v * CW + u];
    for (let u = 0; u < CW; u++) {
      if (u + NEAR < CW) n += near[v * CW + u + NEAR];
      if (u - NEAR - 1 >= 0) n -= near[v * CW + u - NEAR - 1];
      if (n > 0) cells[Math.floor(v / STRIDE) * GW + Math.floor(u / STRIDE)] += 1 / (STRIDE * STRIDE);
    }
  }
  return cells;
}

const basis = (x: number, y: number) => [1, x - 1.4, y - 0.5, (x - 1.4) * (y - 0.5), (x - 1.4) ** 2];

/** Solves the small symmetric system A m = b in place. */
export function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
    [A[i], A[p]] = [A[p], A[i]];
    [b[i], b[p]] = [b[p], b[i]];
    for (let r = i + 1; r < n; r++) {
      const q = A[r][i] / A[i][i];
      for (let c = i; c < n; c++) A[r][c] -= q * A[i][c];
      b[r] -= q * b[i];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let c = i + 1; c < n; c++) b[i] -= A[i][c] * b[c];
    b[i] /= A[i][i];
  }
  return b;
}

/** Key coordinates of the traced edge from the network's votes (4 x GH x GW: offsets of x and y, log spread of both), or
 * null where too little of the edge is traced. */
export function layRuler(votes: Float32Array, top: Float64Array, bot: Float64Array): { x: Float64Array; y: Float64Array } | null {
  const cols: number[] = [];
  for (let u = 0; u < CW; u++) if (isFinite(top[u])) cols.push(u);
  if (cols.length < 100) return null;
  const seen = seenCells(top, bot), N = GW * GH;
  const maps = [0, 1].map((k) => {
    // A weak pull towards the crop's own coordinates keeps the curved terms quiet where votes are few.
    const ridge = [1e-5, 1e-4, 1e-4, 3e-3, 3e-3], prior = [k ? 0.5 : 1.4, k ? 0 : 1, k ? 1 : 0, 0, 0];
    const A = ridge.map((r, i) => ridge.map((_, j) => (i === j ? r : 0))), b = ridge.map((r, i) => r * prior[i]);
    let total = 1e-9;
    for (let i = 0; i < N; i++) total += Math.exp(-2 * votes[(2 + k) * N + i]) * seen[i];
    for (let v = 0; v < GH; v++) for (let u = 0; u < GW; u++) {
      const i = v * GW + u, w = (Math.exp(-2 * votes[(2 + k) * N + i]) * seen[i]) / total;
      if (!w) continue;
      const x = X0 + ((u + 0.5) * STRIDE) / PX, y = Y1 - ((v + 0.5) * STRIDE) / PX, q = basis(x, y), t = (k ? y : x) + votes[k * N + i];
      for (let r = 0; r < 5; r++) { b[r] += w * q[r] * t; for (let c = 0; c < 5; c++) A[r][c] += w * q[r] * q[c]; }
    }
    return solve(A, b);
  });
  const at = (m: number[]) => Float64Array.from(cols, (u) => basis(XS[u], top[u]).reduce((s, q, i) => s + q * m[i], 0));
  return { x: at(maps[0]), y: at(maps[1]) };
}
