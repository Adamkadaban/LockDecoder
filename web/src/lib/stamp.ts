// Reads the key's head: many factory and precut keys carry their bitting stamped there, and many the
// maker's name. This finds digit strings and names with PP-OCRv4 (Apache-2.0; the models RapidOCR
// ships), as train/stamp_ocr.py does. They are evidence for the codes and the types they agree with
// (rank.ts stampEvidence, nameEvidence), next to the traced edge, so that a misread or an unrelated
// number does not override the measurement.
import * as ort from 'onnxruntime-web/webgpu';
import { type Affine, PX, X0, Y1 } from './geometry';
import { type RGBAImage, shrink, warpInverse } from './image';
import { createSession, runSession } from './ortQueue';

// Head window in blade heights: x from the shoulder (0) toward the bow, y up from the blade back
// (train/stamp_data.py HX, HY, RES).
const HX = [-3.7, 0.45], HY = [-1.45, 2.45], RES = 144;
// Windows of the network that names the key type: the head with its neck, and the blade (train/keytype.py ALONG, HY, RES).
export const KEY_VIEWS = [[-4.7, 0.3], [-0.8, 4.2]].map((x) => ({ x, y: [-1.25, 2.25], res: 64 }));
// Model indices of the digits in the PP-OCRv4 recogniser's character table (index 0 is the CTC blank).
const DIGIT: Record<number, string> = { 25: '2', 26: '0', 27: '8', 29: '7', 93: '1', 94: '3', 631: '5', 632: '4', 933: '6', 1109: '9' };
// And of the letters, A to Z and then a to z.
const LETTERS = [1221, 3588, 4244, 1220, 4381, 1219, 5128, 425, 3587, 2697, 5193, 3506, 3639, 3589, 4741, 1310, 4731, 5127, 1217, 1381, 4497, 5405, 5033, 5200, 1218, 4136,
  4544, 3463, 4902, 5171, 3332, 4389, 4548, 3539, 3538, 5493, 4849, 2710, 5233, 4547, 4245, 4545, 2156, 1958, 1033, 3333, 1034, 4922, 3537, 2993, 4546, 3316];
const LETTER = new Map(LETTERS.map((i, k) => [i, String.fromCharCode(65 + (k % 26))]));
const DET_THRESH = 0.3, BOX_THRESH = 0.5, UNCLIP = 1.6, TEXT_SCORE = 0.5, DET_MIN_SIDE = 736;

const STAMP_VIEW = { x: HX, y: HY, res: RES };

/** Digits read on the head and how sure the text reader is of them; or, without digits, the key types that carry a maker's name
 * found there, or (`blank`) the number of their blank, and how much that speaks for them (nameEvidence). */
export interface StampCandidate { digits: string; conf: number; types?: string[]; blank?: boolean }

/** A window of the key in the frame of the blade's crop: cuts up, blade to the right, so a key seen from the back is mirrored.
 * `fill`: grey level beyond the photo, which is mirrored there otherwise. */
export function keyCrop(img: RGBAImage, M: Affine, { x: HX, y: HY, res: RES }: typeof STAMP_VIEW, fill?: number): RGBAImage {
  const s = PX / RES;
  // head px -> crop px, then crop px -> image px (M).
  const T: Affine = [s, 0, (HX[0] - X0) * PX + 0.5 * s - 0.5, 0, s, (Y1 - HY[1]) * PX + 0.5 * s - 0.5];
  let A: Affine = [
    M[0] * T[0] + M[1] * T[3], M[0] * T[1] + M[1] * T[4], M[0] * T[2] + M[1] * T[5] + M[2],
    M[3] * T[0] + M[4] * T[3], M[3] * T[1] + M[4] * T[4], M[3] * T[2] + M[4] * T[5] + M[5],
  ];
  const w = Math.round((HX[1] - HX[0]) * RES), h = Math.round((HY[1] - HY[0]) * RES);
  let src = img;
  const scale = Math.sqrt(Math.abs(A[0] * A[4] - A[1] * A[3]));
  if (scale > 1.2) {
    src = shrink(img, 1 / scale);
    const fx = src.width / img.width, fy = src.height / img.height;
    A = [A[0] * fx, A[1] * fx, A[2] * fx, A[3] * fy, A[4] * fy, A[5] * fy];
  }
  return warpInverse(src, A, w, h, fill);
}

/** The key's head with the blade to the right, never mirrored, so that its text can be read. */
export function headCrop(img: RGBAImage, M: Affine): RGBAImage {
  const out = keyCrop(img, M, STAMP_VIEW);
  if (M[0] * M[4] < M[1] * M[3]) flipRows(out);
  return out;
}

/** Three box means of radius r with the border repeated, close to a Gaussian. */
function around(v: Float64Array, w: number, h: number, r: number): Float64Array {
  const pass = (src: Float64Array, n: number, step: number, lines: number, next: number) => {
    const out = new Float64Array(src.length), d = 2 * r + 1;
    for (let l = 0; l < lines; l++) {
      const o = l * next, last = o + (n - 1) * step;
      let sum = 0;
      for (let i = -r; i <= r; i++) sum += src[o + Math.min(Math.max(i, 0), n - 1) * step];
      for (let i = 0; i < n; i++) {
        out[o + i * step] = sum / d;
        sum += (i + r + 1 < n ? src[o + (i + r + 1) * step] : src[last]) - (i - r >= 0 ? src[o + (i - r) * step] : src[o]);
      }
    }
    return out;
  };
  for (let k = 0; k < 3; k++) v = pass(pass(v, w, 1, h, w), h, w, w, 1);
  return v;
}

/** Grey levels relative to their surroundings (train/stamp_data.py even): figures stamped into metal differ from it by
 * little more than shading. */
export function even(im: RGBAImage): RGBAImage {
  const { data, width: w, height: h } = im, n = w * h, g = new Float64Array(n);
  for (let i = 0; i < n; i++) g[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
  const mean = around(g, w, h, Math.round(0.12 * RES));
  for (let i = 0; i < n; i++) g[i] -= mean[i];
  const power = around(g.map((v) => v * v), w, h, Math.round(0.2 * RES)), out = new Uint8ClampedArray(4 * n);
  for (let i = 0; i < n; i++) {
    const v = Math.floor(Math.min(255, Math.max(0, 128 + (45 * g[i]) / (Math.sqrt(Math.max(power[i], 0)) + 6))) + 0.5);
    out[4 * i] = out[4 * i + 1] = out[4 * i + 2] = v;
    out[4 * i + 3] = 255;
  }
  return { data: out, width: w, height: h };
}

function flipRows(im: RGBAImage) {
  const row = im.width * 4;
  for (let y = 0; y < im.height >> 1; y++) {
    const a = im.data.slice(y * row, (y + 1) * row);
    im.data.copyWithin(y * row, (im.height - 1 - y) * row, (im.height - y) * row);
    im.data.set(a, (im.height - 1 - y) * row);
  }
}

function toCanvas(im: RGBAImage): OffscreenCanvas {
  const c = new OffscreenCanvas(im.width, im.height);
  c.getContext('2d')!.putImageData(new ImageData(im.data as any, im.width, im.height), 0, 0);
  return c;
}

/** Resize (smooth) and rotate by a multiple of 90 degrees clockwise. */
function resample(src: OffscreenCanvas, w: number, h: number, rot = 0): RGBAImage {
  const turned = rot % 180 !== 0;
  const c = new OffscreenCanvas(turned ? h : w, turned ? w : h);
  const ctx = c.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.translate(c.width / 2, c.height / 2);
  ctx.rotate((rot * Math.PI) / 180);
  ctx.drawImage(src, -w / 2, -h / 2, w, h);
  return { data: ctx.getImageData(0, 0, c.width, c.height).data, width: c.width, height: c.height };
}

/** BGR planes scaled to [-1, 1] (PaddleOCR reads images with OpenCV). */
function tensorBGR(im: RGBAImage, width = im.width): Float32Array {
  const n = im.height * width;
  const t = new Float32Array(3 * n);
  for (let y = 0; y < im.height; y++) for (let x = 0; x < im.width; x++) {
    const i = (y * im.width + x) * 4, o = y * width + x;
    t[o] = im.data[i + 2] / 127.5 - 1; t[n + o] = im.data[i + 1] / 127.5 - 1; t[2 * n + o] = im.data[i] / 127.5 - 1;
  }
  return t;
}

type Pt = [number, number];

function hull(pts: Pt[]): Pt[] {
  pts = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o: Pt, a: Pt, b: Pt) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo: Pt[] = [], up: Pt[] = [];
  for (const p of pts) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
  for (const p of pts.reverse()) { while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

/** Minimum-area rectangle of a point set (centre, unit axis, half sizes). */
function minRect(pts: Pt[]) {
  const H = hull(pts);
  let best = { area: Infinity, cx: 0, cy: 0, ux: 1, uy: 0, hw: 0, hh: 0 };
  for (let i = 0; i < H.length; i++) {
    const a = H[i], b = H[(i + 1) % H.length];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (len === 0) continue;
    const ux = (b[0] - a[0]) / len, uy = (b[1] - a[1]) / len;
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const p of H) {
      const u = p[0] * ux + p[1] * uy, v = -p[0] * uy + p[1] * ux;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
    const area = (u1 - u0) * (v1 - v0);
    if (area < best.area) {
      const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
      best = { area, cx: cu * ux - cv * uy, cy: cu * uy + cv * ux, ux, uy, hw: (u1 - u0) / 2, hh: (v1 - v0) / 2 };
    }
  }
  if (H.length < 3) {  // a line or a point
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    best = { area: (x1 - x0) * (y1 - y0), cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, ux: 1, uy: 0, hw: (x1 - x0) / 2, hh: (y1 - y0) / 2 };
  }
  return best;
}

/** Rectangle corners ordered as PaddleOCR's get_mini_boxes: top-left, top-right, bottom-right, bottom-left. */
function corners(r: ReturnType<typeof minRect>): Pt[] {
  const p: Pt[] = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) =>
    [r.cx + a * r.hw * r.ux - b * r.hh * r.uy, r.cy + a * r.hw * r.uy + b * r.hh * r.ux] as Pt);
  p.sort((a, b) => a[0] - b[0]);
  const [l1, l2] = p[0][1] <= p[1][1] ? [p[0], p[1]] : [p[1], p[0]];
  const [r1, r2] = p[2][1] <= p[3][1] ? [p[2], p[3]] : [p[3], p[2]];
  return [l1, r1, r2, l2];
}

/** Text boxes from the detector's probability map (PaddleOCR DBPostProcess, fast box score). */
function boxes(prob: Float32Array, W: number, H: number): Pt[][] {
  const on = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    // Threshold, then dilate with a 2x2 kernel anchored at its centre (cv2.dilate).
    let v = 0;
    for (let dy = -1; dy <= 0 && !v; dy++) for (let dx = -1; dx <= 0 && !v; dx++) {
      const yy = y + dy, xx = x + dx;
      if (yy >= 0 && xx >= 0 && prob[yy * W + xx] > DET_THRESH) v = 1;
    }
    on[y * W + x] = v;
  }
  const label = new Int32Array(W * H);
  const out: Pt[][] = [];
  let next = 0;
  for (let s = 0; s < W * H && out.length < 1000; s++) {
    if (!on[s] || label[s]) continue;
    next++;
    const stack = [s], pts: Pt[] = [];
    label[s] = next;
    let psum = 0;
    while (stack.length) {
      const q = stack.pop()!;
      const x = q % W, y = (q - x) / W;
      pts.push([x, y]);
      psum += prob[q];
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
        const r = yy * W + xx;
        if (on[r] && !label[r]) { label[r] = next; stack.push(r); }
      }
    }
    const r = minRect(pts);
    if (Math.min(r.hw, r.hh) * 2 < 3) continue;
    if (psum / pts.length < BOX_THRESH) continue;
    // Unclip: grow the box by area * ratio / perimeter on every side.
    const d = ((4 * r.hw * r.hh) * UNCLIP) / (4 * (r.hw + r.hh));
    const g = { ...r, hw: r.hw + d, hh: r.hh + d };
    if (Math.min(g.hw, g.hh) * 2 < 5) continue;
    out.push(corners(g));
  }
  return out;
}

/** Straightened crop of a text box (PaddleOCR get_rotate_crop_image). */
function boxCrop(src: RGBAImage, b: Pt[]): RGBAImage {
  const w = Math.max(1, Math.round(Math.max(Math.hypot(b[1][0] - b[0][0], b[1][1] - b[0][1]), Math.hypot(b[2][0] - b[3][0], b[2][1] - b[3][1]))));
  const h = Math.max(1, Math.round(Math.max(Math.hypot(b[3][0] - b[0][0], b[3][1] - b[0][1]), Math.hypot(b[2][0] - b[1][0], b[2][1] - b[1][1]))));
  const A: Affine = [(b[1][0] - b[0][0]) / w, (b[3][0] - b[0][0]) / h, b[0][0], (b[1][1] - b[0][1]) / w, (b[3][1] - b[0][1]) / h, b[0][1]];
  const crop = warpInverse(src, A, w, h);
  return h / w >= 1.5 ? resample(toCanvas(crop), w, h, 270) : crop;
}

export class StampReader {
  private det: ort.InferenceSession | null = null;
  private rec: ort.InferenceSession | null = null;

  async load(detBuf: Uint8Array, recBuf: Uint8Array, opts: ort.InferenceSession.SessionOptions) {
    this.det = await createSession(detBuf, opts);
    this.rec = await createSession(recBuf, opts);
    // A blank head (the size headCrop always returns) runs the detector in both orientations, and a
    // blank line the recogniser, so their GPU shaders are compiled before the first photo.
    const w = Math.round((HX[1] - HX[0]) * RES), h = Math.round((HY[1] - HY[0]) * RES);
    await this.read({ data: new Uint8ClampedArray(w * h * 4).fill(255), width: w, height: h });
    await this.recognise({ data: new Uint8ClampedArray(320 * 48 * 4).fill(255), width: 320, height: 48 });
    this.warm = true;
  }

  private warm = false;
  get ready() { return this.warm; }

  /** Digit strings of 4 to 7 digits read on the head, highest confidence first, and the makers' names. */
  async read(head: RGBAImage): Promise<StampCandidate[]> {
    const flat = toCanvas(even(head));
    const found = new Map<string, number>(), texts: string[] = [];
    for (const rot of [0, 90, 180, 270]) {
      const img = resample(flat, head.width, head.height, rot);
      const r = Math.max(1, DET_MIN_SIDE / Math.min(img.width, img.height));
      const W = Math.max(32, Math.round((img.width * r) / 32) * 32), H = Math.max(32, Math.round((img.height * r) / 32) * 32);
      const inp = resample(toCanvas(img), W, H);
      const out = await runSession(this.det!, { [this.det!.inputNames[0]]: new ort.Tensor('float32', tensorBGR(inp), [1, 3, H, W]) });
      const prob = out[this.det!.outputNames[0]].data as Float32Array;
      for (const b of boxes(prob, W, H)) {
        const box = b.map(([x, y]) => [Math.min(Math.max(x * img.width / W, 0), img.width), Math.min(Math.max(y * img.height / H, 0), img.height)] as Pt);
        const line = boxCrop(img, box);
        const text = await this.recognise(line);
        if (!text || text.conf < TEXT_SCORE) continue;
        texts.push(text.chars);
        for (const run of digitRuns(text.chars)) if (!BLANKS[run] && text.conf > (found.get(run) ?? 0)) found.set(run, text.conf);
      }
    }
    return [...[...found].map(([digits, conf]) => ({ digits, conf })).sort((a, b) => b.conf - a.conf), ...namesIn(texts)];
  }

  private async recognise(line: RGBAImage): Promise<{ chars: string; conf: number } | null> {
    const h = 48;
    const rw = Math.max(1, Math.ceil((h * line.width) / line.height));
    const width = Math.max(320, rw);
    const img = resample(toCanvas(line), rw, h);
    const out = await runSession(this.rec!, { [this.rec!.inputNames[0]]: new ort.Tensor('float32', tensorBGR(img, width), [1, 3, h, width]) });
    const t = out[this.rec!.outputNames[0]];
    const [, T, C] = t.dims as number[];
    const p = t.data as Float32Array;
    let chars = '', sum = 0, n = 0, prev = -1;
    for (let i = 0; i < T; i++) {
      let bi = 0, bv = -Infinity;
      for (let c = 0; c < C; c++) { const v = p[i * C + c]; if (v > bv) { bv = v; bi = c; } }
      // Spaces (the last class) are dropped, as stamp_ocr.py does; any other character ends a digit run.
      if (bi !== 0 && bi !== prev) { chars += DIGIT[bi] ?? LETTER.get(bi) ?? (bi === C - 1 ? '' : '|'); sum += bv; n++; }
      prev = bi;
    }
    return n ? { chars, conf: sum / n } : null;
  }
}

/** Runs of 4 to 7 digits (re.findall(r"\d{4,7}") on the recognised text; '|' marks other characters). */
export function digitRuns(text: string): string[] {
  return text.match(/\d{4,7}/g) ?? [];
}

/** Names on heads and the key types that carry them. */
const NAMES: Record<string, string[]> = {
  KWIKSET: ['KW1', 'KW10', 'KW1P'], TITAN: ['KW10'], SCHLAGE: ['SC1', 'SC4'], AMERICAN: ['AM5', 'AM'], MASTER: ['M1'], YALE: ['Y1', 'Y2'], WEISER: ['WR5', 'WR6'], ARROW: ['AR'],
  SARGENT: ['SA', 'SA5'], CORBIN: ['CR6'], RUSSWIN: ['CR6'], LOCKWOOD: ['LW4', 'LW5'],
};
/** Numbers of blanks, which tell the type and are no code. One in 10,000 other keys has the same four digits by chance, about e^-9. */
const BLANKS: Record<string, string[]> = { 1646: ['NA5'] }, BLANK_READ = 9;
// Digits the reader takes letters for.
const ALIKE: Record<string, string> = { 0: 'O', 1: 'I', 3: 'E', 4: 'A', 5: 'S', 8: 'B' };
// Wrong, missing or extra letters per letter up to which a text is a name, if there is little else in it: SCHLIESSTECHNIK is no
// SCHLAGE. On the development photos all 27 names found so were the key's own maker's, and two of the three found with more were not.
const NAME_EDITS = 0.3, NAME_EXTRA = 2;

/** The fewest wrong, missing or extra letters that make a part of `text` the name. */
function edits(name: string, text: string): number {
  let row = new Array(text.length + 1).fill(0);
  for (let i = 1; i <= name.length; i++) {
    const next = [i];
    for (let j = 1; j <= text.length; j++) next.push(Math.min(row[j - 1] + (name[i - 1] === text[j - 1] ? 0 : 1), row[j] + 1, next[j - 1] + 1));
    row = next;
  }
  return Math.min(...row);
}

/** The makers' names in the texts read on a head, each as closely as it was read: exactly, it makes its types e^5 times likelier,
 * with a letter of four wrong e^3. And the numbers of blanks. */
export function namesIn(texts: string[]): StampCandidate[] {
  const numbers = [...new Set(texts.flatMap(digitRuns))].filter((n) => BLANKS[n]).map((n) => ({ digits: '', conf: BLANK_READ, types: BLANKS[n], blank: true }));
  const words = texts.map((t) => t.replace(/\d/g, (d) => ALIKE[d] ?? '').replaceAll('|', '').replace(/MASTERKEY/g, '')).filter((t) => t.length > 2);
  return [...numbers, ...Object.entries(NAMES).flatMap(([name, types]) => {
    const off = Math.min(...words.map((w) => (w.includes(name) ? 0 : w.length > name.length + NAME_EXTRA ? 1 : edits(name, w) / name.length)));
    return off <= NAME_EDITS ? [{ digits: '', conf: 5 - 8 * off, types }] : [];
  })];
}
