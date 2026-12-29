/// <reference lib="webworker" />
// Runs the full decode pipeline off the main thread.
import * as ort from 'onnxruntime-web/webgpu';
import { type Decode, type Edges, bladeHeights, blurOf, edges, farFaceOffset, tipX } from './decode';
import {
  type Affine, type Pt, CH, CW, LOC_SIZE, LOC_STRIDE, PX, XS, applyAffine, bhToCrop, cropAffine, invertAffine,
  letterboxAffine,
} from './geometry';
import { type RGBAImage, bitmapToImage, letterbox, shrink, toTensor, warpCrop } from './image';
import { DownloadError, Files, setVisible } from './files';
import { OPTIMIZED, wasmGain } from './rank';
import { createSession, runSession } from './ortQueue';
import { layRuler } from './ruler';
import { KEY_VIEWS, StampReader, type StampCandidate, headCrop, keyCrop } from './stamp';

export interface PipelineResult {
  photo: number; // the worker's number for the photo, to read it again
  width: number; height: number;
  landmarks: Pt[]; landmarkScores: number[];
  M: Affine; crop: RGBAImage; prob: Float32Array;
  edges: Edges; // what the decoder is given
  tail: { M: Affine; crop: RGBAImage } | null; // the crop of edges.tail, on which types placed from the tip are drawn
  decodes: Decode[];
  timings: Record<string, number>; backend: string;
  found: boolean; // whether there is a key in the photo at all
  stamp: StampCandidate[]; // digit strings read on the key head (checked against the edge when decoding)
}

/** A photo read again from another crop. */
export type Reread = Pick<PipelineResult, 'M' | 'crop' | 'prob' | 'edges' | 'tail' | 'stamp'>;

let locator: ort.InferenceSession | null = null;
let reader: ort.InferenceSession | null = null;
let keytype: ort.InferenceSession | null = null;
let rulerModel: ort.InferenceSession | null = null;
let backend = 'wasm';
const initTimings: Record<string, number> = {};
const stampReader = new StampReader();

type Provider = 'webgpu' | 'wasm';
// Severity 3 keeps ORT's errors but drops its warnings: on WebGPU every session warns, as a console
// error, that shape ops run on the CPU, which is by design.
const options = (on: Provider): ort.InferenceSession.SessionOptions => ({ executionProviders: on === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
  graphOptimizationLevel: 'all', logSeverityLevel: 3 });
const blank = (...dims: number[]) => ({ input: new ort.Tensor('float32', new Float32Array(dims.reduce((a, b) => a * b)), dims) });

/** A read faster than this (ms) on the GPU is fast enough not to try the CPU. */
const GPU_FAST = 600;

/** The reader on the GPU, or on the CPU where that is faster: the GPUs of some phones take twice as long. */
async function onFaster(model: Uint8Array): Promise<{ on: Provider; session: ort.InferenceSession }> {
  const read = async (on: Provider) => {
    const session = await createSession(model, options(on));
    try {
      await runSession(session, blank(1, 3, CH, CW)); // compiles the shaders
      const t = performance.now();
      await runSession(session, blank(1, 3, CH, CW));
      return { on, session, ms: performance.now() - t };
    } catch (e) {
      session.release().catch(() => {});
      throw e;
    }
  };
  const gpu = await read('webgpu');
  if (gpu.ms < GPU_FAST) return gpu;
  const cpu = await read('wasm').catch(() => null); // for want of memory, say: then the GPU has to do
  if (!cpu) return gpu;
  const [best, other] = cpu.ms < 0.9 * gpu.ms ? [cpu, gpu] : [gpu, cpu];
  await other.session.release();
  return best;
}

/** Loads the networks, each as soon as its file is there. `remembered` is what an earlier visit found out about onFaster. */
async function init(base: string, forceWasm: boolean, remembered: string | null, threads?: number): Promise<string | undefined> {
  const files = new Files(base, (p) => postMessage({ type: 'progress', ...p })), names = ['ort', 'reader', 'locator', 'ruler', 'keytype'];
  files.expect(names);
  const [runtime, readBuf, locBuf, rulerBuf, typeBuf] = names.map((n) => files.get(n));
  for (const f of [runtime, readBuf, locBuf, rulerBuf, typeBuf]) f.catch(() => {}); // each is awaited in its turn below
  if (threads) ort.env.wasm.numThreads = threads;
  const mjs = `${base}ort/ort-wasm-simd-threaded.asyncify.mjs`;
  ort.env.wasm.wasmPaths = { mjs };
  ort.env.wasm.wasmBinary = (await runtime).buffer;
  // The runtime loads this by itself, but would not say why it failed.
  await import(/* @vite-ignore */ mjs).catch(async () => { throw new DownloadError((await fetch(mjs).catch(() => null))?.status === 404); });
  const adapter = forceWasm || typeof navigator === 'undefined' ? null : await (navigator as any).gpu?.requestAdapter?.();
  const gain = wasmGain(), slow = gain > OPTIMIZED; // the browser's JavaScript optimizer is off
  postMessage({ type: 'gain', gain, slow });
  // How fast each is depends on the GPU and on whether the browser optimizes code.
  const { vendor = '', architecture = '', device = '' } = adapter?.info ?? {}, here = [vendor, architecture, device, slow].join(), known = remembered?.split('|');
  const start = performance.now(), model = await readBuf;
  let t = performance.now();
  backend = !adapter ? 'wasm' : known?.[0] === here ? known[1] : 'webgpu'; // also what a failure below is put down to
  if (adapter && known?.[0] !== here) ({ on: backend, session: reader } = await onFaster(model));
  const opts = options(backend as Provider);
  // One run of each network on a blank input compiles the GPU shaders now, while the photo is being
  // taken, instead of during the first decode.
  if (!reader) await runSession((reader = await createSession(model, opts)), blank(1, 3, CH, CW));
  initTimings.reader = performance.now() - t;
  locator = await createSession(await locBuf, opts);
  await runSession(locator, blank(1, 3, LOC_SIZE, LOC_SIZE));
  rulerModel = await createSession(await rulerBuf, opts);
  await runSession(rulerModel, blank(1, 3, CH, CW));
  keytype = await createSession(await typeBuf, opts);
  await readLooks({ data: new Uint8ClampedArray(4), width: 1, height: 1 }, [0.1, 0, 0, 0, 0.1, 0]);
  initTimings.networks = performance.now() - start;
  // The stamped-code reader is optional: it loads after the decoder is ready. A photo read while it
  // is still loading waits for it at the stamp step (see run); if it fails to load, photos are
  // decoded without it.
  const more = new Files(base);
  stampLoading = Promise.all([more.get('stamp_det'), more.get('stamp_rec')])
    .then(([det, rec]) => stampReader.load(det, rec, opts))
    .catch(() => {});
  stampLoading.then(() => more.tidy()).catch(() => {});
  return adapter ? `${here}|${backend}` : undefined;
}

let stampLoading: Promise<void> = Promise.resolve();
// Longest wait at the stamp step for the stamped-code reader to finish loading. Matching runs in the
// meantime, so the wait rarely adds time; without it, the same photo read in the first seconds after
// the page opens could get a different answer.
const STAMP_LOAD_WAIT_MS = 10000;

function sigmoid(x: number) { return 1 / (1 + Math.exp(-x)); }

/** A point the user tapped (image px) and the spread of a Gaussian preference around it (image px). */
export interface Focus { x: number; y: number; sigma: number }

// Landmarks. Each heatmap may peak in several places, on another key or on anything with a similar corner, and the
// highest peaks need not belong together. The combination that looks most like a blade is taken instead. Mirrors
// train/pipeline.py (heat_peaks, blade_shape, oddness, impossible, view_quality, view_parts, Pipeline.locate).
const PEAKS = 5, PEAK_MIN = 0.12;
/** Below this, or for peaks that no blade explains, parts of the photo are searched, upright and turned. */
const VIEW_SCORE = 0.6;
const VIEW_PARTS = [0.6, 0.4];
const VIEW_MAX = 1800;
/** The search ends after this long with the best view so far: without a GPU every view takes half a second or more. */
const VIEW_MS = 12_000;

interface Located { pts: Pt[]; scores: number[] }
/** One view's answer and its viewQuality. */
type Viewed = Located & { q: number };

/** A place in a photo that looks like a blade, and how much (viewQuality). */
export type Place = { pts: Pt[]; q: number };

/** Separate maxima of one probability map, best first: [score, x, y], sub-pixel, in heatmap pixels. */
function heatPeaks(p: Float32Array, S: number): [number, number, number][] {
  const at: number[] = [];
  let first = 0;
  for (let i = 0; i < S * S; i++) {
    if (p[i] > p[first]) first = i;
    if (!(p[i] > PEAK_MIN)) continue;
    const y = Math.floor(i / S), x = i % S;
    let top = true;
    for (let v = Math.max(y - 4, 0); top && v <= Math.min(y + 4, S - 1); v++) {
      for (let u = Math.max(x - 4, 0); u <= Math.min(x + 4, S - 1); u++) if (p[v * S + u] > p[i] + 1e-7) { top = false; break; }
    }
    if (top) at.push(i);
  }
  const best = at.length ? at.sort((i, j) => p[j] - p[i] || i - j).slice(0, PEAKS) : [first];
  return best.map((i) => {
    const y = Math.floor(i / S), x = i % S;
    let sw = 1e-9, sx = 0, sy = 0;
    for (let v = Math.max(y - 2, 0); v < Math.min(y + 3, S); v++) {
      for (let u = Math.max(x - 2, 0); u < Math.min(x + 3, S); u++) { const w = p[v * S + u]; sw += w; sx += w * u; sy += w * v; }
    }
    return [p[i], sx / sw, sy / sw];
  });
}

/** Cosine of the angle at the shoulder, blade length over height, and the tip along (lengths) and above (heights) the back. */
function bladeShape([sh, sb, bt, tip]: Pt[]): [number, number, number, number] {
  const ax = sh[0] - sb[0], ay = sh[1] - sb[1], dx = bt[0] - sb[0], dy = bt[1] - sb[1];
  const A = Math.hypot(ax, ay) + 1e-9, L = Math.hypot(dx, dy) + 1e-9, ux = dx / L, uy = dy / L;
  const side = ay * ux - ax * uy >= 0 ? 1 : -1, tx = tip[0] - sb[0], ty = tip[1] - sb[1];
  return [(ax * dx + ay * dy) / (A * L), L / A, (tx * ux + ty * uy) / L, ((ty * ux - tx * uy) * side) / A];
}

/** How unlike a blade the landmarks are (a negative log-likelihood), 0 for the usual range of real photos. */
function oddness(pts: Pt[]): number {
  const [c, r, x, y] = bladeShape(pts);
  const out = (v: number, a: number, b: number, s: number) => (Math.max(a - v, v - b, 0) / s) ** 2 / 2;
  return out(c, -0.45, 0.45, 0.12) + out(Math.log(Math.max(r, 1e-3)), Math.log(1.9), Math.log(5.6), 0.12)
    + out(x, 1.02, 1.35, 0.06) + out(y, -0.05, 0.8, 0.15);
}

function impossible(pts: Pt[]): boolean {
  const [c, r, x, y] = bladeShape(pts);
  return Math.abs(c) > 0.7 || !(r > 1.5 && r < 6.2) || !(x > 0.93 && x < 2.5) || !(y > -0.6 && y < 1.3);
}

const low3 = (s: number[]) => Math.min(s[0], s[1], s[2]);

/** Ranks what different views of a photo found. */
function viewQuality({ pts, scores }: Located): number {
  const [c, r] = bladeShape(pts);
  return low3(scores) - (impossible(pts) ? 1 : 0) - 0.25 * Math.max(Math.abs(c) - 0.35, 0) - 0.05 * Math.max(2 - r, 0) - 0.05 * Math.max(r - 4.6, 0);
}

/** The whole photo, then overlapping parts of it: [x, y, width, height]. */
function viewParts(w: number, h: number): [number, number, number, number][] {
  const out: [number, number, number, number][] = [[0, 0, w, h]];
  for (const f of VIEW_PARTS) {
    const s = Math.floor(Math.max(w, h) * f);
    const [xs, ys] = [w, h].map((n) => {
      const k = n > s ? Math.ceil((n - s) / (0.5 * s)) : 0;
      return k ? Array.from({ length: k + 1 }, (_, i) => Math.floor(((n - s) * i) / k)) : [0];
    });
    for (const x of xs) for (const y of ys) out.push([x, y, Math.min(s, w), Math.min(s, h)]);
  }
  return out;
}

/** Landmarks and their scores, chosen together, and whether the highest peaks already agreed. */
async function locateOnce(img: RGBAImage, focus?: Focus): Promise<Located & { agreed: boolean }> {
  const A = letterboxAffine(img.width, img.height);
  const x = letterbox(img, A);
  const out = await runSession(locator!, { input: new ort.Tensor('float32', toTensor(x), [1, 3, LOC_SIZE, LOC_SIZE]) });
  const hm = out[locator!.outputNames[0]].data as Float32Array;
  const S = LOC_SIZE / LOC_STRIDE, Ainv = invertAffine(A);
  // With a tapped point, every peak counts for less the further it lies from it, so the tapped key wins over its neighbours.
  let near: Float32Array | null = null;
  if (focus) {
    near = new Float32Array(S * S);
    for (let i = 0; i < S * S; i++) {
      const [px, py] = applyAffine(Ainv, (i % S) * LOC_STRIDE, Math.floor(i / S) * LOC_STRIDE);
      near[i] = Math.exp(-((px - focus.x) ** 2 + (py - focus.y) ** 2) / (2 * focus.sigma ** 2));
    }
  }
  const found: [number, number, number, number][][] = [];  // weight in the choice, x, y, the network's own score
  for (let k = 0; k < 4; k++) {
    const p = new Float32Array(S * S);
    for (let i = 0; i < S * S; i++) p[i] = sigmoid(hm[k * S * S + i]);
    if (near) {
      const w = p.map((v, i) => v * near![i]);
      let m = 1e-9;
      for (const v of w) m = Math.max(m, v);
      found.push(heatPeaks(w.map((v) => v / m), S).map(([r, u, v]) => [r, u, v, p[Math.round(v) * S + Math.round(u)]]));
    } else {
      found.push(heatPeaks(p, S).map(([r, u, v]) => [r, u, v, r]));
    }
  }
  let best = -Infinity, pick = found.map((f) => f[0]);
  for (const a of found[0]) for (const b of found[1]) for (const c of found[2]) for (const d of found[3]) {
    const v = Math.log(a[0]) + Math.log(b[0]) + Math.log(c[0]) + 0.5 * Math.log(d[0])
      - Math.min(oddness([a, b, c, d].map((q) => [q[1], q[2]] as Pt)), 12);
    if (v > best) { best = v; pick = [a, b, c, d]; }
  }
  const first = found.map((f) => [f[0][1], f[0][2]] as Pt), scores = pick.map((q) => q[3]);
  const agreed = !impossible(first) && low3(found.map((f) => f[0][3])) >= VIEW_SCORE && low3(scores) >= VIEW_SCORE;
  return { pts: pick.map((q) => applyAffine(Ainv, q[1] * LOC_STRIDE, q[2] * LOC_STRIDE)), scores, agreed };
}

function cropRGBA(img: RGBAImage, x0: number, y0: number, x1: number, y1: number): RGBAImage {
  const cw = x1 - x0, ch = y1 - y0;
  const data = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    const src = ((y0 + y) * img.width + x0) * 4;
    data.set(img.data.subarray(src, src + cw * 4), y * cw * 4);
  }
  return { data, width: cw, height: ch };
}

async function locate(img: RGBAImage, focus?: Focus): Promise<Located & { views?: Viewed[] }> {
  if (!focus) return locateIn(img);
  // A tapped point: look in a window around it, so the key fills more of the locator's input, and
  // prefer peaks near the point (locateOnce).
  const half = Math.max(Math.round(3 * focus.sigma), 64);
  const x0 = Math.max(0, Math.round(focus.x - half)), y0 = Math.max(0, Math.round(focus.y - half));
  const x1 = Math.min(img.width, Math.round(focus.x + half)), y1 = Math.min(img.height, Math.round(focus.y + half));
  const r = await locateIn(cropRGBA(img, x0, y0, x1, y1), { x: focus.x - x0, y: focus.y - y0, sigma: focus.sigma });
  return { pts: r.pts.map(([x, y]) => [x + x0, y + y0] as Pt), scores: r.scores };
}

async function locatePart(img: RGBAImage, x0: number, y0: number, x1: number, y1: number, focus?: Focus): Promise<Located> {
  const r = await locateOnce(cropRGBA(img, x0, y0, x1, y1), focus && { ...focus, x: focus.x - x0, y: focus.y - y0 });
  return { pts: r.pts.map(([x, y]) => [x + x0, y + y0] as Pt), scores: r.scores };
}

/** A quarter turn anticlockwise. */
function turn(img: RGBAImage): RGBAImage {
  const { width: w, height: h } = img, src = new Uint32Array(img.data.buffer, img.data.byteOffset, w * h), out = new Uint32Array(w * h);
  for (let y = 0; y < w; y++) for (let x = 0; x < h; x++) out[y * h + x] = src[x * w + (w - 1 - y)];
  return { data: new Uint8ClampedArray(out.buffer), width: h, height: w };
}

/** What is found in views of the photo: whole and in parts, upright and turned. */
async function lookAround(img: RGBAImage): Promise<Viewed[]> {
  const k = Math.min(1, VIEW_MAX / Math.max(img.width, img.height)), g = k < 1 ? shrink(img, k) : img, found: Viewed[] = [];
  const end = performance.now() + VIEW_MS;
  for (const [x, y, w, h] of viewParts(g.width, g.height)) {
    if (found.length && performance.now() > end) break;
    const v = cropRGBA(g, x, y, x + w, y + h);
    for (const turned of [false, true]) {
      const r = await locateOnce(turned ? turn(v) : v);
      const pts = r.pts.map(([a, b]) => (turned ? [w - 1 - b, a] : [a, b]) as Pt).map(([a, b]) => [((a + x) * img.width) / g.width, ((b + y) * img.height) / g.height] as Pt);
      found.push({ pts, scores: r.scores, q: viewQuality({ pts, scores: r.scores }) });
    }
  }
  return found;
}

/** The best answer among views of the photo. */
async function searchViews(img: RGBAImage, views: Viewed[]): Promise<Located> {
  const best = views.reduce((a, b) => (b.q > a.q ? b : a));
  const { pts } = best, xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);  // and a closer look at it
  const cx = xs.reduce((a, b) => a + b, 0) / 4, cy = ys.reduce((a, b) => a + b, 0) / 4;
  const r = 1.5 * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  const x0 = Math.max(0, Math.floor(cx - r)), y0 = Math.max(0, Math.floor(cy - r));
  const x1 = Math.min(img.width, Math.floor(cx + r)), y1 = Math.min(img.height, Math.floor(cy + r));
  if (Math.min(x1 - x0, y1 - y0) >= 64) {
    const second = await locatePart(img, x0, y0, x1, y1);
    if (viewQuality(second) > best.q) return second;
  }
  return best;
}

async function locateIn(img: RGBAImage, focus?: Focus): Promise<Located & { views?: Viewed[] }> {
  const first = await locateOnce(img, focus);
  if (!first.agreed && !focus) {
    const views = await lookAround(img);
    return { ...(await searchViews(img, views)), views };
  }
  const { pts, scores } = first;
  const w = img.width, h = img.height;
  const s = LOC_SIZE / Math.max(w, h);
  const dist = (a: Pt, b: Pt) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const span = Math.max(dist(pts[0], pts[2]), dist(pts[1], pts[3]));
  if (low3(scores) < 0.75 || span * s < 180) {
    const cx = pts.reduce((a, p) => a + p[0], 0) / 4, cy = pts.reduce((a, p) => a + p[1], 0) / 4;
    const half = Math.floor(Math.max(1.4 * Math.max(span, dist(pts[0], pts[3])), 0.25 * Math.min(w, h)));
    const x0 = Math.max(0, Math.floor(cx - half)), y0 = Math.max(0, Math.floor(cy - half));
    const x1 = Math.min(w, Math.floor(cx + half)), y1 = Math.min(h, Math.floor(cy + half));
    if (x1 - x0 >= 64 && y1 - y0 >= 64 && (x1 - x0 < 0.85 * w || y1 - y0 < 0.85 * h)) {
      const second = await locatePart(img, x0, y0, x1, y1, focus);
      if (low3(second.scores) > low3(scores) && oddness(second.pts) <= oddness(pts) + 0.5) return second;
    }
  }
  return first;
}

/** How likely each key type is by the looks of the head and of the blade (train/keytype.py probs). */
async function readLooks(img: RGBAImage, M: Affine): Promise<number[][]> {
  const crops = KEY_VIEWS.map((v) => keyCrop(img, M, v, 114)), [{ width, height }] = crops, n = 3 * width * height, input = new Float32Array(crops.length * n);
  crops.forEach((c, i) => input.set(toTensor(c), i * n));
  const r = await runSession(keytype!, { input: new ort.Tensor('float32', input, [crops.length, 3, height, width]) });
  const all = Array.from(r[keytype!.outputNames[0]].data as Float32Array), k = all.length / crops.length;
  return crops.map((_, i) => {
    const z = all.slice(i * k, (i + 1) * k), m = Math.max(...z), e = z.map((q) => Math.exp(q - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map((q) => q / s);
  });
}

const READ_SCALE = 0.55;
// Locator peak scores below this mean there is no key blade in the photo.
const MIN_LANDMARK_SCORE = 0.52;

async function read(img: RGBAImage, M: Affine, target = 1.0): Promise<{ crop: RGBAImage; input: Float32Array; prob: Float32Array; far: Float32Array | null }> {
  const crop = warpCrop(img, M, target), input = toTensor(crop);
  const out = await runSession(reader!, { input: new ort.Tensor('float32', input, [1, 3, CH, CW]) });
  const logits = out[reader!.outputNames[0]].data as Float32Array;
  // Channel 0: near-face outline. A two-face reader adds channel 1: the far face, whose offset
  // measures the key's tilt about its long axis.
  const n = CH * CW;
  const prob = new Float32Array(n);
  for (let i = 0; i < n; i++) prob[i] = sigmoid(logits[i]);
  let far: Float32Array | null = null;
  if (logits.length >= 2 * n) {
    far = new Float32Array(n);
    for (let i = 0; i < n; i++) far[i] = sigmoid(logits[n + i]);
  }
  return { crop, input, prob, far };
}

/** Points in blade heights of crop M, in the photo. */
const toPhoto = (M: Affine, x: number, y: number): Pt => applyAffine(M, ...bhToCrop(x, y));

/** Forget columns whose blade would lie beyond the photo: the crop mirrors the photo at its border, and the reader takes
 * the mirror image for more key (train/pipeline.py inside). */
function clip(img: RGBAImage, M: Affine, ...curves: Float64Array[]): void {
  for (let u = 0; u < CW; u++) {
    const [x, y] = toPhoto(M, XS[u], 0.45);
    if (x < -1 || y < -1 || x > img.width || y > img.height) for (const c of curves) c[u] = NaN;
  }
}

/** Key coordinates of the traced edge. */
async function readRuler(input: Float32Array, top: Float64Array, bot: Float64Array): Promise<Edges['ruler']> {
  const out = await runSession(rulerModel!, { input: new ort.Tensor('float32', input, [1, 3, CH, CW]) });
  return layRuler(out.votes.data as Float32Array, top, bot);
}

// Long blades whose cuts are placed from the tip (BEST) get a second crop with the tip at x = TAIL_TIP, once the tip of the
// first one lies past TAIL_MIN (blade heights).
const TAIL_TIP = 3.8, TAIL_MIN = 3.6;

/** Edges of a crop that ends just past the tip, for types whose cuts are placed from it, and the ruler's reading of it; null
 * where the blade ends well within the first crop (train/pipeline.py tail_view). */
async function readTail(img: RGBAImage, M: Affine, top: Float64Array, bot: Float64Array, wanted: boolean) {
  let e = { top, bot }, moved = 0, r: Awaited<ReturnType<typeof read>> | null = null;
  for (let i = 0; i < 4; i++) {
    const bh = bladeHeights(e.top, e.bot), tip = bh ? tipX(bh.h) : NaN;
    if (isNaN(tip) || (!i && tip < TAIL_MIN && !wanted)) return null;
    const out = tip > XS[CW - 1] - 0.12, step = out ? 1 : tip - TAIL_TIP; // a blade that runs out is followed until its tip shows
    if (i === 3 || (!out && Math.abs(step) < 0.08)) break;
    const [a, b] = bh!.line, n = Math.hypot(1, a), y = a * step + b;
    M = cropAffine(toPhoto(M, step, y), toPhoto(M, step - a / n, y + 1 / n), toPhoto(M, step + 2.5 / n, y + (2.5 * a) / n));
    r = await read(img, M, READ_SCALE);
    e = edges(r.prob);
    moved += step;
  }
  return moved && r ? { edges: { ...e, ruler: await readRuler(r.input, e.top, e.bot) }, M, crop: r.crop } : null;
}

function refine(M: Affine, prob: Float32Array): Affine | null {
  const { top, bot } = edges(prob);
  const bh = bladeHeights(top, bot);
  if (!bh) return null;
  const [a, b] = bh.line;
  const H0 = bh.H0;
  const n = Math.hypot(1, a);
  const d: Pt = [1 / n, a / n];
  const nn: Pt = [-d[1], d[0]];
  const sb: Pt = [bh.xsh, a * bh.xsh + b];
  const sh: Pt = [sb[0] + H0 * nn[0], sb[1] + H0 * nn[1]];
  const bt: Pt = [sb[0] + 2.5 * d[0], sb[1] + 2.5 * d[1]];
  return cropAffine(toPhoto(M, ...sb), toPhoto(M, ...sh), toPhoto(M, ...bt));
}

/** The final read of a crop: everything the decoder is given. 0.55 source px per crop px (about 99 per blade height)
 * reads sharp photos more reliably than full resolution (TARGET in train/pipeline.py). */
async function measure(img: RGBAImage, M: Affine, wantTail: boolean): Promise<Omit<Reread, 'stamp'>> {
  const { crop, input, prob, far } = await read(img, M, READ_SCALE), { top, bot } = edges(prob);
  clip(img, M, top, bot);
  let farOffset: number | null = null;
  if (far) {
    const f = edges(far);
    farOffset = farFaceOffset(top, bot, f.top, f.bot);
  }
  const pxPerBh = PX * Math.min(Math.sqrt(Math.abs(M[0] * M[4] - M[1] * M[3])), READ_SCALE); // effective source px per blade height
  const looks = await readLooks(img, M), ruler = await readRuler(input, top, bot), tail = await readTail(img, M, top, bot, wantTail);
  const front = M[0] * M[4] - M[1] * M[3] > 0; // crops of the other side are mirrored
  return { M, crop, prob, tail, edges: { top, bot, pxPerBh, farOffset, looks, ruler, tail: tail?.edges, front, blur: blurOf(prob) } };
}

/** Digit strings stamped on the head, once their models have loaded. */
async function readStamp(img: RGBAImage, M: Affine): Promise<StampCandidate[]> {
  if (!stampReader.ready) await Promise.race([stampLoading, new Promise((r) => setTimeout(r, STAMP_LOAD_WAIT_MS))]);
  if (!stampReader.ready) return [];
  try { return await stampReader.read(headCrop(img, M)); } catch { return []; }
}

// The last photos, to read them again from another crop, where a key was found in them and what else was; a tapped key has
// no alternatives.
const photos = new Map<number, { img: RGBAImage; pts: Pt[]; q: number; views?: Viewed[]; tapped: boolean }>();
const PHOTOS_KEPT = 2;

/** The crop for the final read of the blade at these landmarks. */
async function straighten(img: RGBAImage, pts: Pt[]): Promise<Affine> {
  let M = cropAffine(pts[1], pts[0], pts[2]);
  for (let i = 0; i < 2; i++) {
    const M2 = refine(M, (await read(img, M)).prob);
    if (!M2) break;
    M = M2;
  }
  return M;
}

async function run(bmp: ImageBitmap, id: number, wantTail: boolean, focus?: Focus): Promise<PipelineResult> {
  const t: Record<string, number> = {};
  let t0 = performance.now();
  const stage = (name: string) => postMessage({ type: 'stage', name });
  stage('find');
  const img = bitmapToImage(bmp);
  t.load = performance.now() - t0;
  t0 = performance.now();
  const { pts, scores, views } = await locate(img, focus);
  t.locate = performance.now() - t0;
  t0 = performance.now();
  if (Math.min(scores[0], scores[1], scores[2]) < MIN_LANDMARK_SCORE) {
    const empty = new Float64Array(CW).fill(NaN);
    return { photo: id, width: img.width, height: img.height, landmarks: pts, landmarkScores: scores, M: cropAffine(pts[1], pts[0], pts[2]),
      crop: { data: new Uint8ClampedArray(CW * CH * 4), width: CW, height: CH }, prob: new Float32Array(CW * CH),
      edges: { top: empty, bot: empty, front: true }, tail: null, decodes: [], timings: t, backend, found: false, stamp: [] };
  }
  photos.set(id, { img, pts, q: viewQuality({ pts, scores }), views, tapped: !!focus });
  while (photos.size > PHOTOS_KEPT) photos.delete(photos.keys().next().value!);
  stage('straighten');
  const M = await straighten(img, pts);
  t.read = performance.now() - t0;
  t0 = performance.now();
  stage('read');
  const m = await measure(img, M, wantTail);
  t.read2 = performance.now() - t0;
  t0 = performance.now();
  // The client starts matching key types on these edges while the stamped code is read below.
  postMessage({ type: 'edges', id, edges: m.edges });
  const stamp = await readStamp(img, M);
  t.stamp = performance.now() - t0;
  return { photo: id, width: img.width, height: img.height, landmarks: pts, landmarkScores: scores, ...m, decodes: [], timings: t, backend, found: true, stamp };
}

/** A photo read once more, from the crop a reading put the key in; null once the photo is gone. */
async function again(photo: number, M: Affine, place: { sb: Pt; sh: Pt; bt: Pt }, wantTail: boolean): Promise<Reread | null> {
  const img = photos.get(photo)?.img;
  if (!img) return null;
  const M2 = cropAffine(toPhoto(M, ...place.sb), toPhoto(M, ...place.sh), toPhoto(M, ...place.bt));
  return { ...(await measure(img, M2, wantTail)), stamp: await readStamp(img, M2) };
}

// At most this many other places that look like a blade are read, if their viewQuality is above OTHER_QUALITY.
const OTHERS = 4, OTHER_QUALITY = 0.2;

/** The place that was read, then the others in the photo that look like a blade, likeliest first (train/pipeline.py others). */
async function places(photo: number): Promise<Place[]> {
  const p = photos.get(photo);
  if (!p || p.tapped) return [];
  p.views ??= await lookAround(p.img);
  const out: Place[] = [{ pts: p.pts, q: p.q }], far = (a: Pt[], b: Pt[]) => Math.max(...[0, 1, 2].map((i) => Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1])));
  for (const v of p.views.slice().sort((a, b) => b.q - a.q)) {
    if (v.q > OTHER_QUALITY && out.length <= OTHERS && out.every(({ pts: w }) => far(v.pts, w) > 0.2 * Math.hypot(w[0][0] - w[2][0], w[0][1] - w[2][1]))) out.push({ pts: v.pts, q: v.q });
  }
  return out;
}

/** The blade at these landmarks, read in full; null once the photo is gone. */
async function readPlace(photo: number, pts: Pt[], wantTail: boolean): Promise<Reread | null> {
  const img = photos.get(photo)?.img;
  if (!img) return null;
  const M = await straighten(img, pts);
  return { ...(await measure(img, M, wantTail)), stamp: await readStamp(img, M) };
}

let ready: Promise<string | undefined> | null = null;
self.onmessage = async (e: MessageEvent) => {
  const msg = e.data;
  if (msg.type === 'visible') return setVisible(msg.on);
  try {
    if (msg.type === 'init') {
      setVisible(msg.visible !== false);
      ready = init(msg.base, !!msg.forceWasm, msg.remembered ?? null, msg.threads);
      const remember = await ready;
      postMessage({ type: 'ready', backend, initTimings, remember });
    } else if (msg.type === 'run') {
      await ready;
      const res = await run(msg.bitmap, msg.id, msg.wantTail, msg.focus);
      postMessage({ type: 'result', id: msg.id, result: res });
    } else if (msg.type === 'again') {
      await ready;
      postMessage({ type: 'result', id: msg.id, result: await again(msg.photo, msg.M, msg.place, msg.wantTail) });
    } else if (msg.type === 'places') {
      await ready;
      postMessage({ type: 'result', id: msg.id, result: await places(msg.photo) });
    } else if (msg.type === 'place') {
      await ready;
      postMessage({ type: 'result', id: msg.id, result: await readPlace(msg.photo, msg.pts, msg.wantTail) });
    }
  } catch (err: any) {
    const kind = err instanceof DownloadError ? (err.gone ? 'gone' : 'download') : undefined;
    postMessage({ type: 'error', id: msg.id, message: String(err?.message ?? err), backend, kind });
  }
};

// A fault inside ONNX Runtime's GPU callbacks escapes as an unhandled rejection and leaves the photo's
// run waiting forever; report it so the client can read the photo again on the CPU (client.ts).
self.addEventListener('unhandledrejection', (e: PromiseRejectionEvent) => {
  postMessage({ type: 'fatal', message: String(e.reason?.message ?? e.reason), backend });
});

export { XS };
