/// <reference lib="webworker" />
// Runs the full decode pipeline off the main thread.
import * as ort from 'onnxruntime-web/webgpu';
import { bladeHeights, edges, farFaceOffset, type Decode } from './decode';
import {
  type Affine, type Pt, CH, CW, LOC_SIZE, LOC_STRIDE, XS, applyAffine, bhToCrop, cropAffine, invertAffine,
  letterboxAffine,
} from './geometry';
import { type RGBAImage, bitmapToImage, letterbox, toTensor, warpCrop } from './image';
import { createSession, runSession } from './ortQueue';
import { HEAD_VIEW, StampReader, type StampCandidate, headCrop } from './stamp';

export interface PipelineResult {
  width: number; height: number;
  landmarks: Pt[]; landmarkScores: number[];
  M: Affine; crop: RGBAImage; prob: Float32Array;
  top: Float64Array; bot: Float64Array; decodes: Decode[];
  timings: Record<string, number>; backend: string; pxPerBh: number;
  farOffset: number | null; // far-face offset (bh) from a two-face reader: long-axis tilt; null if unmeasured
  head: number[] | null; // probabilities of the key's head (train/head.py CLASSES), null without that model
  stamp: StampCandidate[]; // digit strings read on the key head (checked against the edge when decoding)
}

let locator: ort.InferenceSession | null = null;
let reader: ort.InferenceSession | null = null;
let headModel: ort.InferenceSession | null = null;
let backend = 'wasm';
const initTimings: Record<string, number> = {};
const stampReader = new StampReader();

async function init(base: string, forceWasm = false) {
  ort.env.wasm.wasmPaths = `${base}ort/`;
  const hasGPU = !forceWasm && typeof navigator !== 'undefined' && 'gpu' in navigator && !!(await (navigator as any).gpu?.requestAdapter?.());
  const providers = hasGPU ? ['webgpu', 'wasm'] : ['wasm'];
  backend = hasGPU ? 'webgpu' : 'wasm';
  // Severity 3 keeps ORT's errors but drops its warnings: on WebGPU every session warns, as a console
  // error, that shape ops run on the CPU, which is by design.
  const opts: ort.InferenceSession.SessionOptions = { executionProviders: providers, graphOptimizationLevel: 'all', logSeverityLevel: 3 };
  const progress = (name: string) => (p: number) => postMessage({ type: 'progress', name, p });
  const [locBuf, readBuf, headBuf] = await Promise.all([
    fetchWithProgress(`${base}models/locator.onnx`, progress('locator')),
    fetchWithProgress(`${base}models/reader.onnx`, progress('reader')),
    fetchWithProgress(`${base}models/head.onnx`, () => {}),
  ]);
  let t = performance.now();
  locator = await createSession(locBuf, opts);
  reader = await createSession(readBuf, opts);
  headModel = await createSession(headBuf, opts);
  initTimings.sessions = performance.now() - t;
  // One run of each model on a blank input compiles the GPU shaders now, while the photo is being
  // taken, instead of during the first decode.
  t = performance.now();
  await runSession(locator, { input: new ort.Tensor('float32', new Float32Array(3 * LOC_SIZE * LOC_SIZE), [1, 3, LOC_SIZE, LOC_SIZE]) });
  await runSession(reader, { input: new ort.Tensor('float32', new Float32Array(3 * CH * CW), [1, 3, CH, CW]) });
  await runSession(headModel, { input: new ort.Tensor('float32', new Float32Array(3 * HEAD_SIZE * HEAD_SIZE), [1, 3, HEAD_SIZE, HEAD_SIZE]) });
  initTimings.warmup = performance.now() - t;
  // The stamped-code reader is optional: it loads after the decoder is ready. A photo read while it
  // is still loading waits for it at the stamp step (see run); if it fails to load, photos are
  // decoded without it.
  stampLoading = Promise.all([fetchWithProgress(`${base}models/stamp_det.onnx`, () => {}), fetchWithProgress(`${base}models/stamp_rec.onnx`, () => {})])
    .then(([det, rec]) => stampReader.load(det, rec, opts))
    .catch(() => {});
}

let stampLoading: Promise<void> = Promise.resolve();
// Longest wait at the stamp step for the stamped-code reader to finish loading. Matching runs in the
// meantime, so the wait rarely adds time; without it, the same photo read in the first seconds after
// the page opens could get a different answer.
const STAMP_LOAD_WAIT_MS = 10000;

async function fetchWithProgress(url: string, onp: (p: number) => void): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`Failed to load ${url}`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (total) onp(got / total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  onp(1);
  return out;
}

function sigmoid(x: number) { return 1 / (1 + Math.exp(-x)); }

/** A point the user tapped (image px) and the spread of a Gaussian preference around it (image px). */
export interface Focus { x: number; y: number; sigma: number }

async function locateOnce(img: RGBAImage, focus?: Focus): Promise<{ pts: Pt[]; scores: number[] }> {
  const A = letterboxAffine(img.width, img.height);
  const x = letterbox(img, A);
  const out = await runSession(locator!, { input: new ort.Tensor('float32', toTensor(x), [1, 3, LOC_SIZE, LOC_SIZE]) });
  const hm = out[locator!.outputNames[0]].data as Float32Array;
  const S = LOC_SIZE / LOC_STRIDE;
  const K = hm.length / (S * S);
  const Ainv = invertAffine(A);
  // With a focus point, each landmark takes the peak that is strongest after a log-Gaussian penalty
  // on its distance from the point, so the tapped key wins over its neighbours.
  let pen: Float32Array | null = null;
  if (focus) {
    pen = new Float32Array(S * S);
    for (let i = 0; i < S * S; i++) {
      const [px, py] = applyAffine(Ainv, (i % S) * LOC_STRIDE, Math.floor(i / S) * LOC_STRIDE);
      pen[i] = ((px - focus.x) ** 2 + (py - focus.y) ** 2) / (2 * focus.sigma ** 2);
    }
  }
  const pts: Pt[] = [], scores: number[] = [];
  for (let k = 0; k < K; k++) {
    const off = k * S * S;
    let bi = 0;
    if (pen) {
      for (let i = 1; i < S * S; i++) if (hm[off + i] - pen[i] > hm[off + bi] - pen[bi]) bi = i;
    } else {
      for (let i = 1; i < S * S; i++) if (hm[off + i] > hm[off + bi]) bi = i;
    }
    const y0 = Math.floor(bi / S), x0 = bi % S;
    let sw = 0, sx = 0, sy = 0;
    for (let y = Math.max(y0 - 2, 0); y < Math.min(y0 + 3, S); y++) {
      for (let x = Math.max(x0 - 2, 0); x < Math.min(x0 + 3, S); x++) {
        const w = sigmoid(hm[off + y * S + x]);
        sw += w; sx += w * x; sy += w * y;
      }
    }
    pts.push(applyAffine(Ainv, (sx / sw) * LOC_STRIDE, (sy / sw) * LOC_STRIDE));
    scores.push(sigmoid(hm[off + bi]));
  }
  return { pts, scores };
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

async function locate(img: RGBAImage, focus?: Focus): Promise<{ pts: Pt[]; scores: number[] }> {
  if (!focus) return locateIn(img);
  // A tapped point: look in a window around it, so the key fills more of the locator's input, and
  // prefer peaks near the point (locateOnce).
  const half = Math.max(Math.round(3 * focus.sigma), 64);
  const x0 = Math.max(0, Math.round(focus.x - half)), y0 = Math.max(0, Math.round(focus.y - half));
  const x1 = Math.min(img.width, Math.round(focus.x + half)), y1 = Math.min(img.height, Math.round(focus.y + half));
  const r = await locateIn(cropRGBA(img, x0, y0, x1, y1), { x: focus.x - x0, y: focus.y - y0, sigma: focus.sigma });
  return { pts: r.pts.map(([x, y]) => [x + x0, y + y0] as Pt), scores: r.scores };
}

async function locateIn(img: RGBAImage, focus?: Focus): Promise<{ pts: Pt[]; scores: number[] }> {
  const first = await locateOnce(img, focus);
  const { pts, scores } = first;
  const w = img.width, h = img.height;
  const s = LOC_SIZE / Math.max(w, h);
  const dist = (a: Pt, b: Pt) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const span = Math.max(dist(pts[0], pts[2]), dist(pts[1], pts[3]));
  const min3 = Math.min(scores[0], scores[1], scores[2]);
  if (Math.max(...scores) >= 0.35 && (min3 < 0.75 || span * s < 180)) {
    const good = pts.filter((_, i) => scores[i] >= 0.35);
    const cx = good.reduce((a, p) => a + p[0], 0) / good.length;
    const cy = good.reduce((a, p) => a + p[1], 0) / good.length;
    const half = Math.floor(Math.max(1.4 * Math.max(span, dist(pts[0], pts[3])), 0.25 * Math.min(w, h)));
    const x0 = Math.max(0, Math.floor(cx - half)), y0 = Math.max(0, Math.floor(cy - half));
    const x1 = Math.min(w, Math.floor(cx + half)), y1 = Math.min(h, Math.floor(cy + half));
    if (x1 - x0 >= 64 && y1 - y0 >= 64 && (x1 - x0 < 0.85 * w || y1 - y0 < 0.85 * h)) {
      const second = await locateOnce(cropRGBA(img, x0, y0, x1, y1), focus && { ...focus, x: focus.x - x0, y: focus.y - y0 });
      if (Math.min(second.scores[0], second.scores[1], second.scores[2]) > min3) {
        return { pts: second.pts.map(([x, y]) => [x + x0, y + y0] as Pt), scores: second.scores };
      }
    }
  }
  return first;
}

const HEAD_SIZE = Math.round((HEAD_VIEW.x[1] - HEAD_VIEW.x[0]) * HEAD_VIEW.res);

/** Probabilities of the key's head, averaged over the head and its upside-down copy (head.py probs). */
async function readHead(img: RGBAImage, M: Affine): Promise<number[]> {
  const x = toTensor(headCrop(img, M, HEAD_VIEW)), n = HEAD_SIZE, out: number[] = [];
  for (const flip of [false, true]) {
    let v = x;
    if (flip) {
      v = new Float32Array(x.length);
      for (let c = 0; c < 3; c++) for (let y = 0; y < n; y++) v.set(x.subarray((c * n + y) * n, (c * n + y + 1) * n), (c * n + n - 1 - y) * n);
    }
    const r = await runSession(headModel!, { input: new ort.Tensor('float32', v, [1, 3, n, n]) });
    const z = Array.from(r[headModel!.outputNames[0]].data as Float32Array), m = Math.max(...z);
    const e = z.map((q) => Math.exp(q - m)), s = e.reduce((a, b) => a + b, 0);
    e.forEach((q, i) => { out[i] = (out[i] ?? 0) + q / s / 2; });
  }
  return out;
}

const READ_SCALE = 0.55;
// Locator peak scores below this mean there is no key blade in the photo.
const MIN_LANDMARK_SCORE = 0.52;

// Optional test-time averaging of the final read over four half-pixel crop shifts (train/pipeline.py
// LD_TTA=final). Off, as in the Python pipeline: neutral on renders and web photos, one photo worse on
// KeyNet (96.5% against 96.7%).
const FINAL_TTA = false;
const TTA_SHIFTS: [number, number][] = [[0, 0], [0.5, 0], [0, 0.5], [0.5, 0.5]];

/** p(u, v) = q(u - du, v - dv) for du, dv in {0, 0.5}, edge-replicated (cv2.warpAffine of the shift). */
function unshift(q: Float32Array, du: number, dv: number): Float32Array {
  if (!du && !dv) return q;
  const out = new Float32Array(q.length);
  for (let v = 0; v < CH; v++) {
    const v0 = dv ? Math.max(v - 1, 0) : v;
    for (let u = 0; u < CW; u++) {
      const u0 = du ? Math.max(u - 1, 0) : u;
      const a = q[v * CW + u], b = q[v * CW + u0], c = q[v0 * CW + u], d = q[v0 * CW + u0];
      out[v * CW + u] = du && dv ? (a + b + c + d) / 4 : du ? (a + b) / 2 : (a + c) / 2;
    }
  }
  return out;
}

async function readOnce(img: RGBAImage, M: Affine, target: number): Promise<{ crop: RGBAImage; prob: Float32Array; far: Float32Array | null }> {
  const crop = warpCrop(img, M, target);
  const out = await runSession(reader!, { input: new ort.Tensor('float32', toTensor(crop), [1, 3, CH, CW]) });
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
  return { crop, prob, far };
}

async function read(img: RGBAImage, M: Affine, target = 1.0, tta = false): Promise<{ crop: RGBAImage; prob: Float32Array; far: Float32Array | null }> {
  if (!tta) return readOnce(img, M, target);
  const n = CH * CW;
  const prob = new Float32Array(n);
  let far: Float32Array | null = null;
  let crop: RGBAImage | null = null;
  for (const [du, dv] of TTA_SHIFTS) {
    // Shift the sampling by (du, dv) crop px, then shift the prediction back.
    const Ms: Affine = [M[0], M[1], M[2] + M[0] * du + M[1] * dv, M[3], M[4], M[5] + M[3] * du + M[4] * dv];
    const r = await readOnce(img, Ms, target);
    if (!du && !dv) crop = r.crop;
    const p = unshift(r.prob, du, dv);
    for (let i = 0; i < n; i++) prob[i] += p[i] / TTA_SHIFTS.length;
    if (r.far) {
      far ??= new Float32Array(n);
      const q = unshift(r.far, du, dv);
      for (let i = 0; i < n; i++) far[i] += q[i] / TTA_SHIFTS.length;
    }
  }
  return { crop: crop!, prob, far };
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
  const toImg = (p: Pt) => { const [u, v] = bhToCrop(p[0], p[1]); return applyAffine(M, u, v); };
  return cropAffine(toImg(sb), toImg(sh), toImg(bt));
}

async function run(bmp: ImageBitmap, id: number, focus?: Focus): Promise<PipelineResult> {
  const t: Record<string, number> = {};
  let t0 = performance.now();
  const stage = (name: string) => postMessage({ type: 'stage', name });
  stage('find');
  const img = bitmapToImage(bmp);
  t.load = performance.now() - t0;
  t0 = performance.now();
  const { pts, scores } = await locate(img, focus);
  t.locate = performance.now() - t0;
  t0 = performance.now();
  if (Math.min(scores[0], scores[1], scores[2]) < MIN_LANDMARK_SCORE) {
    const empty = new Float64Array(CW).fill(NaN);
    return { width: img.width, height: img.height, landmarks: pts, landmarkScores: scores, M: cropAffine(pts[1], pts[0], pts[2]),
      crop: { data: new Uint8ClampedArray(CW * CH * 4), width: CW, height: CH }, prob: new Float32Array(CW * CH),
      top: empty, bot: empty, decodes: [], timings: t, backend, pxPerBh: 0, farOffset: null, head: null, stamp: [] };
  }
  let M = cropAffine(pts[1], pts[0], pts[2]);
  stage('straighten');
  let { crop, prob } = await read(img, M, 1.0);
  for (let i = 0; i < 2; i++) {
    const M2 = refine(M, prob);
    if (!M2) break;
    M = M2;
    ({ crop, prob } = await read(img, M));
  }
  t.read = performance.now() - t0;
  t0 = performance.now();
  stage('read');
  // Final read at 0.55 source px per crop px (about 99 per blade height): sharp real photos read more
  // reliably than at full resolution (see SCALES in train/pipeline.py). Decoding, the exact
  // per-family search, runs in the client's decoder pool.
  const srcScale = Math.sqrt(Math.abs(M[0] * M[4] - M[1] * M[3]));
  const fin = await read(img, M, READ_SCALE, FINAL_TTA);
  ({ crop, prob } = fin);
  const { top, bot } = edges(prob);
  let farOffset: number | null = null;
  if (fin.far) {
    const f = edges(fin.far);
    farOffset = farFaceOffset(top, bot, f.top, f.bot);
  }
  const pxPerBh = 180 * Math.min(srcScale, READ_SCALE); // effective source px per blade height
  t.read2 = performance.now() - t0;
  t0 = performance.now();
  // The client starts matching key types on these edges while the stamped code is read below.
  const head = await readHead(img, M);
  t.head = performance.now() - t0;
  t0 = performance.now();
  postMessage({ type: 'edges', id, top, bot, pxPerBh, farOffset, head });
  let stamp: StampCandidate[] = [];
  if (!stampReader.ready) await Promise.race([stampLoading, new Promise((r) => setTimeout(r, STAMP_LOAD_WAIT_MS))]);
  if (stampReader.ready) {
    try { stamp = await stampReader.read(headCrop(img, M)); } catch { stamp = []; }
  }
  t.stamp = performance.now() - t0;
  return { width: img.width, height: img.height, landmarks: pts, landmarkScores: scores, M, crop, prob, top, bot,
    decodes: [], timings: t, backend, pxPerBh, farOffset, head, stamp };
}

let ready: Promise<void> | null = null;
self.onmessage = async (e: MessageEvent) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      ready = init(msg.base, !!msg.forceWasm);
      await ready;
      postMessage({ type: 'ready', backend, initTimings });
    } else if (msg.type === 'run') {
      await ready;
      const res = await run(msg.bitmap, msg.id, msg.focus);
      postMessage({ type: 'result', id: msg.id, result: res });
    }
  } catch (err: any) {
    postMessage({ type: 'error', id: msg.id, message: String(err?.message ?? err), backend });
  }
};

// A fault inside ONNX Runtime's GPU callbacks escapes as an unhandled rejection and leaves the photo's
// run waiting forever; report it so the client can read the photo again on the CPU (client.ts).
self.addEventListener('unhandledrejection', (e: PromiseRejectionEvent) => {
  postMessage({ type: 'fatal', message: String(e.reason?.message ?? e.reason), backend });
});

export { XS };
