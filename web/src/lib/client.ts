// Main-thread client for the inference worker.
import { FAMILIES, FULL_FAMILIES, type Decode, withHead } from './decode';
import type { Focus, PipelineResult } from './infer.worker';
import type { DecodeReply } from './decode.worker';

type Listener = (msg: any) => void;

// A type whose fit to the traced edge is this close to the best one, and whose cuts match the code
// stamped on the head, is shown first.
const STAMP_FAMILY_GAP = 0.01;
// Types checked against a stamped code: any with that many cuts whose fit is within STAMP_WINDOW of the
// best (a stamped type must come within STAMP_FAMILY_GAP to lead, and its full fit can beat a quick one).
const STAMP_WINDOW = 0.02;
const STAMP_CHECKS = 8;

/** Digit strings read on the head, most confident first. */
export function stampDigits(res: PipelineResult): string[] {
  return res.stamp.map((s) => s.digits);
}

/** A failure inside the inference worker, and the backend its models were running on. */
class WorkerError extends Error {
  backend: string;
  constructor(message: string, backend: string) { super(message); this.backend = backend; }
}

export class Decoder {
  private worker!: Worker;
  private pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();
  private nextId = 1;
  private listeners: Listener[] = [];
  /** Durations of the last decode's passes (ms) and the pool size, for the ?debug readout. */
  lastPasses: Record<string, number> = {};
  private onEdges = new Map<number, (m: { top: Float64Array; bot: Float64Array; pxPerBh: number; farOffset: number | null; head: number[] | null }) => void>();
  ready: Promise<string>;
  /** Model session creation and warm-up times (ms), for the ?debug readout. */
  initTimings: Record<string, number> = {};
  private cpu: Promise<string> | null = null;

  constructor() {
    // ?wasm in the URL runs the models on the CPU even where WebGPU is available (for comparing speed).
    const forceWasm = new URLSearchParams(location.search).has('wasm');
    this.ready = this.start(forceWasm).catch((e) => {
      if (e instanceof WorkerError && e.backend === 'webgpu') return this.onCpu();
      throw e;
    });
  }

  /** Start an inference worker; resolves with its backend once the models are loaded. */
  private start(forceWasm: boolean): Promise<string> {
    const worker = new Worker(new URL('./infer.worker.ts', import.meta.url), { type: 'module' });
    this.worker = worker;
    let backend = '';
    const ready = new Promise<string>((resolve, reject) => {
      const fail = (message: string, on: string) => {
        const error = new WorkerError(message, on);
        reject(error);
        for (const p of this.pending.values()) p.reject(error);
        this.pending.clear();
        if (on === 'webgpu') this.onCpu().catch(() => {});
      };
      worker.onmessage = (e) => {
        if (worker !== this.worker) return;
        const m = e.data;
        if (m.type === 'ready') { this.initTimings = m.initTimings ?? {}; backend = m.backend; resolve(m.backend); }
        else if (m.type === 'edges') this.onEdges.get(m.id)?.(m);
        else if (m.type === 'fatal' || (m.type === 'error' && m.id === undefined)) fail(m.message, m.backend);
        else if (m.id !== undefined && this.pending.has(m.id)) {
          const p = this.pending.get(m.id)!;
          this.pending.delete(m.id);
          if (m.type === 'error') p.reject(new WorkerError(m.message, m.backend));
          else p.resolve(m.type === 'decoded' ? m.decodes : m.result);
        }
        for (const l of this.listeners) l(m);
      };
      worker.onerror = (e) => {
        if (worker === this.worker) fail(e.message || 'The decoder stopped unexpectedly.', backend);
      };
    });
    worker.postMessage({ type: 'init', base: new URL(import.meta.env.BASE_URL, location.href).href, forceWasm });
    return ready;
  }

  /** Move the models to the CPU for the rest of the visit: a GPU fault (a driver, or ONNX Runtime's
   * WebGPU backend) fails a read or the start-up, and the CPU reads the same photo, only slower. */
  private onCpu(): Promise<string> {
    if (!this.cpu) {
      this.worker.terminate();
      this.cpu = this.start(true);
    }
    return this.cpu;
  }

  on(l: Listener) { this.listeners.push(l); }

  /** Locate, read and decode a photo. With focus (a tapped point in image px), the key nearest the
   * point is read (infer.worker locate). A read that fails on the GPU is repeated once on the CPU. */
  async run(file: Blob, family?: string, focus?: Focus): Promise<PipelineResult> {
    try {
      return await this.runOnce(file, family, focus);
    } catch (e) {
      if (!(e instanceof WorkerError) || e.backend !== 'webgpu') throw e;
      await this.onCpu();
      return this.runOnce(file, family, focus);
    }
  }

  private async runOnce(file: Blob, family?: string, focus?: Focus): Promise<PipelineResult> {
    const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const id = this.nextId++;
    // Matching starts as soon as the worker has traced the edges, while it reads the stamped code; the
    // stamp is only needed once every type has been fitted.
    let giveStamp: (s: string[]) => void = () => {};
    const stamp = new Promise<string[]>((r) => (giveStamp = r));
    let decoding: Promise<Decode[]> | null = null;
    let t0 = 0;
    this.onEdges.set(id, (m) => {
      for (const l of this.listeners) l({ type: 'stage', name: 'match' });
      t0 = performance.now();
      decoding = this.redecode(m.top, m.bot, family, m.pxPerBh, m.farOffset, stamp, m.head);
      decoding.catch(() => {});
    });
    let res: PipelineResult;
    try {
      res = await new Promise((resolve, reject) => {
        this.pending.set(id, { resolve, reject });
        this.worker.postMessage({ type: 'run', id, bitmap, family, focus }, [bitmap]);
      });
    } catch (e) {
      giveStamp([]);
      throw e;
    } finally {
      this.onEdges.delete(id);
    }
    if (res.pxPerBh > 0) {
      giveStamp(stampDigits(res));
      if (!decoding) {
        for (const l of this.listeners) l({ type: 'stage', name: 'match' });
        t0 = performance.now();
        decoding = this.redecode(res.top, res.bot, family, res.pxPerBh, res.farOffset, stampDigits(res), res.head);
      }
      res.decodes = await decoding;
      res.timings.decode = performance.now() - t0;
      for (const [k, v] of Object.entries(this.lastPasses)) res.timings[`decode.${k}`] = v;
      res.timings.workers = this.poolSize();
    }
    return res;
  }

  // Decoder pool: each family is fitted independently (the exact search takes ~0.5 s per family on a
  // desktop core), so families are spread over a few workers and the results ranked by score.
  private pool: Worker[] = [];
  private poolPending = new Map<number, {
    worker: Worker; resolve: (rows: Decode[]) => void; reject: (error: Error) => void;
  }>();

  private poolWorker(i: number): Worker {
    if (!this.pool[i]) {
      const w = new Worker(new URL('./decode.worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = ({ data }: MessageEvent<DecodeReply>) => {
        const request = this.poolPending.get(data.id);
        if (!request) return;
        this.poolPending.delete(data.id);
        if ('error' in data) request.reject(new Error(data.error));
        else request.resolve(data.decodes);
      };
      w.onerror = (e) => this.failWorker(i, w, e.message || 'The matching worker stopped unexpectedly.');
      w.onmessageerror = () => this.failWorker(i, w, 'The matching worker returned an unreadable response.');
      this.pool[i] = w;
    }
    return this.pool[i];
  }

  /** Reject everything a worker still owes and replace it on the next request. */
  private failWorker(i: number, w: Worker, message: string) {
    for (const [id, request] of this.poolPending) {
      if (request.worker !== w) continue;
      this.poolPending.delete(id);
      request.reject(new Error(message));
    }
    w.terminate();
    if (this.pool[i] === w) delete this.pool[i];
  }

  // A request unanswered this long means the worker died without an error event (a phone can stop a
  // worker under memory pressure): fail rather than wait forever. A slow phone needs seconds per type.
  private static readonly REQUEST_TIMEOUT_MS = 180_000;

  private request(w: number, payload: object): Promise<Decode[]> {
    const id = this.nextId++;
    const worker = this.poolWorker(w);
    return new Promise<Decode[]>((resolve, reject) => {
      const timer = setTimeout(() => this.failWorker(w, worker, 'The matching worker stopped responding.'), Decoder.REQUEST_TIMEOUT_MS);
      const done = <T>(f: (v: T) => void) => (v: T) => { clearTimeout(timer); f(v); };
      this.poolPending.set(id, { worker, resolve: done(resolve), reject: done(reject) });
      try {
        worker.postMessage({ id, ...payload });
      } catch (error) {
        this.poolPending.delete(id);
        done(reject)(error as Error);
      }
    });
  }

  private poolSize(): number {
    return Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 4) - 1));
  }

  /** Run one request per family over the pool; results in family order. `pin` sends each family to
   * the worker that already holds its coarse search for this photo; `used` records where each ran. */
  private async poolMap(ids: string[], msg: (fam: string) => object,
    opts: { pin?: Map<string, number>; used?: Map<string, number>; onDone?: () => void } = {}): Promise<Decode[][]> {
    const n = Math.min(this.poolSize(), ids.length);
    const out: Decode[][] = new Array(ids.length);
    const queues: number[][] = Array.from({ length: n }, () => []);
    if (opts.pin) ids.forEach((id, i) => queues[(opts.pin!.get(id) ?? i) % n].push(i));
    let shared = 0;
    const next = (w: number) => (opts.pin ? queues[w].shift() : shared < ids.length ? shared++ : undefined);
    const run = async (w: number) => {
      for (let i = next(w); i !== undefined; i = next(w)) {
        out[i] = await this.request(w, msg(ids[i]));
        opts.used?.set(ids[i], w);
        opts.onDone?.();
      }
    };
    await Promise.all(Array.from({ length: n }, (_, w) => run(w)));
    return out;
  }

  /** Decode with one key type (`family`), the best of several (`family` an array, e.g. one brand's
   * types), or every type in the catalog (no `family`). */
  async redecode(top: Float64Array, bot: Float64Array, family?: string | string[], pxPerBh?: number,
    farOffset: number | null = null, stampIn: string[] | Promise<string[]> = [], head: number[] | null = null): Promise<Decode[]> {
    // Each worker keeps the coarse searches it ran for this token, so the second pass and any stamp
    // check reuse them instead of searching again (the results are identical).
    const token = this.nextId++;
    const used = new Map<string, number>();
    let stamp: string[] = [];
    const fixed = (fam: string) => this.poolMap([fam], (f) => ({ top, bot, family: f, pxPerBh, farOffset, stamp, token }), { pin: used })
      .then((r) => r[0]);
    if (typeof family === 'string') {
      stamp = await stampIn;
      return fixed(family);
    }
    // As decode() in lib/decode.ts without a fixed family: rank families by coarse fit error, refine
    // the best FULL_FAMILIES fully and the rest from one coarse start.
    const ids = family ?? FAMILIES.map((f) => f.id);
    let done = 0;
    const tick = () => { done++; for (const l of this.listeners) l({ type: 'matchProgress', p: done / (2 * ids.length) }); };
    const tc = performance.now();
    const coarse = await this.poolMap(ids, (fam) => ({ top, bot, family: fam, pxPerBh, farOffset, coarseOnly: true, token }),
      { used, onDone: tick });
    this.lastPasses = { coarse: performance.now() - tc };
    const order = ids.map((id, i) => [coarse[i][0]?.err ?? 9, id] as [number, string]).sort((a, b) => a[0] - b[0]);
    const full = new Set(order.slice(0, FULL_FAMILIES).map((o) => o[1]));
    // Longest jobs first on a shared queue, so a full search never waits behind quick ones on a busy
    // worker; a worker without a type's coarse search repeats it, which is cheap.
    const second = [...order.map((o) => o[1]).filter((id) => full.has(id)), ...order.map((o) => o[1]).filter((id) => !full.has(id))];
    const tf = performance.now();
    const res2 = await this.poolMap(second, (fam) => ({ top, bot, family: fam, pxPerBh, farOffset, quick: !full.has(fam), token }),
      { used, onDone: tick });
    this.lastPasses.full = performance.now() - tf;
    const rows = withHead(res2.flat().sort((a, b) => b.util - a.util), head);
    const fit = Math.min(...rows.map((r) => r.score));
    stamp = await stampIn;
    if (!stamp.length || !rows.length) return rows;
    // A code stamped on the head: check it against the best type and the types with that many cuts that
    // fit nearly as well (a padlock's stamped code can name a type that ranks below several
    // similar-looking ones). The same digits can be valid for several types, so the best stamped fit
    // wins; a type whose unconstrained fit is already worse cannot beat it. A stamped type within
    // STAMP_FAMILY_GAP of the best leads.
    const lens = new Set(stamp.map((s) => s.length));
    const check = [rows[0], ...rows.filter((r) => r !== rows[0] && r.score <= fit + STAMP_WINDOW
      && lens.has(FAMILIES.find((f) => f.id === r.family)!.pins)).slice(0, STAMP_CHECKS)];
    let found: Decode | null = null;
    for (const r of check) {
      if (found && r.score >= found.score) continue;
      const [s] = withHead(await fixed(r.family), head);
      if (s?.stamped && (!found || s.score < found.score)) found = s;
    }
    if (found) {
      const i = rows.findIndex((x) => x.family === found!.family);
      rows[i] = found;
      if (i === 0 || found.score <= fit + STAMP_FAMILY_GAP) {
        rows.splice(i, 1);
        rows.unshift(found);
      }
    }
    return rows;
  }
}
