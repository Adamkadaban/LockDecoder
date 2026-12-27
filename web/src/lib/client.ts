// Main-thread client for the inference worker.
import { COMMON, FAMILIES, type Decode, type Edges, SHORTLIST, familyById, misplaced, probability, shortlist } from './decode';
import type { Pt } from './geometry';
import type { Focus, PipelineResult, Reread } from './infer.worker';
import type { DecodeReply, DecodeRequest } from './decode.worker';

type Listener = (msg: any) => void;

// What a match with the code stamped on the head is worth against another type's score (a log-probability): about one
// wrong type in 150 fits given digits as well as its own best code.
const STAMP_WORTH = 5;

// A reading less likely than DOUBT may come from the wrong place: overlapping keys, a padlock's shackle, a box's edge. The
// photo's other places that look like a blade are then read as well, and the one that scores best is taken if it leads by
// OTHER_LEAD, a log-probability (train/pipeline.py steps).
const DOUBT = 0.6, OTHER_LEAD = 3;

/** Which key types to consider: one, several (a brand's), or all. */
export type Choice = string | string[] | undefined;

const wantTail = (family: Choice) => typeof family === 'string' && familyById(family)?.stop === 'tip';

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
  private onEdges = new Map<number, (e: Edges) => void>();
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
        else if (m.type === 'edges') this.onEdges.get(m.id)?.(m.edges);
        else if (m.type === 'fatal' || (m.type === 'error' && m.id === undefined)) fail(m.message, m.backend);
        else if (m.id !== undefined && this.pending.has(m.id)) {
          const p = this.pending.get(m.id)!;
          this.pending.delete(m.id);
          if (m.type === 'error') p.reject(new WorkerError(m.message, m.backend));
          else p.resolve(m.result);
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
      const lost = new WorkerError('The models moved to the CPU.', 'webgpu');
      for (const p of this.pending.values()) p.reject(lost); // each request is repeated by whoever made it (retried)
      this.pending.clear();
      this.cpu = this.start(true);
    }
    return this.cpu;
  }

  /** A read that fails on the GPU is repeated once on the CPU. */
  private async retried<T>(read: () => Promise<T>): Promise<T> {
    try {
      return await read();
    } catch (e) {
      if (!(e instanceof WorkerError) || e.backend !== 'webgpu') throw e;
      await this.onCpu();
      return read();
    }
  }

  on(l: Listener) { this.listeners.push(l); }

  /** Locate, read and decode a photo. With focus (a tapped point in image px), the key nearest the
   * point is read (infer.worker locate). */
  async run(file: Blob, family?: string, focus?: Focus): Promise<PipelineResult> {
    return this.retried(() => this.runOnce(file, family, focus));
  }

  /** One request to the inference worker. */
  private ask<T>(message: object, transfer: Transferable[] = [], id = this.nextId++): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id }, transfer);
    });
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
    this.onEdges.set(id, (e) => {
      for (const l of this.listeners) l({ type: 'stage', name: 'match' });
      t0 = performance.now();
      decoding = this.match(e, family, stamp);
      decoding.catch(() => {});
    });
    let res: PipelineResult;
    try {
      res = await this.ask<PipelineResult>({ type: 'run', bitmap, family, focus, wantTail: wantTail(family) }, [bitmap], id);
    } catch (e) {
      giveStamp([]);
      throw e;
    } finally {
      this.onEdges.delete(id);
    }
    if (!res.found) return res;
    giveStamp(stampDigits(res));
    res = await this.compare(await this.settle(res, (await decoding) ?? [], family), family);
    res.timings.decode = performance.now() - t0;
    for (const [k, v] of Object.entries(this.lastPasses)) res.timings[`decode.${k}`] = v;
    res.timings.workers = this.poolSize();
    return res;
  }

  /** The result with its readings. If the best one puts the key somewhere else than the crop did, the photo is read
   * again from there: the networks do best on keys that fill the crop the way they do in training. */
  private async settle(res: PipelineResult, rows: Decode[], family: Choice): Promise<PipelineResult> {
    const place = rows.length ? misplaced(rows[0]) : null;
    if (place) {
      const next = await this.ask<Reread | null>({ type: 'again', photo: res.photo, M: res.M, place, wantTail: wantTail(family) });
      if (next) {
        const better = await this.match(next.edges, family, next.stamp.map((s) => s.digits));
        if (better.length) return { ...res, ...next, decodes: better };
      }
    }
    return { ...res, decodes: rows };
  }

  /** The result, or that of another place in the photo if it is doubtful and the other one scores clearly better. */
  private async compare(res: PipelineResult, family: Choice): Promise<PipelineResult> {
    if (res.decodes[0]?.stamped || probability(res.decodes) >= DOUBT) return res;
    for (const l of this.listeners) l({ type: 'stage', name: 'others' });
    let best = res, first = res.decodes.length ? res.decodes[0].util + OTHER_LEAD : -Infinity;
    for (const pts of await this.ask<Pt[][]>({ type: 'others', photo: res.photo })) {
      const next = await this.ask<Reread | null>({ type: 'place', photo: res.photo, pts, wantTail: wantTail(family) });
      if (!next) break;
      const other = await this.settle({ ...res, ...next, landmarks: pts }, await this.match(next.edges, family, next.stamp.map((s) => s.digits)), family);
      if (other.decodes.length && other.decodes[0].util > first) { best = other; first = other.decodes[0].util; }
    }
    return best;
  }

  /** Read a photo's edges as another key type (one, or the best of several). A worker that had to move to the CPU no longer
   * has the photo, so then the edges are not read again from a better crop. */
  async redecode(res: PipelineResult, family: Choice): Promise<PipelineResult> {
    return this.retried(async () => this.compare(await this.settle(res, await this.match(res.edges, family, stampDigits(res)), family), family));
  }

  // Decoder pool: every key type is matched independently, so they are spread over a few workers.
  private pool: Worker[] = [];
  private poolPending = new Map<number, {
    worker: Worker; resolve: (reply: DecodeReply) => void; reject: (error: Error) => void;
  }>();

  private poolWorker(i: number): Worker {
    if (!this.pool[i]) {
      const w = new Worker(new URL('./decode.worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = ({ data }: MessageEvent<DecodeReply>) => {
        const request = this.poolPending.get(data.id);
        if (!request) return;
        this.poolPending.delete(data.id);
        if ('error' in data) request.reject(new Error(data.error));
        else request.resolve(data);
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

  private request(w: number, payload: Omit<DecodeRequest, 'id'>): Promise<DecodeReply> {
    const id = this.nextId++;
    const worker = this.poolWorker(w);
    return new Promise<DecodeReply>((resolve, reject) => {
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

  /** One request per key type over the pool; replies in the order of `ids`. */
  private async poolMap(ids: string[], request: (family: string) => Omit<DecodeRequest, 'id'>, onDone: () => void): Promise<DecodeReply[]> {
    const out: DecodeReply[] = new Array(ids.length);
    let shared = 0;
    const run = async (w: number) => {
      for (let i = shared++; i < ids.length; i = shared++) {
        out[i] = await this.request(w, request(ids[i]));
        onDone();
      }
    };
    await Promise.all(Array.from({ length: Math.min(this.poolSize(), ids.length) }, (_, w) => run(w)));
    return out;
  }

  /** Readings of traced edges, best first: of one key type, or of the likeliest of several or all types. */
  private async match(edges: Edges, family: Choice, stampIn: string[] | Promise<string[]>): Promise<Decode[]> {
    // Each worker keeps the coarse searches it ran for this token and reuses them (the results are identical).
    const token = this.nextId++, ids = typeof family === 'string' ? [family] : family ?? FAMILIES.map((f) => f.id);
    let done = 0;
    const total = ids.length + Math.min(ids.length, SHORTLIST + COMMON.length);
    const tick = () => { done++; for (const l of this.listeners) l({ type: 'matchProgress', p: Math.min(1, done / total) }); };
    const read = async (which: string[], stamp?: string[]) => (await this.poolMap(which, (f) => ({ token, edges, family: f, stamp }), tick))
      .map((r) => (r as { decode: Decode | null }).decode).filter((r): r is Decode => r !== null).sort((a, b) => b.util - a.util);
    if (ids.length === 1) return read(ids, await stampIn);
    let t = performance.now();
    const rough = (await this.poolMap(ids, (f) => ({ token, edges, family: f, rough: true }), tick)).map((r, i) => ({ id: ids[i], err: (r as { err: number }).err }));
    this.lastPasses = { coarse: performance.now() - t };
    t = performance.now();
    const rows = await read(shortlist(rough, edges));
    this.lastPasses.full = performance.now() - t;
    // A stamp that is only part of the code already read (a digit worn or out of the picture) agrees with it.
    const part = (s: string) => s.length < rows[0].codes.length && rows[0].codes.join('').includes(s);
    const stamp = rows.length ? (await stampIn).filter((s) => !part(s)) : [];
    if (!stamp.length) return rows;
    // A code stamped on the head: check it against the best type and every type with that many cuts (the same digits can
    // be valid for several, and the right one may not have made the shortlist). The likeliest type that matches it leads,
    // unless the best reading is likelier still.
    const lens = new Set(stamp.map((s) => s.length));
    const others = rough.filter((r) => r.id !== rows[0].family && lens.has(familyById(r.id)!.pins)).sort((a, b) => a.err - b.err);
    const found = (await read([rows[0].family, ...others.map((r) => r.id)], stamp)).filter((r) => r.stamped)[0];
    if (!found) return rows;
    const rest = rows.filter((r) => r.family !== found.family);
    if (found.util + STAMP_WORTH >= rows[0].util) return [{ ...found, util: Math.max(found.util, rows[0].util) }, ...rest];
    return [...rest, found].sort((a, b) => b.util - a.util);
  }
}
