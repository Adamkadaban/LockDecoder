// Main-thread client for the inference worker.
import { FAMILIES, type Decode, type Edges, type Reading, againstEdge, blurred, familyById, joined, misplaced, probability, shortlist, stampTypes, together } from './decode';
import type { Focus, PipelineResult, Place, Reread } from './infer.worker';
import type { DecodeReply, DecodeRequest } from './decode.worker';
import type { StampCandidate } from './stamp';

type Listener = (msg: any) => void;

// A reading less likely than DOUBT may come from the wrong place: overlapping keys, a padlock's shackle, a box's edge. The
// photo's other places that look like a blade are then read as well, and the one that scores best is taken if it leads by
// OTHER_LEAD (a log-probability). A place scores what its reading does, less OTHER_BLUR for every unit its edge is blurred, plus
// OTHER_LIKE times how much it looks like a blade; how well its code fits counts for OTHER_FIT more than between types
// (train/pipeline.py steps).
const DOUBT = 0.6, OTHER_LEAD = 3, OTHER_BLUR = 2, OTHER_LIKE = 6, OTHER_FIT = 0.53;

/** Which key types to consider: one, several (a brand's), or all. */
export type Choice = string | string[] | undefined;

const wantTail = (family: Choice) => typeof family === 'string' && familyById(family)?.stop === 'tip';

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
    let giveStamp: (s: StampCandidate[]) => void = () => {};
    const stamp = new Promise<StampCandidate[]>((r) => (giveStamp = r));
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
    giveStamp(res.stamp);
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
        const better = await this.match(next.edges, family, next.stamp);
        if (better.length) return { ...res, ...next, decodes: better };
      }
    }
    return { ...res, decodes: rows };
  }

  /** The result, or that of another place in the photo if it is doubtful and the other one scores clearly better. */
  private async compare(res: PipelineResult, family: Choice): Promise<PipelineResult> {
    const [d] = res.decodes;
    if (d && (d.stamped || (probability(res.decodes) >= DOUBT && !againstEdge(d)))) return res;
    for (const l of this.listeners) l({ type: 'stage', name: 'others' });
    const worth = ({ decodes: [d], edges }: PipelineResult, q: number) => (d ? d.util + OTHER_FIT * d.fit - OTHER_BLUR * Math.max(blurred(edges.blur), 0) + OTHER_LIKE * q : -Infinity);
    const places = await this.ask<Place[]>({ type: 'places', photo: res.photo });
    const here = places.find((p) => p.pts.join() === res.landmarks.join()) ?? places[0];
    let best = res, score = here ? worth(res, here.q) + OTHER_LEAD : Infinity;
    for (const { pts, q } of places.filter((p) => p !== here)) {
      const next = await this.ask<Reread | null>({ type: 'place', photo: res.photo, pts, wantTail: wantTail(family) });
      if (!next) break;
      const other = await this.settle({ ...res, ...next, landmarks: pts }, await this.match(next.edges, family, next.stamp), family), s = worth(other, q);
      if (s > score) { best = other; score = s; }
    }
    return best;
  }

  /** Read a photo's edges as another key type (one, or the best of several). A worker that had to move to the CPU no longer
   * has the photo, so then the edges are not read again from a better crop. */
  async redecode(res: PipelineResult, family: Choice): Promise<PipelineResult> {
    return this.retried(async () => this.compare(await this.settle(res, await this.match(res.edges, family, res.stamp), family), family));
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

  /** One request per key type over the pool; replies in the order of `ids`. A type in `homes` goes to that worker, which kept its
   * searches; the others go to any, and are noted there. */
  private async poolMap(ids: string[], request: (family: string) => Omit<DecodeRequest, 'id'>, onDone: () => void, homes = new Map<string, number>()): Promise<DecodeReply[]> {
    const out: DecodeReply[] = new Array(ids.length), at = ids.map((_, i) => i), shared = at.filter((i) => !homes.has(ids[i]));
    const run = async (w: number) => {
      const own = at.filter((i) => homes.get(ids[i]) === w);
      for (let i = own.shift() ?? shared.shift(); i !== undefined; i = own.shift() ?? shared.shift()) {
        homes.set(ids[i], w);
        out[i] = await this.request(w, request(ids[i]));
        onDone();
      }
    };
    await Promise.all(Array.from({ length: this.poolSize() }, (_, w) => run(w)));
    return out;
  }

  /** Readings of traced edges, best first: of one key type, or of the likeliest of several or all types. */
  private async match(edges: Edges, family: Choice, stampIn: StampCandidate[] | Promise<StampCandidate[]>): Promise<Decode[]> {
    // Each worker keeps the searches it ran for this token and reuses them (the results are identical).
    const token = this.nextId++, ids = typeof family === 'string' ? [family] : family ?? FAMILIES.map((f) => f.id);
    const homes = new Map<string, number>();
    let done = 0, total = 2 * ids.length;
    const tick = () => { done++; for (const l of this.listeners) l({ type: 'matchProgress', p: Math.min(1, done / total) }); };
    // The types to read in each layout of the edge: as traced, and by the ruler.
    const read = async (lists: string[][], stamps?: StampCandidate[]): Promise<Reading[][]> => {
      const replies = await this.poolMap([...new Set(lists.flat())], (f) => ({ token, edges, family: f, layouts: lists.map((l) => l.includes(f)), stamps }), tick, homes);
      return lists.map((_, k) => replies.map((r) => (r as { readings: (Reading | null)[] }).readings[k]).filter((r): r is Reading => r !== null));
    };
    if (ids.length === 1) { const stamps = await stampIn; return together(await read([ids, ids], stamps), edges, stamps); }
    let t = performance.now();
    const rough = (await this.poolMap(ids, (f) => ({ token, edges, family: f, rough: true }), tick)).map((r) => (r as { errors: [number, number | null] }).errors);
    const lists = [0, 1].filter((k) => rough.some((e) => e[k] !== null)).map((k) => shortlist(ids.map((id, i) => ({ id, err: rough[i][k]! })), edges));
    total = ids.length + new Set(lists.flat()).size;
    this.lastPasses = { coarse: performance.now() - t };
    t = performance.now();
    const rows = together(await read(lists), edges);
    this.lastPasses.full = performance.now() - t;
    const stamps = await stampIn;
    if (!stamps.length) return rows;
    // The text on the head came after the edges: once more with it, also for types off the shortlists that it speaks for.
    const found = await read(lists, stamps), best = together(found, edges, stamps), more = stampTypes(ids, found, best, stamps);
    return more.some((l) => l.length) ? together(joined(found, await read(more, stamps), stamps), edges, stamps) : best;
  }
}
