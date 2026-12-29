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

/** What went wrong, for the page to say: the download stopped, or the site has a newer version; the browser has WebAssembly
 * switched off, or is too old; the photo cannot be opened; a worker died, as phones let them when they lock or another app
 * needs the memory. */
export type Failure = 'download' | 'gone' | 'unsupported' | 'outdated' | 'photo' | 'stopped' | 'other';
export const failureOf = (e: unknown): Failure => (e instanceof DecoderError ? e.kind : 'other');
export class DecoderError extends Error {
  kind: Failure;
  constructor(message: string, kind: Failure = 'other') { super(message); this.kind = kind; }
}

/** A failure inside an inference worker that had started, or while it did, and the backend its models were running on. */
class WorkerError extends DecoderError {
  engine: Engine;
  backend: string;
  started: boolean;
  constructor(message: string, engine: Engine, backend: string, started: boolean, kind?: Failure) {
    super(message, kind);
    this.engine = engine;
    this.backend = backend;
    this.started = started;
  }
}

/** A worker that says nothing for this long (s, with the page in view) has died without an error event, as when a phone stops it for
 * want of memory. It says something after every run of a network or key type, which take seconds on a slow phone. */
const SILENCE = 60;

const inView = () => typeof document === 'undefined' || document.visibilityState === 'visible';

/** Calls `end` once the page has been in view for `seconds` since the last call of the returned `again`; `stop` ends the wait.
 * A page in the background is slowed or stopped by the phone, so that time does not count. */
function patience(seconds: number, end: () => void): { again: () => void; stop: () => void } {
  let left = seconds, last = performance.now();
  const timer = setInterval(() => {
    const now = performance.now();
    if (inView() && now - last < 3000) left--;
    last = now;
    if (left <= 0) { clearInterval(timer); end(); }
  }, 1000);
  return { again: () => { left = seconds; }, stop: () => clearInterval(timer) };
}

/** What an earlier visit found out about the speed of GPU and CPU (infer.worker onFaster). */
const REMEMBERED = 'lockdecoder-backend';
const remembered = (value?: string): string | null => {
  try {
    if (value !== undefined) localStorage.setItem(REMEMBERED, value);
    return localStorage.getItem(REMEMBERED);
  } catch { return null; }
};

/** The smallest module with a SIMD instruction, which ONNX Runtime cannot do without. */
const SIMD = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);

/** An inference worker from its start to its end. Whatever is asked of it is answered, or fails when it ends. */
class Engine {
  /** Resolves with the backend once the networks are loaded. */
  ready: Promise<string>;
  /** Why nothing can be asked of it any more. */
  dead: WorkerError | null = null;
  private worker: Worker;
  private backend = '';
  private starting = true;
  private open = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();
  private waiting: ReturnType<typeof patience> | null = null;
  private failed: (e: Error) => void = () => {};

  constructor(forceWasm: boolean, tell: Listener) {
    this.worker = new Worker(new URL('./infer.worker.ts', import.meta.url), { type: 'module' });
    this.ready = new Promise<string>((resolve, reject) => {
      this.failed = reject;
      this.worker.onmessage = ({ data: m }) => {
        if (this.dead) return;
        this.waiting?.again();
        if (m.type === 'ready') {
          this.backend = m.backend;
          this.starting = false;
          if (m.remember) remembered(m.remember);
          this.watch();
          resolve(m.backend);
        } else if (m.type === 'fatal' || (m.type === 'error' && m.id === undefined)) {
          return this.end(m.message, m.kind, m.backend);
        } else if ((m.type === 'result' || m.type === 'error') && this.open.has(m.id)) {
          const { resolve: answer, reject: fail } = this.open.get(m.id)!;
          this.open.delete(m.id);
          this.watch();
          if (m.type === 'error') fail(new WorkerError(m.message, this, m.backend, true));
          else answer(m.result);
        }
        tell(m);
      };
    });
    this.ready.catch(() => {});
    this.worker.onerror = (e) => this.end(e.message || 'The decoder stopped unexpectedly.');
    this.worker.postMessage({ type: 'init', base: new URL(import.meta.env.BASE_URL, location.href).href, forceWasm, remembered: remembered(), visible: inView(),
      threads: Number(new URLSearchParams(location.search).get('threads')) || undefined }); // ?threads=N, for comparing speed
    this.watch();
  }

  end(message: string, kind: Failure = 'stopped', backend = this.backend): void {
    if (this.dead) return;
    this.dead = new WorkerError(message, this, backend, !this.starting, kind);
    this.starting = false;
    this.worker.terminate();
    this.failed(this.dead);
    for (const p of this.open.values()) p.reject(this.dead);
    this.open.clear();
    this.watch();
  }

  post(message: object): void { this.worker.postMessage(message); }

  ask<T>(id: number, message: object, transfer: Transferable[] = []): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      if (this.dead) return reject(this.dead);
      this.open.set(id, { resolve, reject });
      this.watch();
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  /** While it starts or something is asked of it: SILENCE without a word means that it died without an error event. */
  private watch(): void {
    if (this.starting || this.open.size) this.waiting ??= patience(SILENCE, () => { this.waiting = null; this.end('The decoder stopped responding.'); });
    else { this.waiting?.stop(); this.waiting = null; }
  }
}

const openPhoto = (file: Blob) => createImageBitmap(file, { imageOrientation: 'from-image' })
  .catch((e) => { throw new DecoderError(String(e?.message ?? e), 'photo'); });

export class Decoder {
  private engine: Engine | null = null;
  private nextId = 1;
  private listeners: Listener[] = [];
  /** Durations of the last decode's passes (ms) and the pool size, for the ?debug readout. */
  lastPasses: Record<string, number> = {};
  private onEdges = new Map<number, (e: Edges) => void>();
  /** Resolves with the backend once the networks are loaded. */
  ready!: Promise<string>;
  private starting = false;
  /** Times of starting the networks (ms), for the ?debug readout. */
  initTimings: Record<string, number> = {};
  /** The browser's JavaScript optimizer is switched off, which makes everything slower, as told by `gain` (rank.ts wasmGain). */
  slow = false;
  gain = 0;

  constructor() {
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', () => this.engine?.post({ type: 'visible', on: inView() }));
    this.load();
  }

  /** Load the decoder, again after it failed: what had arrived of a download is still there. If the networks do not start, for
   * instance because the GPU's driver fails, they get one more chance on the CPU. */
  load(): Promise<string> {
    const lack: Failure | null = typeof WebAssembly === 'undefined' ? 'unsupported' : WebAssembly.validate(SIMD) ? null : 'outdated';
    if (lack) return this.follow(Promise.reject(new DecoderError('No WebAssembly with SIMD.', lack)));
    // ?wasm in the URL runs the models on the CPU even where WebGPU is available (for comparing speed).
    const first = this.start(new URLSearchParams(location.search).has('wasm'));
    return this.follow(first.ready.catch((e) => {
      if (this.engine !== first || e.kind === 'download' || e.kind === 'gone') throw e;
      return this.start(true).ready;
    }));
  }

  private start(forceWasm: boolean): Engine {
    this.engine?.end('The decoder was started again.');
    return (this.engine = new Engine(forceWasm, (m) => {
      if (m.type === 'ready') this.initTimings = m.initTimings ?? {};
      else if (m.type === 'gain') { this.gain = m.gain; this.slow = m.slow; }
      else if (m.type === 'edges') this.onEdges.get(m.id)?.(m.edges);
      if (m.type !== 'ready') this.tell(m);
    }));
  }

  /** The page hears when the decoder starts, is ready or has failed to start. */
  private follow(ready: Promise<string>): Promise<string> {
    this.starting = true;
    this.tell({ type: 'state', state: 'starting' });
    const settled = (state: string, more = {}) => {
      if (this.ready !== out) return;
      this.starting = false;
      this.tell({ type: 'state', state, ...more });
    };
    const out: Promise<string> = ready.then((backend) => { settled('ready', { backend }); return backend; }, (e) => { settled('failed'); throw e; });
    out.catch(() => {});
    return (this.ready = out);
  }

  /** The engine once it is ready, a new one if it has died. */
  private async live(): Promise<Engine> {
    const { dead } = this.engine ?? {};
    if (dead && !this.starting) {
      if (dead.kind === 'download' || dead.kind === 'gone') this.load();
      else this.replace(this.engine!);
    }
    await this.ready;
    return this.engine!;
  }

  /** A new engine with the networks on the CPU, for the rest of the visit, unless `old` has been replaced already. */
  private replace(old: Engine): void {
    if (this.engine === old) this.follow(this.start(true).ready);
  }

  /** A read that fails on the GPU (a driver, or ONNX Runtime's WebGPU backend) is repeated once on the CPU, which reads the same
   * photo, only slower, and one whose worker died is repeated by a new worker. */
  private async retried<T>(read: () => Promise<T>): Promise<T> {
    try {
      return await read();
    } catch (e) {
      if (!(e instanceof WorkerError) || !e.started || (e.backend !== 'webgpu' && e.kind !== 'stopped')) throw e;
      this.replace(e.engine);
      return read();
    }
  }

  private tell(m: any): void { for (const l of this.listeners) l(m); }
  on(l: Listener) { this.listeners.push(l); }

  /** Locate, read and decode a photo. With focus (a tapped point in image px), the key nearest the
   * point is read (infer.worker locate). */
  async run(file: Blob, family?: string, focus?: Focus): Promise<PipelineResult> {
    if (this.starting || this.engine?.dead) (await openPhoto(file)).close?.(); // a file that is no photo is told at once, not after the download
    return this.retried(() => this.runOnce(file, family, focus));
  }

  /** One more request about a photo that was read, or null if the inference worker that has it is gone. */
  private async more<T>(message: object): Promise<T | null> {
    return !this.engine || this.engine.dead || this.starting ? null : this.engine.ask<T>(this.nextId++, message);
  }

  private async runOnce(file: Blob, family?: string, focus?: Focus): Promise<PipelineResult> {
    const engine = await this.live(), bitmap = await openPhoto(file);
    const id = this.nextId++;
    // Matching starts as soon as the worker has traced the edges, while it reads the stamped code; the
    // stamp is only needed once every type has been fitted.
    let giveStamp: (s: StampCandidate[]) => void = () => {};
    const stamp = new Promise<StampCandidate[]>((r) => (giveStamp = r));
    let decoding: Promise<Decode[]> | null = null;
    let t0 = 0;
    this.onEdges.set(id, (e) => {
      this.tell({ type: 'stage', name: 'match' });
      t0 = performance.now();
      decoding = this.match(e, family, stamp);
      decoding.catch(() => {});
    });
    let res: PipelineResult;
    try {
      res = await engine.ask<PipelineResult>(id, { type: 'run', bitmap, family, focus, wantTail: wantTail(family) }, [bitmap]);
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
      const next = await this.more<Reread | null>({ type: 'again', photo: res.photo, M: res.M, place, wantTail: wantTail(family) });
      if (next) {
        if (!next.stamp.length) next.stamp = res.stamp; // it is the same key: what was read on its head before still holds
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
    this.tell({ type: 'stage', name: 'others' });
    const worth = ({ decodes: [d], edges }: PipelineResult, q: number) => (d ? d.util + OTHER_FIT * d.fit - OTHER_BLUR * Math.max(blurred(edges.blur), 0) + OTHER_LIKE * q : -Infinity);
    const places = await this.more<Place[]>({ type: 'places', photo: res.photo }) ?? [];
    const here = places.find((p) => p.pts.join() === res.landmarks.join()) ?? places[0];
    let best = res, score = here ? worth(res, here.q) + OTHER_LEAD : Infinity;
    for (const { pts, q } of places.filter((p) => p !== here)) {
      const next = await this.more<Reread | null>({ type: 'place', photo: res.photo, pts, wantTail: wantTail(family) });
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
      request.reject(new DecoderError(message, 'stopped'));
    }
    w.terminate();
    if (this.pool[i] === w) delete this.pool[i];
  }

  /** One request to a worker of the pool; if the worker dies over it, once more to its successor. */
  private async request(w: number, payload: Omit<DecodeRequest, 'id'>): Promise<DecodeReply> {
    try {
      return await this.requestOnce(w, payload);
    } catch (e) {
      if (failureOf(e) !== 'stopped') throw e;
      return this.requestOnce(w, payload);
    }
  }

  private requestOnce(w: number, payload: Omit<DecodeRequest, 'id'>): Promise<DecodeReply> {
    const id = this.nextId++;
    const worker = this.poolWorker(w);
    return new Promise<DecodeReply>((resolve, reject) => {
      const wait = patience(SILENCE, () => this.failWorker(w, worker, 'The matching worker stopped responding.'));
      const done = <T>(f: (v: T) => void) => (v: T) => { wait.stop(); f(v); };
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
    const tick = () => { done++; this.tell({ type: 'matchProgress', p: Math.min(1, done / total) }); };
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
