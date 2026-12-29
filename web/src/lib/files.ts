// The app's large files, the networks and ONNX Runtime, kept on the device. scripts/sync-assets.mjs cuts them into pieces named
// after their content, and every piece is stored as soon as it has arrived. A download that is cut off, as happens when a phone
// locks or changes networks, goes on where it stopped, and later visits download nothing.
import MANIFEST from './files.json';

/** How long the pieces are, and for each file the name of its pieces, its length, what the site sends of it (compressed) and its hash. */
export interface Manifest { piece: number; files: Record<string, { id: string; bytes: number; sent: number; sha256: string }> }
const STORE = 'lockdecoder-files';
const AT_ONCE = 4;
/** Pauses before another attempt at a piece (ms). Attempts that fail while the page is hidden or offline are not counted. */
const PAUSES = [1000, 2000, 4000, 8000, 15_000];
/** A connection that brings nothing for this long (ms) is given up. */
const STALL = 20_000;

/** Bytes there and in all (as sent), whether any have to be downloaded, and whether the download waits for a connection. */
export interface Progress { done: number; total: number; downloading: boolean; waiting: boolean }

/** A download that will not finish by itself. `gone`: the site no longer has this version's files. */
export class DownloadError extends Error {
  gone: boolean;
  constructor(gone = false) { super(gone ? 'The files of this version are gone.' : 'The download stopped.'); this.gone = gone; }
}

// The page tells when it is hidden; a pause ends as soon as it is back, or the connection.
let visible = true;
const pausing = new Set<() => void>();
const wake = () => pausing.forEach((end) => end());
const away = () => !visible || navigator.onLine === false;
export function setVisible(on: boolean): void { visible = on; if (on) wake(); }
if (typeof addEventListener === 'function') addEventListener('online', wake);
const pause = (ms: number) => new Promise<void>((resolve) => {
  const end = () => { clearTimeout(timer); pausing.delete(end); resolve(); }, timer = setTimeout(end, ms);
  pausing.add(end);
});

const hex = (b: ArrayBuffer) => [...new Uint8Array(b)].map((v) => v.toString(16).padStart(2, '0')).join('');

export class Files {
  private done = 0;
  private total = 0;
  private downloading = false;
  private waiting = false;
  private told = 0;
  private free = AT_ONCE;
  private queue: (() => void)[] = [];
  private store: Promise<Cache | null>;
  private base: string;
  private onProgress: (p: Progress) => void;
  private list: Manifest;

  constructor(base: string, onProgress: (p: Progress) => void = () => {}, list: Manifest = MANIFEST) {
    this.base = base;
    this.onProgress = onProgress;
    this.list = list;
    // Without a store (some private windows) the browser's own cache has to do.
    this.store = typeof caches === 'undefined' ? Promise.resolve(null) : caches.open(STORE).catch(() => null);
  }

  /** The files that progress is about. */
  expect(names: string[]): void { this.total = names.reduce((s, n) => s + (this.list.files[n]?.sent ?? 0), 0); }

  async get(name: string): Promise<Uint8Array<ArrayBuffer>> {
    const f = this.list.files[name], PIECE = this.list.piece;
    if (!f) throw new Error(`This build lacks ${name}.`);
    const advance = (bytes: number) => this.advance((bytes * f.sent) / f.bytes);
    for (let again = false; ; again = true) {
      const out = new Uint8Array(f.bytes), pieces = Array.from({ length: Math.ceil(f.bytes / PIECE) }, (_, i) => i);
      let fetched = false;
      await Promise.all(pieces.map(async (i) => {
        const at = i * PIECE, size = Math.min(PIECE, f.bytes - at), url = this.url(f.id, i), kept = await this.stored(url, size);
        if (kept) advance(size);
        else fetched = this.downloading = true;
        out.set(kept ?? await this.turn(() => this.fetchPiece(url, size, advance)), at);
      }));
      if (!fetched || !globalThis.crypto?.subtle || hex(await crypto.subtle.digest('SHA-256', out)) === f.sha256) return out;
      const store = await this.store; // damaged on the way: once more from the start
      await Promise.all(pieces.map((i) => store?.delete(this.url(f.id, i))));
      if (again) throw new DownloadError();
      advance(-f.bytes);
    }
  }

  /** Drop what earlier versions of the app stored. */
  async tidy(): Promise<void> {
    const store = await this.store, now = Object.values(this.list.files).map((f) => this.url(f.id, 0).slice(0, -5));
    for (const { url } of (await store?.keys()) ?? []) if (!now.some((u) => url.startsWith(u))) await store!.delete(url);
  }

  private url(id: string, i: number): string { return `${this.base}parts/${id}-${i}.bin`; }

  private async stored(url: string, size: number): Promise<Uint8Array | null> {
    try {
      const data = await (await (await this.store)?.match(url))?.arrayBuffer();
      return data?.byteLength === size ? new Uint8Array(data) : null;
    } catch { return null; }
  }

  private async turn<T>(work: () => Promise<T>): Promise<T> {
    if (this.free > 0) this.free--;
    else await new Promise<void>((r) => this.queue.push(r));
    try { return await work(); } finally {
      const next = this.queue.shift();
      if (next) next(); else this.free++;
    }
  }

  private async fetchPiece(url: string, size: number, advance: (bytes: number) => void): Promise<Uint8Array> {
    for (let failed = 0; ;) {
      const wasAway = away();
      try {
        const data = await this.load(url, size, advance), store = await this.store;
        this.waiting = false;
        await store?.put(url, new Response(data)).catch(() => {}); // a full disk only means another download next time
        return data;
      } catch (e) {
        if (e instanceof DownloadError) throw e;
        this.waiting = true;
        this.tell(true);
        if (wasAway || away()) await pause(PAUSES[PAUSES.length - 1]);
        else if (failed === PAUSES.length) throw new DownloadError();
        else await pause(PAUSES[failed++]);
      }
    }
  }

  private async load(url: string, size: number, advance: (bytes: number) => void): Promise<Uint8Array<ArrayBuffer>> {
    const stop = new AbortController(), out = new Uint8Array(size);
    let got = 0, timer = setTimeout(() => stop.abort(), STALL);
    try {
      const res = await fetch(url, { signal: stop.signal, cache: (await this.store) ? 'no-store' : 'default' });
      if (res.status === 404) throw new DownloadError(true);
      if (!res.ok || !res.body) throw new Error(`The server answered ${res.status}.`);
      const from = res.body.getReader();
      for (;;) {
        const { done, value } = await from.read();
        if (done) break;
        clearTimeout(timer);
        timer = setTimeout(() => stop.abort(), STALL);
        out.set(value, got);
        got += value.length;
        this.waiting = false;
        advance(value.length);
      }
      if (got !== size) throw new Error('The connection ended early.');
      return out;
    } catch (e) {
      advance(-got);
      throw e;
    } finally {
      clearTimeout(timer);
    }
  }

  private advance(bytes: number): void { this.done += bytes; this.tell(); }

  /** Report progress, at most ten times a second. */
  private tell(now = false): void {
    const t = performance.now();
    const done = this.done > this.total - 1 ? this.total : this.done; // the shares of the pieces add up to about the total
    if (!now && t - this.told < 100 && done < this.total) return;
    this.told = t;
    this.onProgress({ done, total: this.total, downloading: this.downloading, waiting: this.waiting });
  }
}
