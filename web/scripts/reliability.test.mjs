import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';
import { samePhoto } from '../src/lib/samePhoto.ts';

async function load(t, module) {
  const cacheDir = await mkdtemp(join(tmpdir(), 'reliability-vite-'));
  const server = await createServer({ configFile: false, cacheDir, optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, hmr: false, watch: null } });
  t.after(async () => { await server.close(); await rm(cacheDir, { recursive: true }); });
  return server.ssrLoadModule(module);
}
const loadClient = (t) => load(t, '/src/lib/client.ts');

function stubGlobals(t, values) {
  const saved = Object.keys(values).map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]);
  t.after(() => {
    for (const [key, desc] of saved) {
      if (desc) Object.defineProperty(globalThis, key, desc);
      else delete globalThis[key];
    }
  });
  Object.assign(globalThis, values);
}

test('duplicate detection checks content, including the end of a large file', async () => {
  const prefix = new Uint8Array(300_000);
  const photo = new File([prefix, 'a'], 'first.jpg');
  assert.equal(await samePhoto(photo, new File([prefix, 'a'], 'renamed.jpg')), true);
  assert.equal(await samePhoto(photo, new File([prefix, 'b'], 'first.jpg')), false);
});

test('a failed matching worker is not an empty match and a new request can recover', async (t) => {
  const { Decoder } = await loadClient(t);
  let response = 'error';
  class TestWorker {
    postMessage({ id, type }) {
      queueMicrotask(() => {
        if (type === 'init') this.onmessage({ data: { type: 'ready', backend: 'test' } });
        else if (type === 'others') this.onmessage({ data: { type: 'result', id, result: [] } });
        else if (response === 'crash') this.onerror({ message: 'worker stopped' });
        else this.onmessage({ data: response === 'error' ? { id, error: 'failed to match' } : { id, decode: null } });
      });
    }
    terminate() {}
  }
  stubGlobals(t, { Worker: TestWorker, location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const match = () => client.redecode({ edges: {}, stamp: [] }, 'fixture');
  await assert.rejects(match(), /failed to match/);
  response = 'crash';
  await assert.rejects(match(), /worker stopped/);
  response = 'empty';
  assert.deepEqual((await match()).decodes, []);
});

/** A worker whose readings of each key type are given. */
function matchWorker(read) {
  const at = { share: 1, shift: 0, scale: 1, dx: 0, sx: 1, line: [0, 0] };
  return class {
    postMessage({ id, type, family, rough, stamp }) {
      queueMicrotask(() => {
        if (type === 'init') return this.onmessage({ data: { type: 'ready', backend: 'test' } });
        const r = read[family], stamped = !!stamp?.includes(r.codes.join(''));
        this.onmessage({ data: rough ? { id, err: r.err } : { id, decode: { ...at, ...r, family, stamped } } });
      });
    }
    terminate() {}
  };
}

test('a stamp read in part supports the reading; a whole one picks the likeliest type it fits', async (t) => {
  const { Decoder } = await loadClient(t);
  const read = { SC4: { codes: [8, 1, 8, 1, 8, 1], util: 3, err: 0.006 }, LW4: { codes: [8, 1, 8, 1, 8], util: -1, err: 0.004 }, LW5: { codes: [8, 1, 8, 1, 8, 1], util: 0, err: 0.004 } };
  stubGlobals(t, { Worker: matchWorker(read), location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const best = async (...digits) => (await client.redecode({ edges: {}, stamp: digits.map((d) => ({ digits: d })) }, Object.keys(read))).decodes[0];
  assert.equal((await best('81818')).family, 'SC4');
  const whole = await best('81818', '818181');
  assert.equal(whole.family, 'SC4');
  assert.equal(whole.stamped, true);
});

test('a look-alike of commoner types is read only when picked or when a stamped code fits it', async (t) => {
  const { Decoder } = await loadClient(t);
  const read = { Y1: { codes: [1, 2, 3, 4, 5], util: -3, err: 0.01 }, LSA5: { codes: [9, 0, 2, 0, 4], util: -2, err: 0.001 } };
  stubGlobals(t, { Worker: matchWorker(read), location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const type = async (family, ...stamp) => (await client.redecode({ edges: {}, stamp: stamp.map((digits) => ({ digits })) }, family)).decodes[0].family;
  assert.equal(await type(['Y1', 'LSA5']), 'Y1');
  assert.equal(await type('LSA5'), 'LSA5');
  assert.equal(await type(['Y1', 'LSA5'], '90204'), 'LSA5');
});

test('perspective along the blade does not hide the sixth cut of a longer key', async (t) => {
  const { decodeType, familyById } = await load(t, '/src/lib/decode.ts');
  const { XS } = await load(t, '/src/lib/geometry.ts');
  // A Schlage key in blade heights, its tip farther (k > 0) or nearer than its head.
  const edge = (code, length, k) => {
    const top = XS.map((X) => {
      const x = X / (1 - k * X);
      if (x > length) return NaN;
      const cuts = code.map((c, i) => (0.335 - 0.015 * c) / 0.343 + Math.max(0, Math.abs(x - (0.231 + 0.156 * i) / 0.343) - 0.045) * 0.839);
      return Math.min(x < 0 ? 1.22 : 1, x < 0 ? 9 : Math.min(...cuts), 0.42 + 1.2 * (length - x)) / (1 + k * x);
    });
    return { top, bot: top.map((v) => 0 * v), pxPerBh: 90, head: [0.02, 0.94, 0.02, 0.02], front: true };
  };
  const read = (...key) => {
    const [d] = ['SC1', 'SC4'].map((id) => decodeType(familyById(id), edge(...key))).sort((a, b) => b.util - a.util);
    return `${d.family} ${d.codes.join('')}`;
  };
  assert.equal(read([2, 5, 1, 6, 4, 1], 3.45, 0.03), 'SC4 251641');
  assert.equal(read([2, 5, 1, 6, 4], 3.06, -0.03), 'SC1 25164');
});

test('a second reading is offered only if it is at least half as likely as the first', async (t) => {
  const { altLimits } = await load(t, '/src/lib/decode.ts');
  const read = (share, altShare) => altLimits([{ share, altShare, altCodes: [1], util: 0 }]);
  assert.equal(read(0.6, 0.35), true);
  assert.equal(read(0.7, 0.3), false);
});

test('a doubtful reading gives way to a clearly better one elsewhere in the photo', async (t) => {
  const { Decoder } = await loadClient(t);
  const at = { share: 1, shift: 0, scale: 1, dx: 0, sx: 1, line: [0, 0], codes: [1, 2, 3, 4, 5] };
  const util = { hole: { SC1: -14, KW1: -14 }, neck: { SC1: -12, KW1: -12 }, key: { SC1: -3, KW1: -20 } };
  let searched = 0;
  class PlaceWorker {
    postMessage({ id, type, family, rough, edges, pts }) {
      queueMicrotask(() => {
        if (type === 'init') this.onmessage({ data: { type: 'ready', backend: 'test' } });
        else if (type === 'others') { searched++; this.onmessage({ data: { type: 'result', id, result: ['neck', 'key'] } }); }
        else if (type === 'place') this.onmessage({ data: { type: 'result', id, result: { edges: { place: pts }, stamp: [] } } });
        else this.onmessage({ data: rough ? { id, err: 0.01 } : { id, decode: { ...at, family, util: util[edges.place][family] } } });
      });
    }
    terminate() {}
  }
  stubGlobals(t, { Worker: PlaceWorker, location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const read = (place) => client.redecode({ edges: { place }, stamp: [] }, ['SC1', 'KW1']);
  assert.equal((await read('hole')).edges.place, 'key');
  assert.equal((await read('key')).edges.place, 'key');
  assert.equal(searched, 1);
  util.key.SC1 = -13;
  assert.equal((await read('hole')).edges.place, 'hole');
});

test('a read that crashes on the GPU is read again on the CPU, which later photos use', { timeout: 20_000 }, async (t) => {
  const { Decoder } = await loadClient(t);
  const workers = [];
  let cpuFails = false;
  class InferWorker {
    constructor() { workers.push(this); }
    postMessage(msg) {
      queueMicrotask(() => {
        if (msg.type === 'init') {
          this.backend = msg.forceWasm ? 'wasm' : 'webgpu';
          this.onmessage({ data: { type: 'ready', backend: this.backend } });
        } else if (this.backend === 'webgpu') {
          this.onmessage({ data: { type: 'fatal', message: 'memory access out of bounds', backend: 'webgpu' } });
        } else if (cpuFails) {
          this.onmessage({ data: { type: 'error', id: msg.id, message: 'out of memory', backend: 'wasm' } });
        } else {
          this.onmessage({ data: { type: 'result', id: msg.id, result: { found: false, decodes: [], timings: {}, backend: 'wasm' } } });
        }
      });
    }
    terminate() { this.terminated = true; }
  }
  stubGlobals(t, { Worker: InferWorker, location: new URL('http://localhost/'), createImageBitmap: async () => ({}) });
  const client = new Decoder();
  assert.equal(await client.ready, 'webgpu');
  const photo = new Blob(['photo']);
  assert.equal((await client.run(photo)).backend, 'wasm');
  assert.equal(workers.length, 2);
  assert.ok(workers[0].terminated);
  assert.equal((await client.run(photo)).backend, 'wasm');
  cpuFails = true;
  await assert.rejects(client.run(photo), /out of memory/);
  assert.equal(workers.length, 2);
});
