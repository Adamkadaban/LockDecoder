import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';
import { samePhoto } from '../src/lib/samePhoto.ts';

async function loadClient(t) {
  const cacheDir = await mkdtemp(join(tmpdir(), 'reliability-vite-'));
  const server = await createServer({ configFile: false, cacheDir, optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, hmr: false, watch: null } });
  t.after(async () => { await server.close(); await rm(cacheDir, { recursive: true }); });
  return server.ssrLoadModule('/src/lib/client.ts');
}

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
        else if (response === 'crash') this.onerror({ message: 'worker stopped' });
        else this.onmessage({ data: response === 'error' ? { id, error: 'failed to match' } : { id, decodes: [] } });
      });
    }
    terminate() {}
  }
  stubGlobals(t, { Worker: TestWorker, location: new URL('http://localhost/') });
  const client = new Decoder();
  await client.ready;
  const match = () => client.redecode(new Float64Array(), new Float64Array(), 'fixture');
  await assert.rejects(match(), /failed to match/);
  response = 'crash';
  await assert.rejects(match(), /worker stopped/);
  response = 'empty';
  assert.deepEqual(await match(), []);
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
          this.onmessage({ data: { type: 'result', id: msg.id, result: { pxPerBh: 0, decodes: [], timings: {}, backend: 'wasm' } } });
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
