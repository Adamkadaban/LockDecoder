import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';
import { samePhoto } from '../src/lib/samePhoto.ts';

test('duplicate detection checks content, including the end of a large file', async () => {
  const prefix = new Uint8Array(300_000);
  const photo = new File([prefix, 'a'], 'first.jpg');
  assert.equal(await samePhoto(photo, new File([prefix, 'a'], 'renamed.jpg')), true);
  assert.equal(await samePhoto(photo, new File([prefix, 'b'], 'first.jpg')), false);
});

test('a failed matching worker is not an empty match and a new request can recover', async (t) => {
  const cacheDir = await mkdtemp(join(tmpdir(), 'reliability-vite-'));
  const server = await createServer({ configFile: false, cacheDir, optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, hmr: false, watch: null } });
  t.after(async () => { await server.close(); await rm(cacheDir, { recursive: true }); });
  const { Decoder } = await server.ssrLoadModule('/src/lib/client.ts');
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
  const globals = ['Worker', 'location'].map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]);
  t.after(() => {
    for (const [key, desc] of globals) {
      if (desc) Object.defineProperty(globalThis, key, desc);
      else delete globalThis[key];
    }
  });
  globalThis.Worker = TestWorker;
  globalThis.location = new URL('http://localhost/');
  const client = new Decoder();
  await client.ready;
  const match = () => client.redecode(new Float64Array(), new Float64Array(), 'fixture');
  await assert.rejects(match(), /failed to match/);
  response = 'crash';
  await assert.rejects(match(), /worker stopped/);
  response = 'empty';
  assert.deepEqual(await match(), []);
});
