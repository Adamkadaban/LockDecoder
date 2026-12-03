// Checks the WebAssembly decoder core against the JavaScript one on exported cases.
// usage: node scripts/wasm_check.mjs IN.json   (IN from train/export_parity.py)
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'vite';

const dir = await mkdtemp(join(tmpdir(), 'wasmcheck-'));
const server = await createServer({ configFile: false, cacheDir: join(dir, 'vite'), optimizeDeps: { noDiscovery: true },
  server: { middlewareMode: true, hmr: false, watch: null } });
try {
  process.argv = [process.argv[0], 'wasm_check.ts', process.argv[2]];
  await server.ssrLoadModule('/scripts/wasm_check.ts');
} finally {
  await server.close();
  await rm(dir, { recursive: true });
}
