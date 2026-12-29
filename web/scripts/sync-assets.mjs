// Copies the spec catalog into src/lib and the module of the ONNX Runtime build used by onnxruntime-web/webgpu (asyncify) into
// public/ort. The runtime loads it from there rather than from the bundle, so its thread workers start from the runtime's own
// module. The networks (models/) and the runtime's WebAssembly are cut into pieces in public/parts, listed in src/lib/files.json,
// so that the app can keep whatever has arrived of them (src/lib/files.ts). The license and the third-party notices go to
// public/licenses, so the site carries them with the fonts, runtime and models it serves.
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';

const dist = 'node_modules/onnxruntime-web/dist';
const ort = 'ort-wasm-simd-threaded.asyncify';
mkdirSync('public/ort', { recursive: true });
copyFileSync(`${dist}/${ort}.mjs`, `public/ort/${ort}.mjs`);

const PIECE = 1_000_000, LIST = 'src/lib/files.json';
const files = {}, last = existsSync(LIST) ? JSON.parse(readFileSync(LIST, 'utf8')) : {};
mkdirSync('public/parts', { recursive: true });
for (const [name, path] of [['ort', `${dist}/${ort}.wasm`], ...['locator', 'reader', 'ruler', 'keytype', 'stamp_det', 'stamp_rec'].map((n) => [n, `models/${n}.onnx`])]) {
  if (!existsSync(path)) { console.warn(`${path} is missing: the app will not run without it (see README.md)`); continue; }
  const data = readFileSync(path), sha256 = createHash('sha256').update(data).digest('hex'), id = `${name}-${sha256.slice(0, 10)}`;
  const pieces = Array.from({ length: Math.ceil(data.length / PIECE) }, (_, i) => [`public/parts/${id}-${i}.bin`, data.subarray(i * PIECE, (i + 1) * PIECE)]);
  if (last.piece === PIECE && last.files?.[name]?.id === id && pieces.every(([p]) => existsSync(p))) { files[name] = last.files[name]; continue; }
  for (const [p, d] of pieces) writeFileSync(p, d);
  // `sent`: bytes over the network, as the site compresses what it sends.
  files[name] = { id, bytes: data.length, sent: pieces.reduce((s, [, d]) => s + gzipSync(d).length, 0), sha256 };
}
const now = new Set(Object.values(files).map((f) => f.id));
for (const f of readdirSync('public/parts')) if (!now.has(f.slice(0, f.lastIndexOf('-')))) rmSync(`public/parts/${f}`);
writeFileSync(LIST, `${JSON.stringify({ piece: PIECE, files }, null, 1)}\n`);
copyFileSync('../engine/catalog.json', 'src/lib/catalog.json');
// GitHub Pages cannot send the cross-origin isolation headers threaded WASM needs; this service
// worker adds them (it does nothing where the server already sends them, as the dev server does).
copyFileSync('node_modules/coi-serviceworker/coi-serviceworker.min.js', 'public/coi-serviceworker.min.js');
mkdirSync('public/licenses', { recursive: true });
copyFileSync('../LICENSE', 'public/licenses/LICENSE.txt');
for (const f of readdirSync('../licenses')) copyFileSync(`../licenses/${f}`, `public/licenses/${f}`);
const notices = readFileSync('../THIRD_PARTY_NOTICES.md', 'utf8').replaceAll('](licenses/', '](').replaceAll('](LICENSE)', '](LICENSE.txt)');
writeFileSync('public/licenses/THIRD_PARTY_NOTICES.md', notices);
console.log('synced ORT runtime, catalog, isolation service worker and licenses');
