// Copies the spec catalog into src/lib, and the single ONNX Runtime WebAssembly build used by
// onnxruntime-web/webgpu (asyncify) into public/ort. The runtime loads it from there rather than
// from the bundle, so its thread workers start from the runtime's own module. The license and the
// third-party notices go to public/licenses, so the site carries them with the fonts, runtime and
// models it serves.
import { copyFileSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';

const dist = 'node_modules/onnxruntime-web/dist';
mkdirSync('public/ort', { recursive: true });
for (const f of ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']) {
  copyFileSync(`${dist}/${f}`, `public/ort/${f}`);
}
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
