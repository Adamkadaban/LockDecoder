// Copies the spec catalog into src/lib, and the single ONNX Runtime WebAssembly build used by
// onnxruntime-web/webgpu (asyncify) into public/ort. The runtime loads it from there rather than
// from the bundle, so its thread workers start from the runtime's own module.
import { copyFileSync, mkdirSync } from 'node:fs';

const dist = 'node_modules/onnxruntime-web/dist';
mkdirSync('public/ort', { recursive: true });
for (const f of ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']) {
  copyFileSync(`${dist}/${f}`, `public/ort/${f}`);
}
copyFileSync('../engine/catalog.json', 'src/lib/catalog.json');
// GitHub Pages cannot send the cross-origin isolation headers threaded WASM needs; this service
// worker adds them (it does nothing where the server already sends them, as the dev server does).
copyFileSync('node_modules/coi-serviceworker/coi-serviceworker.min.js', 'public/coi-serviceworker.min.js');
console.log('synced ORT runtime, catalog and isolation service worker');
