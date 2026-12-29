# LockDecoder web app

A static Svelte 5 app that runs the whole pipeline in the browser: nothing is uploaded. Built with Vite; inference with ONNX Runtime Web, on the GPU (WebGPU) or the CPU (WASM), whichever is faster on the device.

```bash
npm install
npm run dev        # http://localhost:5173 (also runs `npm run sync`)
npm run build      # static site in dist/
npx vite preview --port 5180
```

The models are not in git. Put `locator.onnx`, `reader.onnx`, `ruler.onnx` and `keytype.onnx` in `models/`, either from the GitHub release or with `train/export_onnx.py --int8` and `train/keytype.py export --int8` (`keytype.onnx`). The optional stamped-code reader uses PaddleOCR's PP-OCRv4 detector and recogniser (Apache-2.0), the files RapidOCR ships: shrink `ch_PP-OCRv4_det_infer.onnx` and `ch_PP-OCRv4_rec_infer.onnx` from the `rapidocr_onnxruntime` package with `train/export_onnx.py --int8 --shrink` to `models/stamp_det.onnx` and `stamp_rec.onnx`. Without them the app decodes from the cuts alone. `npm run sync` (run automatically before `dev` and `build`) copies `engine/catalog.json` into `src/lib/`, the ONNX Runtime module into `public/ort/`, and cuts the networks and the runtime's WebAssembly into pieces of 1 MB in `public/parts/`, listed in `src/lib/files.json`.

The app is published at https://key.hackback.zip by `.github/workflows/pages.yml`, which builds `web/` on pushes to `main` with the models from the release named in `MODELS_RELEASE`, checked against its `SHA256SUMS`. GitHub Pages cannot send the cross-origin isolation headers, so `index.html` loads `coi-serviceworker` (copied into `public/` by `npm run sync`), which adds them from a service worker. The first visit reloads once; after that the WASM fallback runs multi-threaded.

Camera capture and WebGPU need a secure context, so a phone must reach the app over HTTPS (or `localhost`). The dev and preview servers send the cross-origin isolation headers ONNX Runtime needs for threaded WASM.

## How it is put together

- `src/lib/files.ts`: fetches the pieces, four at a time, and keeps each in Cache Storage as soon as it has arrived. A download that is cut off goes on where it stopped, and later visits download nothing, whereas the browser's own cache holds files of this size only sometimes and GitHub Pages lets it keep them for ten minutes. Pieces are named after their content, so a new version fetches only what changed. An attempt that fails while the page is hidden or offline does not count: phones cut the connections of pages in the background.
- `src/lib/infer.worker.ts`: locator, crop, reader passes and edge tracing in a worker. If the landmarks found in the whole photo do not look like one blade, parts of it are searched, upright and turned, for up to 12 seconds. The reader runs on an initial crop, on two re-centred crops, and finally at about 99 source pixels per blade height. A two-face reader's second channel gives the far-face offset, used for tilt. The ruler network runs on the final crop, and on the one that follows a long blade to its tip, and the network that names the key type on a view of its head and one of its blade. If the reading puts the key somewhere else than the crop did, `client.ts` asks for one more read from there, and if it is doubtful, for reads of other places in the photo that look like a blade.
- `src/lib/ruler.ts`: turns the ruler network's votes into the place of every point of the traced edge on the key, a port of `train/calib.py`.
- `src/lib/stamp.ts`: reads the head. Many factory and precut keys carry their bitting stamped there, and many the maker's name; text is detected and read on the head crop in four orientations, and digit strings of 4 to 7 digits and the makers' names (`namesIn`, a letter or two may be misread) are kept. A name is evidence for its maker's types (`nameEvidence` in `rank.ts`). The digits are evidence for the codes they agree with (`stampEvidence`), weighed against the traced edge: a whole code counts for much, one with a digit misread or missing for some, and digits of another key change nothing. If several types fit a stamp the likeliest one is shown.
- `src/lib/geometry.ts`, `image.ts`: the canonical blade frame, affine crops (kept perpendicular to the blade back) and resampling from the full-resolution photo.
- `src/lib/decode.ts`, `dp.ts`, `rank.ts`: the decoder, a port of `train/decode.py`, `train/dpdecode.py` and `train/rank.py`, including the exact search, the choice between codes and key types, tilt per key type and confidence tiers. The edge is read as it was traced and as the ruler lays it out, and `together` takes the mean of both.
- `src/lib/client.ts`, `decode.worker.ts`: a pool of up to six decode workers. Every type gets a coarse fit in both layouts of the edge; in each, the four that fit best and the three most common ones get the full search. A worker keeps the coarse fits it ran and reuses one if that type's full search lands on it too. The exact search for one alignment and the misfit of a code's shape run in WebAssembly with SIMD (`wasm/dpcore.c`, loaded by `core.ts`). `npm run build:wasm` rebuilds `src/lib/dpcore.wasm.ts` from it with clang and wasm-ld, and `node scripts/wasm_check.mjs CASES.json` checks that it gives the same results as the TypeScript. Matching starts as soon as the edges are traced, while the stamped-code reader runs. Workers report progress for step 5.
- `src/App.svelte`, `PhotoView.svelte`, `GaugeStrip.svelte`, `KeyDrawing.svelte`: the interface (result, evidence photo, cut gauge, and the spec drawing on the landing page). BEST keys are read from a second crop further along the blade, and drawn on it.

## Things that had to be right

- **Decoder parity.** `scripts/parity_check.mjs` reads photos exported by `train/export_parity.py` and must match Python on the automatic reading, the type-given reading, the runner-up, the confidence tier, the probability and the cuts' positions and margins.
- **fp16 storage, fp32 arithmetic.** `export_onnx.py --fp16` stores weights in fp16 and casts them back in the graph. Full fp16 inference on WebGPU drifted enough to flip borderline cuts. `--int8` stores them in half the space again, also with fp32 arithmetic.
- **One ONNX Runtime WASM build.** `vite.config.ts` resolves `onnxruntime-web-use-extern-wasm` so the runtime loads `public/ort/` instead of bundling a second copy, and keeps Vite's default client conditions so Svelte's browser build is used (an earlier config picked its server build).
- **One ONNX Runtime call at a time.** A session create or run that starts before the previous one returns corrupts the runtime's WASM stack: on WebGPU the run fails or the worker dies with "memory access out of bounds". The stamped-code reader loads and warms up after the decoder is ready, while a photo may already be reading, so `src/lib/ortQueue.ts` queues every create and run. A read that still fails on the GPU is read again on the CPU (`client.ts`), which the rest of the visit then uses.
- **Workers** use ES module format.
- **Phones stop what is not in view.** When the phone locks or another app is opened, Chrome moves the page to the slow cores and later stops it. The screen is kept on while the app loads or reads (`awake.ts`), a worker counts as dead only after a minute without a word in which the page was in view, and one that died is replaced and asked again before anything is reported. What is reported says what happened and can be tried again with the same photo.
- **The faster of GPU and CPU.** WebGPU is not always faster: on a Pixel 10 Pro XL (PowerVR GPU) the networks take about twice as long on the GPU. On the first visit the reader runs on the GPU and, unless that takes less than 0.6 s, on the CPU too, and the page remembers which was faster (`onFaster` in `infer.worker.ts`).
- **Inner loops in WebAssembly.** Chrome can run without its JavaScript optimizer ("JavaScript optimization & security" in the site settings), and plain loops then take about ten times as long. So everything that takes long in the decoder is in `wasm/dpcore.c`. `wasmGain` in `rank.ts` tells such browsers by how much faster WebAssembly is, and the page then says why it is slow.

## Scripts

- `scripts/smoke.mjs URL PHOTO [OUT]`: headless Playwright run, prints the decoded code and screenshots each state.
- `scripts/shots.mjs`: screenshots of every state at desktop and phone width, for design review (`OUT=dir`).
- `scripts/parity_check.mjs CASES.json`: the browser decoder (through `parity.ts`) on exported cases, compared with Python.
- `scripts/e2e.mjs URL PHOTO...`: headless run of photos through the built app; prints the key type, code and confidence line.
- `scripts/reliability.test.mjs`: `node --test` checks of duplicate-photo detection, stamped codes, decoder-worker failures and the CPU retry after a GPU fault.

Add `?debug` to the URL to show, under a result, the inference backend, whether WASM is threaded, the core count and the time of each step. `?wasm` runs the models on the CPU even where WebGPU is available; `?debug&wasm` times that. It also shows whether the browser's JavaScript optimizer is on, and in brackets how much faster WebAssembly is. `scripts/phone.mjs` runs photos on an adb-connected Android phone, or in a desktop browser made to behave like one, and prints that line for each, with `--cold` as on a first visit and with `--profile` where the time goes.
