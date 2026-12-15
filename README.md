# LockDecoder

Photograph a house key and read its key type and bitting code. Everything runs locally in the browser; photos are never uploaded.

**Try it:** [key.hackback.zip](https://key.hackback.zip)

![LockDecoder decoded result](docs/preview-result.png)

![LockDecoder cut gauge](docs/preview-gauge.png)

## How it works

1. **Locate** the blade landmarks (shoulder, back, tip) with a ConvNeXt-Tiny detector, zooming in for a second pass on small keys.
2. **Straighten** the blade from the original full-resolution photo into a canonical strip perpendicular to the blade back.
3. **Trace** both the near-face and far-face blade outlines with a distilled U-Net (`32 MB`), using the far-face offset to estimate and correct long-axis tilt.
4. **Decode** the cut profile against `engine/catalog.json` via an exact Viterbi dynamic program (compiled to WebAssembly SIMD, running across up to 6 web workers), with optional on-device OCR for bow-stamped codes and optional second-side verification.

## Supported keys

19 single-sided pin tumbler types defined in [`engine/catalog.json`](engine/catalog.json):

- **Verified (10):** Schlage SC1/SC4, Kwikset KW1/KW10, Sargent 5/6-pin, Weiser 5/6-pin, Arrow 6-pin, BEST SFIC A2 7-pin.
- **Provisional (9):** Yale 5/6-pin, Master M1, American 5/6-pin, Corbin Russwin System 70, Kwikset pre-1992, Lockwood LW4/LW5.

Automotive double-sided and laser/track keys are not supported.

## Accuracy

Exact whole-key accuracy (every cut right). KeyNet, the first web test set and Keyharvest use `locator kh1` + `reader kh1`. The render and second web collection scores are from `locator v7` + `reader s3b`. Full per-type tables are in [`results/`](results/).

| Dataset | Samples | Automatic | Type given |
|---|---:|---:|---:|
| KeyNet (real Schlage SC1, 512 px, both faces) | 368 | 99.5% | 99.5% |
| Held-out clear renders (17 types, unseen lighting) | 1,686 | 98.5% | 99.5% |
| Held-out handheld renders (17 types, up to 15° tilt) | 1,689 | 97.0% | 98.9% |
| Held-out tilted renders (17 types, 0–30° tilt) | 1,700 | 84.7% | 92.0% |
| Held-out hard renders (tweezers, touching keys, printed finishes) | 400 | 81.8% | 88.0% |
| American Lock renders (5- and 6-pin, long necks) | 200 | 97.5% | 97.5% |
| Public web photos, test split (`data/real_web`) | 34 | 41.2% | 58.8% |
| Keyharvest test records from sources the models never saw (`data/keyharvest`) | 20 | 5.0% | 15.0% |
| Public web photos, second collection (`data/real_web2`, mostly American Lock 1100) | 24 | 12.5% | 20.8% |

The 17-type benchmarks leave out American Lock, whose held-out renders were made before its blade height was corrected. The web test photos influenced decoder, catalog and model choices ([RESEARCH.md sections 23, 24 and 26](RESEARCH.md)).

Keyharvest scores count only test records whose video, post or listing never appeared in the kh1 training pools; the earlier 36-record figure (16.7% and 33.3%) included photos from the same sources and is not an independent estimate. On those 20 records the previous `v7` + `s3b` pair scores 10.0% and 15.0% ([RESEARCH.md sections 28 and 29](RESEARCH.md)).

Real-photo coverage outside Schlage SC1 is still limited; 13 catalog types are currently evaluated on synthetic renders only.

## Run locally

```bash
gh release download v1.2.0 --pattern '*.onnx' --dir web/public/models
cd web
npm install
npm run dev
```

## Documentation

- [`docs/HISTORY.md`](docs/HISTORY.md): how LockDecoder was developed, what worked, and what didn't
- [`docs/TRAINING.md`](docs/TRAINING.md): synthetic rendering, dataset recipes, and model training commands
- [`CONTRIBUTING.md`](CONTRIBUTING.md): codebase layout, adding a key type, training, and browser parity
- [`web/README.md`](web/README.md): web app internals, WASM SIMD build, and test scripts
- [`RESEARCH.md`](RESEARCH.md): detailed experiment logs and design notes

## Limits

- Single-sided pin tumbler keys in `engine/catalog.json` only.
- Heavy tilt (over ~18°), harsh glare, and fingers covering the blade back hurt accuracy.
- Decode only keys you own or are authorized to copy.
