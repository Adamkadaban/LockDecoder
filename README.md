# LockDecoder

Photograph a house key and read its key type and bitting code. Everything runs locally in the browser; photos are never uploaded.

**Try it:** [key.hackback.zip](https://key.hackback.zip)

![LockDecoder decoded result](docs/preview-result.png)

![LockDecoder cut gauge](docs/preview-gauge.png)

Key photo in the screenshots: [KeyNet](https://doi.org/10.5281/zenodo.7749369) (Ke, Chan and Yu), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), rotated and cropped.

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

Exact whole-key accuracy (every cut right) for the shipped `locator v7` + `reader s3b` models (release v1.2.0) with the current decoder. Full per-type tables are in [`results/`](results/).

| Dataset | Samples | Automatic | Type given |
|---|---:|---:|---:|
| KeyNet (real Schlage SC1, 512 px, both faces) | 368 | 99.2% | 99.2% |
| Held-out clear renders (17 types, unseen lighting) | 1,686 | 98.3% | 99.5% |
| Held-out handheld renders (17 types, up to 15° tilt) | 1,689 | 96.5% | 98.9% |
| Held-out tilted renders (17 types, 0–30° tilt) | 1,700 | 84.2% | 92.0% |
| Held-out hard renders (tweezers, touching keys, printed finishes) | 400 | 80.8% | 88.0% |
| American Lock renders (5- and 6-pin, long necks) | 200 | 97.5% | 97.5% |
| Public web photos, test split (`data/real_web`) | 34 | 44.1% | 61.8% |
| Keyharvest test split, sources no shipped model was trained on (`data/keyharvest`) | 36 | 16.7% | 19.4% |
| Public web photos, second collection (`data/real_web2`, mostly American Lock 1100) | 24 | 12.5% | 20.8% |

The 17-type benchmarks leave out American Lock, whose held-out renders were made before its blade height was corrected. The web test photos influenced decoder, catalog and model choices ([RESEARCH.md sections 23, 24 and 26](RESEARCH.md)). The decoder now favours Kwikset over the rarer Weiser types, which costs a few Weiser renders and fixes Kwikset photos read as Weiser ([RESEARCH.md section 30](RESEARCH.md)).

Each reading comes with a confidence tier fitted on real photos. On the 234 labelled photos found online (web and Keyharvest), readings marked Probably right were exact 67% of the time, Unsure 45% and Rough estimate 8%. A code stamped on the key that fits the traced cuts, or a photo of the other side that agrees, confirms a reading.

Release v1.3.0 (`locator kh1` + `reader kh1`, fine-tuned on Keyharvest photos) was withdrawn: on Keyharvest test records from sources it never saw it read 1 of 20 automatically and 3 of 20 with the type given, against 2 and 3 for v1.2.0, and it was slightly worse on the web photos ([RESEARCH.md sections 28 and 29](RESEARCH.md)).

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
- [`docs/PHOTOS.md`](docs/PHOTOS.md): contributing photos of keys with known codes
- [`CONTRIBUTING.md`](CONTRIBUTING.md): codebase layout, adding a key type, training, and browser parity
- [`web/README.md`](web/README.md): web app internals, WASM SIMD build, and test scripts
- [`RESEARCH.md`](RESEARCH.md): detailed experiment logs and design notes

## Limits

- Single-sided pin tumbler keys in `engine/catalog.json` only.
- Heavy tilt (over ~18°), harsh glare, and fingers covering the blade back hurt accuracy.
- Decode only keys you own or are authorized to copy.

## License

LockDecoder's code, documentation and trained locator and reader models are released under the [MIT license](LICENSE). Files from others keep their own licenses, listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md): the key measurement charts in `data/specs_src` (Deviant Ollam, CC BY-NC-SA 2.0), the KeyNet photo in the screenshots (CC BY 4.0), and the OCR models, fonts and runtime the web app uses.
