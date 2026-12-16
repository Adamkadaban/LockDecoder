# LockDecoder

Photograph a house or padlock key to read its key type and bitting code. Runs entirely in the browser — photos never leave your device.

**Try it:** [key.hackback.zip](https://key.hackback.zip)

![LockDecoder decoded result](docs/preview-result.png)

![LockDecoder cut gauge](docs/preview-gauge.png)

## How it works

1. **Locate** the blade landmarks (shoulder, back, tip) with a ConvNeXt-Tiny detector, zooming in for a second pass on small keys.
2. **Straighten** the blade from the full-resolution photo into a canonical strip perpendicular to the blade back.
3. **Trace** the near- and far-face blade edges with a distilled U-Net (`32 MB`), estimating and correcting long-axis tilt from the far-face offset.
4. **Decode** the cut profile against [`engine/catalog.json`](engine/catalog.json) with an exact Viterbi DP (WebAssembly SIMD across web workers), plus optional on-device OCR for stamped bow codes and second-side verification.

## Supported keys

19 single-sided pin tumbler types in [`engine/catalog.json`](engine/catalog.json):

- **Verified (10):** Schlage SC1/SC4, Kwikset KW1/KW10, Sargent 5/6-pin, Weiser 5/6-pin, Arrow 6-pin, BEST SFIC A2 7-pin.
- **Provisional (9):** Yale 5/6-pin, Master M1, American 5/6-pin, Corbin Russwin System 70, Kwikset pre-1992, Lockwood LW4/LW5.

Double-sided automotive and laser/track keys are not supported. Heavy tilt (>~18°), harsh glare, and fingers covering the blade back reduce accuracy.

## Accuracy

Exact whole-key accuracy (every cut right) for the shipped `v1.2.0` models (`locator v7` + `reader s3b`). Per-type tables are in [`results/`](results/) and full experiment notes in [`RESEARCH.md`](RESEARCH.md).

| Dataset | Samples | Auto | Type given |
|---|---:|---:|---:|
| KeyNet (real Schlage SC1, 512 px) | 368 | 99.2% | 99.2% |
| Synthetic clear renders (17 types) | 1,686 | 98.3% | 99.5% |
| Synthetic handheld renders (up to 15° tilt) | 1,689 | 96.5% | 98.9% |
| Synthetic tilted renders (0–30° tilt) | 1,700 | 84.2% | 92.0% |
| Synthetic hard renders (glare, touching keys, finishes) | 400 | 80.8% | 88.0% |
| American Lock renders (5- and 6-pin) | 200 | 97.5% | 97.5% |
| Wild web photos (`data/real_web` test) | 34 | 44.1% | 61.8% |
| Keyharvest test (unseen sources) | 36 | 16.7% | 19.4% |
| Wild web photos 2 (`data/real_web2`, mostly American 1100) | 24 | 12.5% | 20.8% |

On 234 labelled online photos, readings marked **Likely** were exact 67% of the time, **Uncertain** 45%, and **Rough estimate** 8%. A matching stamped code or agreeing second-side photo confirms a reading. Real-photo coverage outside Schlage SC1 is still limited (13 types are currently evaluated on synthetic renders only).

## Run locally

```bash
gh release download v1.2.0 --pattern '*.onnx' --dir web/public/models
cd web
npm install
npm run dev
```

## Docs

- [`docs/HISTORY.md`](docs/HISTORY.md) — development history, what worked and what didn't
- [`docs/TRAINING.md`](docs/TRAINING.md) — synthetic rendering, datasets, and training
- [`docs/PHOTOS.md`](docs/PHOTOS.md) — contributing labelled key photos
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — repo layout, adding key types, and browser parity
- [`web/README.md`](web/README.md) — web app internals, WASM SIMD build, and tests
- [`RESEARCH.md`](RESEARCH.md) — detailed experiment logs

## License

Code, documentation, and trained locator/reader models are [MIT licensed](LICENSE). Third-party assets and dependencies keep their own licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Decode only keys you own or are authorized to copy.
