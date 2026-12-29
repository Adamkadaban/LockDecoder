# LockDecoder

Photograph a house or padlock key to read its key type and bitting code. Runs entirely in the browser, so photos never leave your device.

**Try it:** [key.hackback.zip](https://key.hackback.zip)

![LockDecoder decoded result](docs/preview-result.png)

![LockDecoder cut gauge](docs/preview-gauge.png)

## How it works

1. **Locate** the blade landmarks (shoulder, back, tip) with a ConvNeXt-Tiny detector, zooming in for a second pass on small keys and searching parts of the photo when nothing looks like a blade.
2. **Straighten** the blade from the full-resolution photo into a canonical strip perpendicular to the blade back.
3. **Trace** the near- and far-face blade edges with a distilled U-Net (`17 MB`), estimating and correcting long-axis tilt from the far-face offset.
4. **Measure** the key's size with a second network (`18 MB`) that knows where the grooves, shoulder and tip belong. Most misread keys were read one step too deep or too shallow throughout, and the size is what decides that. It also says where on the key every point of the edge lies, so the edge is decoded twice, as traced and as laid out by this network, and the average of both decides.
5. **Decode** the cut profile against [`engine/catalog.json`](engine/catalog.json) with an exact Viterbi DP (WebAssembly SIMD across web workers). A small network (`3.5 MB`) that looks at the key's head and at its blade says which type it is likely to be. Optional on-device OCR reads stamped bow codes, which count as evidence for the code, and makers' names, which count for the type, and a photo of the second side can verify the result.

## Supported keys

23 single-sided pin tumbler types in [`engine/catalog.json`](engine/catalog.json):

- **Verified (18):** Schlage SC1/SC4, Kwikset KW1/KW10, Yale 5/6-pin (.019 and .025 steps), Weiser 5/6-pin, Master M1, Sargent 5/6-pin, Arrow 6-pin, American 5/6-pin, BEST SFIC A2 7-pin, Corbin Russwin System 70.
- **Provisional (5):** LSDA 5-pin (Sargent keyway), Kwikset pre-1992, Lockwood LW4/LW5, National mailbox (Ilco 1646).

Yale's .025 system, LSDA and the National mailbox key are only read when you pick them or what is stamped on the key speaks for them, such as 1646 on a mailbox key. When no type fits, the app says so instead of showing a code.

Double-sided automotive and laser/track keys are not supported. Heavy tilt (>~18°), harsh glare, and fingers covering the blade back reduce accuracy.

## Accuracy

Exact whole-key accuracy (every cut right) for `v1.11.0` (`locator v8` + `reader s6` + `ruler v1` of `v1.7.0` and `key type v1` of `v1.10.0`, now stored in 8 bits). Per-type tables are in [`results/`](results/).

| Dataset | Samples | Auto | Type given |
|---|---:|---:|---:|
| Photos found online, kept out of development | 257 | 83.3% | 85.2% |
| KeyNet (real Schlage SC1, 512 px) | 368 | 98.9% | 98.9% |
| Renders with true blanks (19 types equally often, any tilt) | 304 | 72.0% | 78.9% |

The online photos are what people post: video frames, listings and forum pictures, many of them tilted, small or blurred. They were read in the app itself, stamped codes included. On the 159 clear ones, whose blade is neither small, tilted nor blurred, it is 88.1% and 90.6%. By the cuts alone, as for a key that carries no code, it is 74.7% and 75.9% of all 257. `v1.10.0` read 82.5% and 84.4% with the same networks, so the two photos more are chance, and `v1.9.0` 76.3% and 82.5%. Most of the gain since then is in the key type, which is now right on 96.9% (before: 90.3%), above all for Weiser, Arrow and Sargent keys. The photos come from 145 sources, so the automatic figure could be anywhere from 78% to 88% (95% interval). One correction in `v1.10.0` followed a first run on them ([details](docs/TRAINING.md#evaluation)).

Each reading comes with a confidence tier. A matching stamped code or agreeing second-side photo confirms a reading. On the online photos, readings marked Likely were right in 69 of 72 cases, Rough estimates in 4 of 23. Real-photo coverage outside Schlage, Kwikset and American Lock is still limited.

## Run locally

```bash
gh release download v1.11.0 --pattern '*.onnx' --dir web/models
cd web
npm install
npm run dev
```

## Docs

- [`docs/TRAINING.md`](docs/TRAINING.md): synthetic rendering, datasets, and training
- [`CONTRIBUTING.md`](CONTRIBUTING.md): repo layout, adding key types, and browser parity
- [`web/README.md`](web/README.md): web app internals, WASM SIMD build, and tests

## License

Code, documentation, and trained models are [MIT licensed](LICENSE). Third-party assets and dependencies keep their own licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Decode only keys you own or are authorized to copy.
