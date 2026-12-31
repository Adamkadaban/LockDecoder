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

22 single-sided pin tumbler types in [`engine/catalog.json`](engine/catalog.json):

- **Verified (18):** Schlage SC1/SC4, Kwikset KW1/KW10, Yale 5/6-pin (.019 and .025 steps), Weiser 5/6-pin, Master M1, Sargent 5/6-pin, Arrow 6-pin, American 5/6-pin, BEST SFIC A2 7-pin, Corbin Russwin System 70.
- **Provisional (4):** LSDA 5-pin (Sargent keyway), Kwikset pre-1992, Lockwood LW4/LW5.

Yale's .025 system and LSDA are only read when you pick them or the code stamped on the key fits them. When no type suits a key, the app says that it does not recognize it instead of showing a code. It does so for about four in five keys of other types.

Double-sided automotive, laser/track and mailbox keys are not supported. Heavy tilt (>~18°), harsh glare, and fingers covering the blade back reduce accuracy.

## Accuracy

Exact whole-key accuracy (every cut right) for `v1.12.0` (`locator v8` + `reader s6` of `v1.7.0`, `ruler v2` and `key type v2`). Per-type tables are in [`results/`](results/).

| Dataset | Samples | Auto | Type given |
|---|---:|---:|---:|
| Photos found online, kept out of development | 257 | 82.9% | 84.4% |
| KeyNet (real Schlage SC1, 512 px) | 368 | 98.9% | 98.9% |
| Renders with true blanks (19 types equally often, any tilt) | 304 | 65.1% | 79.6% |

The online photos are what people post: video frames, listings and forum pictures, many of them tilted, small or blurred. They were read in the app itself, stamped codes included. On the 159 clear ones, whose blade is neither small, tilted nor blurred, it is 86.2% and 88.7%. `v1.11.0` read 83.3% and 85.2% of all 257, one and two photos more, which is chance, and `v1.9.0` 76.3% and 82.5%. By the cuts alone, as for a key that carries no code, `v1.10.0` read 74.7% and 75.9%. The key type is right on 97.3% (`v1.9.0`: 90.3%). The photos come from 145 sources, so the automatic figure could be anywhere from 78% to 88% (95% interval). Corrections in `v1.10.0` and `v1.12.0` followed first runs on them ([details](docs/TRAINING.md#evaluation)).

Readings held back because the key type is not recognized count as misses. That was so for 12 of the 257 photos, 11 of which would have been misread, and for 47 of the renders, which are mostly of rare types (19 would have been right). Of 173 photos of keys of other types it catches 139 (`v1.11.0`: 33).

These figures include National's mailbox key, which was taken out after `v1.12.0`. Without it, the app reads the same 213 of the 257 photos.

Each reading comes with a confidence tier. A matching stamped code or agreeing second-side photo confirms a reading. On the online photos, readings marked Likely were right in 65 of 68 cases, Rough estimates in 5 of 13. Real-photo coverage outside Schlage, Kwikset and American Lock is still limited.

## Run locally

```bash
gh release download v1.12.0 --pattern '*.onnx' --dir web/models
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
