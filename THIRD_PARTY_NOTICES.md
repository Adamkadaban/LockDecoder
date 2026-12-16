# Third-party notices

LockDecoder's own code, documentation, drawings and trained locator and reader models are released
under the MIT license ([`LICENSE`](LICENSE)). The files below come from others and keep their own
licenses; the MIT license does not apply to them.

## Files in this repository

- **`data/specs_src/meas_*.png`**: key measurement charts by Deviant Ollam, from the "Key
  Measurements" folder of [Key and Pin Decoding](https://github.com/deviantollam/Key-and-Pin-Decoding),
  copied unmodified and renamed. Licensed under
  [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/): credit the author, use them
  only for non-commercial purposes, and share adaptations under the same license.
- **The key photo in `docs/preview-result.png` and `docs/preview-gauge.png`**: key 002 (obverse)
  from [KeyNet v1.0.0](https://doi.org/10.5281/zenodo.7749369) by Alexander Ke, Lydia Chan and To
  Chin Yu, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). In the
  screenshots LockDecoder has rotated and cropped it and drawn over it. The rest of each screenshot
  is LockDecoder's.
- **`data/keynet/meta.json`**: the bittings of the KeyNet keys (same source and license), with
  LockDecoder's split of the keys.
- **Photo manifests** (`data/real_web`, `data/real_web2`, `data/keyharvest`, `data/web_unlabelled`):
  links to and labels for photos published by others. The photos are not in the repository and
  belong to their creators; some records quote a sentence of the linked post as evidence for the
  label.

## Release assets and the web app

- **`stamp_det.onnx` and `stamp_rec.onnx`**: the PaddleOCR PP-OCRv4 text detector and recognizer
  (`ch_PP-OCRv4_det_infer.onnx`, `ch_PP-OCRv4_rec_infer.onnx`) as converted to ONNX and distributed
  by [RapidOCR](https://github.com/RapidAI/RapidOCR), unchanged. Copyright the PaddlePaddle Authors
  and RapidAI; [Apache License 2.0](licenses/Apache-2.0.txt).
- **IBM Plex Sans and IBM Plex Mono**, bundled into the web app through Fontsource. Copyright 2019
  and 2017 IBM Corp.; SIL Open Font License 1.1 ([Sans](licenses/OFL-1.1-IBM-Plex-Sans.txt),
  [Mono](licenses/OFL-1.1-IBM-Plex-Mono.txt)).
- **ONNX Runtime Web** (JavaScript and WebAssembly runtime). Copyright Microsoft Corporation;
  [MIT](licenses/MIT-onnxruntime.txt).
- **Svelte**, compiled into the web app. Copyright Svelte Contributors;
  [MIT](licenses/MIT-svelte.txt).
- **coi-serviceworker**. Copyright 2021 Guido Zuidhof; [MIT](licenses/MIT-coi-serviceworker.txt).

The web app serves this file and the license texts under `licenses/`.

## Training data

- Renders: Blender scenes lit and textured with CC0 HDRIs and textures from
  [Poly Haven](https://polyhaven.com), listed in `data/assets*/MANIFEST.txt`.
- KeyNet v1.0.0 (CC BY 4.0, as above): its photos, and labels fitted to them, trained and evaluated
  the locator and reader of releases v1.0.0 to v1.2.0.
- Photos found online (the manifests above) are used for evaluation only and are not redistributed.
  The models of release v1.3.0 were fine-tuned on Keyharvest photos, which are not openly licensed;
  that release is withdrawn and should not be used or redistributed.
