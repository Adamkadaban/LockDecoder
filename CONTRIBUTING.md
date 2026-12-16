# Contributing to LockDecoder

This guide explains how the codebase fits together and how to add a key type, change the decoder, generate training renders, train models, or work on the browser app.

Code and documentation contributions are accepted under the [MIT license](LICENSE). Photos contributed through [`docs/PHOTOS.md`](docs/PHOTOS.md) are not published and are handled as that page describes; third-party files keep the licenses listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Architecture at a glance

LockDecoder splits perception (learned) from key geometry (exact specs):

1. **Locate (`train/models.py:Locator`, `web/src/lib/infer.worker.ts`)**: ConvNeXt-Tiny predicts 4 blade landmarks (`shoulder_bit`, `shoulder_back`, `back_tip`, `tip`) on a 512×512 letterboxed image. When the key is small or landmark confidence is borderline, a second zoomed pass crops around the initial detection and keeps the sharper result.
2. **Straighten (`train/common.py:crop_affine`, `web/src/lib/geometry.ts`)**: Resamples the original full-resolution photo into a 768×320 canonical strip (`180 px` per blade height) with the vertical axis kept perpendicular to the blade back (`ortho=True`).
3. **Read (`train/models.py:UNet`, `train/train_reader.py`)**: A distilled two-face U-Net (`reader s3b`, 32 MB) traces two amodal masks in the canonical strip: channel 0 is the near-face blade outline; channel 1 is the far-face outline, whose offset from the near face measures long-axis camera tilt (`tan θ = far_offset / thickness_ratio`). Steps 2–3 iterate twice to re-center on the traced blade, then do a final read at `0.55` source px/crop px (~99 source px per blade height).
4. **Decode (`train/decode.py`, `train/dpdecode.py`, `web/src/lib/decode.ts`, `dp.ts`, `web/wasm/dpcore.c`)**: Matches the 1D cut edge against every type in `engine/catalog.json`. Over an alignment grid `(sx, dx, k)`, a Viterbi dynamic program finds the globally optimal MACS-valid bitting at every grid point (running in WebAssembly SIMD across up to 6 workers in the browser). Types are ranked by fit residual, a mild frequency prior, and high-resolution geometric plausibility.
5. **Stamped code (`web/src/lib/stamp.ts`, `train/stamp_check.py`)**: Optional on-device OCR (`stamp_det.onnx`, `stamp_rec.onnx`) reads digits stamped on the bow and accepts them only when valid for the key type and consistent with the traced cut edge.

`engine/catalog.json` is the single source of truth for all key specifications. `web/scripts/sync-assets.mjs` (`npm run sync`) copies it into `web/src/lib/catalog.json`.

---

## Adding or updating a key type

1. **Edit `engine/catalog.json`.** Add an entry under `"families"` (all linear dimensions in inches, cutter angle in degrees):
   - Required fields: `id`, `brand`, `name`, `pins`, `stop` (`"shoulder"` or `"tip"`), `first_cut`, `spacing`, `depths` (`[lo, hi]`), `root0`, `increment`, `macs`, `angle`, `flat`, `blade_h`, `status` (`"verified"` or `"provisional"`), `sources`.
   - Optional fields: `depth_step` (e.g. `2` for odd-only codes), `blade_len`, `thickness` (defaults to `0.080"`), `note`.
   - Mark `status` as `"verified"` only when at least two independent published references agree (e.g. KBS, Deviant Ollam charts, locksmith spec sheets, or a physically gauged factory key). Otherwise mark `"provisional"` and record the disagreement in `note`.
2. **Validate geometry and MACS consistency:**
   ```bash
   python3 engine/check_catalog.py
   ```
   Every family must satisfy `(spacing - flat/2) / tan(angle/2) >= macs * increment` and `root0 <= blade_h`.
3. **Add a synthetic render weight** in `engine/specs.py` (`FAMILY_WEIGHTS`) if you want the type sampled during synthetic training renders.
4. **Sync and verify browser parity:**
   ```bash
   cd train && ../.venv/bin/python export_parity.py ../runs/analysis/l5r8/realdev 20 /tmp/parity.json
   cd ../web && npm run sync && npx tsx scripts/parity.ts /tmp/parity.json /tmp/parity_out.json
   ```
   Automatic decode, type-given decode, and confidence tier must match 100% between Python and TypeScript.

---

## Rendering synthetic data (GPU required)

Blender 5.3 runs as a Python module inside `.venv-blender` (`docs/TRAINING.md` has setup commands).

```bash
# Always use render_worker.sh so Blender restarts every 150 scenes to bound native memory growth
HANDHELD=1 TILT_MAX=35 LENS=22,30 PLATED=0.25 FAMILY_CYCLE=1 FAMILIES=BEST7,WR5,WR6 \
  engine/render_worker.sh data/synth/my_set 5000000 300 2
```

**Always inspect a visual QA contact sheet before training on a new render set:**

```bash
.venv/bin/python engine/qa.py data/synth/my_set 12 --zoom
```

Check that projected outlines align with the rendered key face, exposures are not blown out, and fingers/occluders do not hide the cuts you expect the reader to trace.

---

## Training and evaluating models

See `docs/TRAINING.md` for full lineage and hyperparameters. Key rules:

- **Never tune on held-out test sets.** Use `data/synth/dev_*`, `data/keynet` (`val`), and `data/real_web` (`split == "dev"`) for development. Keep `data/synth/big_*` (rendered with disjoint `data/assets_test`) and `data/real_web` (`split == "test"`) strictly for final scoring. (The `real_web` test split was used to choose the December 3 changes, RESEARCH.md section 23, so new real photos are needed for an untouched test.) Keyharvest records (`data/keyharvest/manifest.jsonl`) are split by source in `train/kh_split.py`: `train` and `val` are development photos, `test` is scored once per candidate. They are not openly licensed, so they are used for evaluation only; the shipped models train on renders and KeyNet.
- **Avoid cyclic sampling bugs.** Benchmarks rendered with `FAMILY_CYCLE=1` cycle across all families in order; never take a stride that shares a factor with the family count (e.g. `1/6` of 18 only hits 3 families). Score the full set or use a balanced per-family sample.
- **Real photos decide what ships.** Synthetic validation metrics (`root_mae_mm`, `within_half_step`) are necessary checks, not sufficient. Always verify on KeyNet and `real_web` before promoting a checkpoint:
  ```bash
  cd train
  LD_LOCATOR=../runs/locator_v7/last.pt LD_READER=../runs/reader_s3b/last.pt \
    ./eval_all.sh my_tag keynet realdev
  ../.venv/bin/python family_report.py ../runs/analysis/my_tag/keynet --rowcache
  ```
  Real photos come from few sources each (a video, a post, a listing), so compare models with source-clustered intervals and a paired test rather than raw percentages:
  ```bash
  ../.venv/bin/python bench_decoder.py ../runs/analysis/my_tag/kh_dev ../runs/analysis/my_tag/realdev --rows ../runs/analysis/my_tag/rows
  ../.venv/bin/python eval_report.py ../runs/analysis/shipped/rows/*.jsonl --vs ../runs/analysis/my_tag/rows/*.jsonl --kh-splits train,val --by-type --tiers
  ```
  After a model or decoder change, refit the confidence tiers on the development rows with `calibrate.py` (TRAINING.md, Evaluation) and copy its coefficients into `decode.py` and `decode.ts`.
- **Exporting ONNX for the browser:**
  ```bash
  cd train
  ../.venv/bin/python export_onnx.py --locator ../runs/locator_v7/last.pt --reader ../runs/reader_s3b/last.pt --fp16
  ```
  `--fp16` stores weights in fp16 while keeping fp32 arithmetic (full fp16 arithmetic on WebGPU drifts enough to flip borderline cuts).

---

## Working on the web app

```bash
cd web
npm install
npm run dev     # runs npm run sync + Vite dev server
npm run build   # production static bundle in web/dist/ (must finish with 0 warnings/errors)
```

Any change to `train/decode.py`, `train/dpdecode.py`, or `train/pipeline.py` (crop geometry, zoom locate, confidence tiers, or decoder scoring) must be mirrored in `web/src/lib/` (`decode.ts`, `dp.ts`, `infer.worker.ts`, `geometry.ts`) and verified with `web/scripts/parity.ts`.
