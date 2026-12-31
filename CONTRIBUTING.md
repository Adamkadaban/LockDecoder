# Contributing to LockDecoder

This guide explains how the codebase fits together and how to add a key type, change the decoder, generate training renders, train models, or work on the browser app.

Code and documentation contributions are accepted under the [MIT license](LICENSE). Third-party files keep the licenses listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Architecture at a glance

LockDecoder splits perception (learned) from key geometry (exact specs):

1. **Locate (`train/models.py:Locator`, `web/src/lib/infer.worker.ts`)**: ConvNeXt-Tiny predicts 4 blade landmarks (`shoulder_bit`, `shoulder_back`, `back_tip`, `tip`) on a 512×512 letterboxed image. When the key is small or landmark confidence is borderline, a second zoomed pass crops around the initial detection and keeps the sharper result.
2. **Straighten (`train/common.py:crop_affine`, `web/src/lib/geometry.ts`)**: Resamples the original full-resolution photo into a 768×320 canonical strip (`180 px` per blade height) with the vertical axis kept perpendicular to the blade back (`ortho=True`).
3. **Read (`train/models.py:UNet`, `train/train_reader.py`)**: A distilled two-face U-Net (`reader s6`, 17 MB) traces two amodal masks in the canonical strip: channel 0 is the near-face blade outline; channel 1 is the far-face outline, whose offset from the near face measures long-axis camera tilt (`tan θ = far_offset / thickness_ratio`). Steps 2–3 iterate twice to re-center on the traced blade, then do a final read at `0.55` source px/crop px (~99 source px per blade height).
4. **Decode (`train/decode.py`, `train/dpdecode.py`, `web/src/lib/decode.ts`, `dp.ts`, `web/wasm/dpcore.c`)**: Matches the 1D cut edge against every type in `engine/catalog.json`. Over an alignment grid `(sx, dx, k)`, a Viterbi dynamic program finds the globally optimal bitting at every grid point, with a small penalty for cuts beyond the maker's adjacent-cut limit (MACS) (running in WebAssembly SIMD across up to 6 workers in the browser). `rank.py` (`rank.ts`) then scores every plausible code of every type on the errors real photos have (depth scale, slopes along the blade and with depth, what is left) and on the looks of the key's head and of its blade (`keytype.py`), and turns the scores into probabilities. All of this happens twice, on the edge as traced and on the edge laid out by the ruler network, and the mean of the two probabilities decides (`decode.together`).
5. **Stamped code (`web/src/lib/stamp.ts`, `train/rank.py`)**: Optional on-device OCR (`stamp_det.onnx`, `stamp_rec.onnx`) reads digits and makers' names on the bow. They count as evidence for the codes and types they agree with, weighed against the traced cut edge (`stamp_evidence`, `name_evidence`).

`engine/catalog.json` is the single source of truth for all key specifications. `web/scripts/sync-assets.mjs` (`npm run sync`) copies it into `web/src/lib/catalog.json`.

---

## Adding or updating a key type

1. **Edit `engine/catalog.json`.** Add an entry under `"families"` (all linear dimensions in inches, cutter angle in degrees):
   - Required fields: `id`, `brand`, `name`, `pins`, `stop` (`"shoulder"` or `"tip"`), `first_cut`, `spacing`, `depths` (`[lo, hi]`), `root0`, `increment`, `macs`, `angle`, `flat`, `blade_h`, `status` (`"verified"` or `"provisional"`), `sources`.
   - Optional fields: `depth_step` (e.g. `2` for odd-only codes), `blade_len` (shoulder to tip; without it the tip is assumed 0.20" past the last cut), `shoulder_ahead` (how much nearer the tip the shoulder on the bitting side can lie than where `first_cut` counts from), `thickness` (defaults to `0.080"`), `note`.
   - Mark `status` as `"verified"` only when at least two independent published references agree (e.g. KBS, Deviant Ollam charts, locksmith spec sheets, or a physically gauged factory key). Otherwise mark `"provisional"` and record the disagreement in `note`.
2. **Validate geometry and MACS consistency:**
   ```bash
   python3 engine/check_catalog.py
   ```
   Every family must satisfy `(spacing - flat/2) / tan(angle/2) >= macs * increment` and `root0 <= blade_h`.
3. **Add a synthetic render weight** in `engine/specs.py` (`FAMILY_WEIGHTS`) if you want the type sampled during synthetic training renders.
4. **Decide whether the app may find it by itself.** Only the types that fit best are read in full, so a new one can push out the right one. The network that names types by their looks (`train/keytype.py`, `LOOKS` in `rank.py` and `rank.ts`) does not know it: give it the type whose blank it shares (`SAME_BLANK`) or teach it the type. No photos are needed for that: put the blank's cross-section into `engine/blanks_measured.json` (makers' catalogs have drawings to scale) and into `MEASURED` in `engine/blanks.py`, render about a thousand keys (`REAL_BLANK=1 FAMILY_CYCLE=1 FAMILIES=ID`), and train the key type network and the ruler on with them (`docs/TRAINING.md`, "A type learned from renders alone"). Test it on a real key before calling it verified. Mailbox keys are left out on purpose; the last of `LOOKS` is one only so that the app can tell them from the keys it reads. If its keys look like a commoner type's, add it to `CLONES` in `train/decode.py` and `web/src/lib/decode.ts`: it is then read only when it is picked or a stamped code fits it.
5. **Sync and verify browser parity:**
   ```bash
   cd train && ../.venv/bin/python evaluate.py keynet --n 20 --out ../runs/analysis/parity
   ../.venv/bin/python export_parity.py ../runs/analysis/parity/given 20 /tmp/parity.json
   cd ../web && npm run sync && node scripts/parity_check.mjs /tmp/parity.json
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

- **Never tune on held-out test sets.** Use `data/synth/dev_*` and `data/keynet` (`val`) for development and keep `data/synth/big_*` (rendered with disjoint `data/assets_test`) strictly for final scoring. The labelled online photos behind the real-photo numbers are not openly licensed and are not published; they are used for evaluation only, and the shipped models train on renders and KeyNet.
- **Avoid cyclic sampling bugs.** Benchmarks rendered with `FAMILY_CYCLE=1` cycle across all families in order; never take a stride that shares a factor with the family count (e.g. `1/6` of 18 only hits 3 families). Score the full set or use a balanced per-family sample.
- **Real photos decide what ships.** Synthetic validation metrics (`root_mae_mm`, `within_half_step`) are necessary checks, not sufficient. Always verify on KeyNet, and on labelled photos of your own if you have them, before promoting a checkpoint. Real photos come from few sources each (a video, a post, a listing), so go by the intervals, which resample sources, and by the paired comparison:
  ```bash
  cd train
  ../.venv/bin/python evaluate.py keynet MY_PHOTOS --out ../runs/analysis/shipped
  LD_READER=../runs/my_reader/last.pt ../.venv/bin/python evaluate.py keynet MY_PHOTOS --vs ../runs/analysis/shipped/rows.jsonl
  ```
  After a model or decoder change, refit the ranking weights and confidence tiers with `fit_rank.py` (TRAINING.md, Evaluation) and copy them into `rank.py`, `decode.py` and `pipeline.py` and into `rank.ts`, `decode.ts` and `client.ts`.
- **Exporting ONNX for the browser:**
  ```bash
  cd train
  ../.venv/bin/python export_onnx.py --int8   # locator, reader and ruler as shipped; --locator, --reader and --ruler select others
  ../.venv/bin/python keytype.py export ../runs/keytype_v2/last.pt ../web/models/keytype.onnx --int8
  ```
  `--int8` stores weights in 8 bits with one scale per output channel, and they are expanded to fp32 when the model loads, so the arithmetic is fp32 (fp16 arithmetic on WebGPU drifts enough to flip borderline cuts). `--fp16` stores them in 16 bits. Against that, 8 bits move the traced edge by 0.0004 blade heights on average, a hundredth of a depth step; with 6 bits the locator begins to miss keys.

---

## Working on the web app

```bash
cd web
npm install
npm run dev     # runs npm run sync + Vite dev server
npm run build   # production static bundle in web/dist/ (must finish with 0 warnings/errors)
```

Any change to `train/decode.py`, `train/dpdecode.py`, `train/rank.py`, or `train/pipeline.py` (crop geometry, zoom locate, confidence tiers, or decoder scoring) must be mirrored in `web/src/lib/` (`decode.ts`, `dp.ts`, `rank.ts`, `ruler.ts`, `infer.worker.ts`, `geometry.ts`) and verified with `web/scripts/parity_check.mjs`.
