# Training and evaluation

How the data was made, how every model was trained, and how results were measured. Commands run from the repository root unless they start with `cd`. Everything ran on one workstation: an NVIDIA RTX PRO 4000 Blackwell (24 GB), 16 cores, 60 GB RAM.

## Environments

Two uv-managed environments, because Blender as a Python module needs its own interpreter.

```bash
uv venv --python 3.13 .venv-blender
uv pip install --python .venv-blender/bin/python bpy==5.3.0 pillow numpy shapely

uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python timm opencv-python-headless shapely h5py onnx onnxruntime onnxconverter-common matplotlib scipy numba pillow
```

Long jobs ran as `systemd-run --user --unit=NAME -p MemoryMax=20G ...`, so that running out of memory kills one job and not the desktop session (RESEARCH.md section 16).

## Inputs that are not in the repository

- **Lighting and surfaces.** CC0 Poly Haven HDRIs and textures at 1k. The training pool (160 HDRIs, 254 textures) and the disjoint test pool (100 and 100) are listed in `data/assets/MANIFEST.txt` and `data/assets_test/MANIFEST.txt`:
  ```bash
  .venv/bin/python engine/fetch_assets.py --manifest data/assets/MANIFEST.txt data/assets
  .venv/bin/python engine/fetch_assets.py --manifest data/assets_test/MANIFEST.txt data/assets_test
  ```
- **KeyNet** (Zenodo 7749369, CC BY 4.0): 319 factory-cut Schlage SC1 keys, both faces, 512 x 512. Put `keynet.h5` (MD5 `812dbe9f046eebc12b4657aff5708253`) in `data/keynet/`, then run `cd train && ../.venv/bin/python prepare_keynet.py`. The split by physical key is fixed in `data/keynet/meta.json`: 135 keys (`test`) were used only to make pseudo-labels for fine-tuning, and 184 keys (`val`) for evaluation. The 184 were analysed repeatedly during development, so treat them as a development set, not a blind test.
- **Real web photos.** 60 photos of 41 keys with stated bitting, from YouTube frames, blog and forum posts, a GitHub project report and conference slides. Only labels, source URLs, evidence and the split are in the repo (`data/real_web/`); the images belong to their creators.
- **Trained models.** Attached to the GitHub release (see the README), or rebuilt with the commands below.

The BSides photo is in the repo (`data/photos/bsides_SC1_78358.jpg`): one real worn Schlage SC1, bitting 78358, 8160 px, held in the fingers. It is evaluated at 9 sizes from 1400 to 8160 px (`train/cache_photos.py pxl`). These are views of one key, not independent evidence.

## Rendered data

`engine/render.py OUT_DIR START_INDEX N_SCENES VIEWS_PER_SCENE`, usually through `engine/render_worker.sh` (same arguments), which restarts Blender every 150 scenes to bound its memory growth. Each scene randomises a catalog key or a random plausible key spec, the bitting, wear, head shape, keyway grooves and ledges, stamping, metal finish, background, HDRI, lights, key rings, other keys, fingers, camera and lens. Labels are projected from the geometry: the outline, homographies of the near face, far face and mid-plane, landmarks, cut roots and the full spec.

Environment options:

- `RENDER_PRESET=clear`: the intended capture, a sharp, roughly head-on photo with phone auto-exposure.
- `HANDHELD=1`: the key is often lifted off the surface (phone-like depth of field), fingers hold the head or rest beside the blade back, the camera is tilted uniformly, and 85% of scenes are auto-exposed.
- `TILT_MIN`, `TILT_MAX` (degrees), `TILT_AXIS=long` (roll about the key's long axis, the case that stretches the blade), `LENS=lo,hi` (35 mm equivalent focal length).
- `FAMILY_CYCLE=1`, `FAMILIES=...`: balanced benchmarks; scene k gets type k mod n.
- `ASSET_DIR=data/assets_test`: render with the held-out lighting and surfaces.
- `PLATED=0.5`: fraction of keys with a dark coating (black nickel, paint) and bright metal on milled faces.
- `AMERICAN=0.85`: fraction of keys with an American Lock head (trapezoid bow, slot hole and a long neck flush with the blade back, 1.5 to 11 mm). The neck is between the bow and the shoulder the cuts are measured from. It uses its own random stream, so other scene choices are unchanged.

Training sets (all with the training asset pool):

| Set | Images | How |
|---|---|---|
| `v1` | 24,133 | default preset, 3 views per scene: `engine/render_worker.sh data/synth/v1 1000000 N 3` |
| `v2_hand` | 951 | `HANDHELD=1 TILT_MAX=35`, half `TILT_AXIS=long`; scenes with the first finger model were set aside because the fingers covered the cuts |
| `v2_hand3` | 3,813 | `HANDHELD=1 TILT_MAX=35 LENS=22,30`, half `TILT_AXIS=long`, fingers fixed |
| `v2_hand4` | 1,870 | as `v2_hand3` with fingers overlapping the blade back more (used by reader v6 and locator v4) |
| `v3_plated` | 3,000 | `PLATED=0.5 LENS=22,30`, handheld and clear presets mixed (used by reader v7–v9, locator v5) |
| `v4_hard` | ~1,300 | `HANDHELD=1 TILT_MAX=35 LENS=22,30 PLATED=0.25 FAMILY_CYCLE=1 FAMILIES=BEST7,WR5,WR6,Y1,Y2,AM,AM5` (used by reader v9) |
| `v5_american` | 1,500 | American Lock heads (blade .300 in): `AMERICAN=0.85 HANDHELD=1 TILT_MAX=20 LENS=22,30 PLATED=0.25 FAMILY_CYCLE=1 FAMILIES=AM5,AM5,AM` from 11000000 (900 scenes) and `AMERICAN=0.85 RENDER_PRESET=clear PLATED=0.25 FAMILY_CYCLE=1 FAMILIES=AM5,AM5,AM` from 11100000 (600) (used by locator v6c) |
| `loc_pseudo` | 267 | real KeyNet locator labels: `pseudo_locator.py` (run with locator v5 and reader s1) keeps the fine-tune split photos (`test`, never `val`) that the shipped pipeline decodes exactly with the type given, and writes the landmarks it used |

Development sets (training assets, never trained on): `dev18` (720, 40 per type), `dev_clear` (400), `dev_hand` (430), `dev_tilt` (540, long-axis tilt 0 to 35 degrees) `clear_v1` (245, the first clear benchmark), and `dev_american` (200, seed 11500000) and `dev_american300` (200, seed 11600000, after the American blade height changed to .300 in), both `AMERICAN=0.85 HANDHELD=1 FAMILY_CYCLE=1 FAMILIES=AM,AM5` with the held-out assets.

Held-out benchmarks (`ASSET_DIR=data/assets_test`, `FAMILY_CYCLE=1`, seeds never used elsewhere):

```bash
RENDER_PRESET=clear FAMILY_CYCLE=1 ASSET_DIR=data/assets_test engine/render_worker.sh data/synth/big_clear 8000000 9000 1
HANDHELD=1 TILT_MAX=15 FAMILY_CYCLE=1 ASSET_DIR=data/assets_test engine/render_worker.sh data/synth/big_hand 8500000 9000 1
HANDHELD=1 TILT_MAX=30 LENS=22,30 FAMILY_CYCLE=1 ASSET_DIR=data/assets_test engine/render_worker.sh data/synth/big_tilt 9500000 1800 1   # half with TILT_AXIS=long
```

`big_clear` and `big_hand` have 500 renders per type; `big_clear_s100` and `big_hand_s100` are the first 100 per type. `big_tilt` has 100 per type. Renders whose key edge is invisible (clipped or black on both sides of the outline, `train/visibility.py`) are excluded from scoring, as are Weiser renders whose bitting breaks the corrected MACS.

Every new render configuration was checked by eye on a contact sheet (`engine/qa.py`) before it was used. That is how the bad materials, unwelded meshes, camera clipping, blown-out exposures, fingers over the cuts and missing plated keys were found.

## Models

Both networks use a ConvNeXt-Tiny encoder (`timm`, `convnext_tiny.fb_in22k`). Definitions are in `train/models.py`, data loading and augmentation in `train/common.py`.

- **Locator**: heatmap head at stride 4 on a 512 x 512 letterboxed photo, 4 landmarks (shoulder at the bitting edge, shoulder at the back, back at the tip, tip). Augmentation: scale, rotation in quarter turns plus jitter, translation, photometric jitter and, with `--crop-p`, random tight crops that cut off the bow or most of the frame.
- **Reader**: a U-Net that predicts the amodal outline of the blade in a canonical 768 x 320 strip where the blade height is 180 px. With `--two-face` a second channel predicts the far face, whose offset measures roll about the long axis. Training crops perturb the rectification so the reader does not depend on an exact crop. Real KeyNet crops (`--real`) supply 25% of each batch, with per-pixel weights; their far-face channel has zero weight.
- **Locator students**: `train_locator.py --encoder --width --teacher CKPT --distill W` mirrors the reader options (config.json beside the checkpoint, read by `models.load_locator`). A ConvNeXt-Nano student distilled on renders only lost real-photo accuracy (RESEARCH.md section 22).
- **Reader options added for v10 and students**: until v9 the synthetic training crops were sheared affine crops while the pipeline reads straight (orthogonal) crops; `--ortho` trains on straight crops. `--encoder` and `--width` (decoder channel multiplier) build a smaller reader and write `config.json` beside the checkpoint, which `models.load_reader` reads in `pipeline.py` and `export_onnx.py`. `--teacher CKPT --distill W` adds a loss toward the teacher's outline on every pixel, which covers the parts of real crops that the pseudo-labels leave unlabelled.

### Lineage

Steps, learning rates and data for v1 to v4 are reconstructed from the training logs (step counts, warmup and the cosine schedule), the eval logs (`runs/*/log.jsonl`) and file times. From v5 on they are the exact commands.

| Model | Start | Data | Steps, peak lr | Outcome |
|---|---|---|---|---|
| locator v1 | ImageNet | v1 (302 images) | short run | pipeline check |
| locator v2 | ImageNet | v1 (9,199 growing to 13,703) | 30,000, 5e-4 | shipped until November 29 |
| locator v3 | v2 | v1, v2_hand, v2_hand3, `--crop-p 0.5` | 10,000, 2e-4 | finds tight real crops, but grossly misses more held-out renders |
| **locator v4** | v3 | v1, v2_hand, v2_hand3, v2_hand4, `--crop-p 0.25` | 6,000, 1.5e-4 | previous shipped |
| **locator v5** | v4 | v1, v2_hand, v2_hand3, v2_hand4, v3_plated, `--crop-p 0.25` (+ `occlude_bow`, scale 0.5–1.25) | 6,000, 1.2e-4 | previous shipped; 33/34 located on held-out `real_web` test with zoomed locate |
| locator v6, v6b | v5 | render sets including `v5_american` | 6,000 and 3,000 | find the American neck, but KeyNet 96 to 97% (the shoulder moves on reverse-side Schlage photos); not shipped |
| **locator v6c** | v5 | v1, v2_hand, v2_hand3, v2_hand4, v3_plated, v5_american + `loc_pseudo` listed 6 times, `--crop-p 0.25` | 3,000, 6e-5 | **latest**; KeyNet 98.6%, `dev_american300` 97.0% given, web photos 26 of 56 given (from 24) |
| reader v1 | ImageNet | v1 (271 images) | 2,000 | pipeline check |
| reader v2 | ImageNet | v1 (9,185 growing to 13,984) | scheduled for 60,000 at 4e-4, stopped at 21,500; checkpoint at 20,000 | synthetic only |
| reader v3 | v2 | v1 + KeyNet pseudo-labels `pseudo_r1` (made with locator v2 and reader v2) | 12,000, 1.5e-4 | |
| reader v4 | v3 | v1 + KeyNet pseudo-labels `pseudo` (made with reader v3) | 12,000, 1.2e-4 | shipped until November 29 |
| **reader v5** | v4, head duplicated to 2 channels | v1, v2_hand, v2_hand3 + `pseudo`, `--two-face` | 12,000, 1.2e-4 | previous shipped; measures tilt |
| reader v6 | v5 | + v2_hand4 | 8,000, 8e-5 | better on renders, worse on every real photo that changed; dropped |
| reader v7 | v5 | + v3_plated (listed twice, so sampled twice as often) | 7,000, 8e-5 | reads plated keys, but traces past the tip on KeyNet; not shipped |
| **reader v8** | v5 | v1, v2_hand, v2_hand3, v3_plated + `pseudo_v2` (`--real-frac 0.35`, tip-background supervision + tip-band loss weight) | 7,000, 1.0e-4 | fixes tip overrun; KeyNet 96.5% auto / 96.5% given with locator v5 |
| reader v9 | v8 | + `v4_hard` (`--real-frac 0.35`) | 5,000, 6.0e-5 | previous shipped; KeyNet 96.7% auto / 96.7% given, `real_web` test 29.4% given (`KW1` 62.5%), `devtilt` 94.8% given |
| reader v10 | v9 | as v9, `--ortho` | 5,000, 6.0e-5 | BSides 9/9 and KeyNet 97.0%, but held-out `real_web` test 20.6% given (from 29.4%); not shipped |
| **reader s1** | ImageNet-12k ConvNeXt-Nano, decoder `--width 0.5` | as v9, `--ortho`, `--teacher` reader v9 | 20,000, 4e-4 | **latest**; half the size, 2.3x faster on CPU; KeyNet 98.4%, BSides 9/9, `real_web` test 26.5% given, `devtilt` 94.8% given |
| reader s2 | s1 | + `v5_american` | 5,000 | `dev_american300` 99.0% and KeyNet 98.9% with locator v6c, but web photos 23 of 56 given (from 26); not shipped |
| locator, reader atto | ImageNet | v1 | 30,000 and 26,000 | ConvNeXt-Atto for phones: equal on renders, 32 to 34% on real photos; dropped |

Rebuilding the shipped pair from scratch (paths relative to `train/`):

```bash
cd train
../.venv/bin/python train_locator.py --steps 30000 --bs 12 --out ../runs/locator_v2
../.venv/bin/python train_reader.py --steps 60000 --out ../runs/reader_v2          # stopped after the step-20000 checkpoint
../.venv/bin/python pseudo_keynet.py ../runs/locator_v2/best.pt ../runs/reader_v2/last.pt   # writes data/keynet/pseudo
../.venv/bin/python train_reader.py --resume ../runs/reader_v2/last.pt --real ../data/keynet/pseudo --steps 12000 --lr 1.5e-4 --warmup 200 --out ../runs/reader_v3
../.venv/bin/python pseudo_keynet.py ../runs/locator_v2/best.pt ../runs/reader_v3/last.pt
../.venv/bin/python train_reader.py --resume ../runs/reader_v3/last.pt --real ../data/keynet/pseudo --steps 12000 --lr 1.2e-4 --warmup 200 --out ../runs/reader_v4
../.venv/bin/python train_reader.py --two-face --init ../runs/reader_v4/last.pt --data ../data/synth/v1,../data/synth/v2_hand,../data/synth/v2_hand3 \
    --real ../data/keynet/pseudo --steps 12000 --lr 1.2e-4 --out ../runs/reader_v5
../.venv/bin/python train_locator.py --init ../runs/locator_v2/best.pt --data ../data/synth/v1,../data/synth/v2_hand,../data/synth/v2_hand3 \
    --crop-p 0.5 --steps 10000 --lr 2e-4 --out ../runs/locator_v3
../.venv/bin/python train_locator.py --init ../runs/locator_v3/last.pt --data ../data/synth/v1,../data/synth/v2_hand,../data/synth/v2_hand3,../data/synth/v2_hand4 \
    --crop-p 0.25 --steps 6000 --lr 1.5e-4 --out ../runs/locator_v4
../.venv/bin/python export_onnx.py --locator ../runs/locator_v4/last.pt --reader ../runs/reader_v5/last.pt --fp16   # into web/public/models
```

The shipped locator is locator v5 fine-tuned with American Lock renders and real KeyNet landmarks; the shipped reader is a distilled student of reader v9:

```
D=../data/synth/v1,../data/synth/v2_hand,../data/synth/v2_hand3,../data/synth/v3_plated,../data/synth/v4_hard
../.venv/bin/python train_reader.py --two-face --ortho --encoder convnext_nano.in12k --width 0.5 --teacher ../runs/reader_v9/last.pt \
    --data $D --real ../data/keynet/pseudo_v2 --real-frac 0.35 --steps 20000 --lr 4e-4 --out ../runs/reader_s1
LD_LOCATOR=../runs/locator_v5/last.pt ../.venv/bin/python pseudo_locator.py ../data/keynet/loc_pseudo
P=../data/keynet/loc_pseudo
../.venv/bin/python train_locator.py --init ../runs/locator_v5/last.pt \
    --data ../data/synth/v1,../data/synth/v2_hand,../data/synth/v2_hand3,../data/synth/v2_hand4,../data/synth/v3_plated,../data/synth/v5_american,$P,$P,$P,$P,$P,$P \
    --crop-p 0.25 --steps 3000 --lr 6e-5 --out ../runs/locator_v6c
../.venv/bin/python export_onnx.py --locator ../runs/locator_v6c/last.pt --reader ../runs/reader_s1/last.pt --fp16
```

Pseudo-labels (`train/pseudo_keynet.py`): for each fine-tuning photo the pipeline traces the edge, the exact spec outline of the known bitting is fitted to it, and only fits that pass a residual gate become labels. Pixels far from the fitted outline get zero weight.

A 12,000-step reader run takes about 1.75 h; the locator takes about 0.4 s per step. The reader's validation reports root-depth error in mm, the fraction of roots within half a depth step and, for two-face readers, the far-face offset error. These are render metrics. Whether a model shipped was always decided on real photos (BSides, KeyNet and the web development photos).

## Decoder

The decoder has no trained weights. It fits every catalog type to the traced edge with an exact search (`train/decode.py`, `train/dpdecode.py`; the browser port is `web/src/lib/decode.ts` and `dp.ts`). Its settings were tuned on development renders and development photos and frozen before held-out sets were scored, with one exception: the December 3 changes (blade tops in the final search, American Lock blade .300 in, locator v6c) were also chosen with the held-out web test photos in view (RESEARCH.md section 23), so those photos are no longer an untouched test. The decoder that ships is the one in the repository.

## Evaluation

```bash
cd train
# Cache the traced edges once per model pair; decoding then runs offline and in parallel.
LD_LOCATOR=../runs/locator_v4/last.pt LD_READER=../runs/reader_v5/last.pt ./eval_all.sh shipped devtilt devhand bsides realdev keynet
LD_CACHE_ONLY=1 ../.venv/bin/python cache_bench.py ../data/synth/big_clear_s100 ../runs/analysis/shipped/big_clear_s100 --locator ../runs/locator_v4/last.pt --reader ../runs/reader_v5/last.pt
# Per type: n, automatic exact and its 95% lower bound, physically equivalent, type given and its bound, per-cut accuracy, confusions.
../.venv/bin/python family_report.py ../runs/analysis/shipped/big_clear_s100 --rowcache
../.venv/bin/python calib_report.py ../runs/analysis/shipped/realdev --key-index ../data/real_web/index.json
../.venv/bin/python eval_photos.py PHOTO_DIR   # your own photos named FAMILY_BITTING_x.jpg
```

- "Exact" means the key type and every cut are right. "Type given" means the user picked or confirmed the key type. "Physically equivalent" counts an automatic answer of a different type that cuts the same key (within 0.015 inch in position and 0.008 inch in depth), such as Lockwood LW4 against Schlage SC1.
- `--rowcache` stores decoded rows keyed by a hash of `decode.py`, `dpdecode.py` and `catalog.json`, so any decoder change re-decodes everything and no stale result is reused. `--variants` evaluates decoder settings without editing the code.
- The 95% lower bounds are one-sided Clopper-Pearson. 59 of 59 is the smallest result whose bound clears 95%; 19 of 20 only shows 78%.
- `calib_report.py` reports coverage and error among accepted photos at each confidence tier. With `--key-index`, it also gives every physical key equal total weight across its photos, so a sequence of frames does not dominate. It rejects mixed development/test caches and unknown photo IDs. All counts describe the supplied cache, not necessarily the complete dataset. These are point estimates, not independent-photo confidence intervals.
- Browser parity: `train/export_parity.py` exports cached edges with Python's decodes, and `web/scripts/parity.ts` decodes them with the browser code. The automatic decode, the type-given decode and the confidence tier must all match.
- Decoder variants: `bench_decoder.py CACHE... --variants JSON [--per-family N]` scores settings (as `family_report.py --variants`) on the same cached edges in one worker pool, with gains and losses against the first variant and the share and errors of high-confidence results. Do not change `decode.py` or `dpdecode.py` on the machine while a run is in progress.
- Real-photo misses: `truth_fit.py PHOTO_DIR OUT_DIR` draws the photo with the four landmarks, the straightened crop with the true and decoded outlines on the cut gauge, and the traced edge, and says whether the truth fits worse (edge, datum or spec) or better (search); `datum_report.py CACHE...` lists the datum offset and depth-scale ratio each needs. `spec_fit.py CACHE... --families AM,AM5` rescales a type's blank and reports how well the labelled bitting fits and how many photos decode exactly at each scale; a right spec fits best at 1.
- Stamped codes: `stamp_data.py` (KeyNet head crops), `stamp_ocr.py` (PP-OCRv4 through RapidOCR, run from a separate environment with `rapidocr_onnxruntime`), `stamp_check.py CACHE OCR.json --tol 0.003` (accept a stamp only if it fits the traced edge).
- `LD_TTA=1` (every read) or `LD_TTA=final` (final read) averages the reader over four half-pixel crop shifts.
- Diagnostics: `oracle_decode.py` decodes the true outline in the pipeline's own crop (is it the decoder or the reader?), `reader_edge_error.py` and `station_bias.py` measure the traced edge, `tilt_oracle.py` decodes with the true tilt, `debug_one.py` plots one decode, and `analyze_failures.py` and `decoder_lab.py` slice KeyNet results by image property.
