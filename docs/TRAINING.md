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

The BSides photo, one real worn Schlage SC1 held in the fingers at 8160 px, is a personal photo and is not in the repository. `train/cache_photos.py pxl` reads it from `data/photos/bsides_<type>_<bitting>.jpg` and evaluates it at 9 sizes from 1400 to 8160 px. These are views of one key, not independent evidence.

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
- Real-photo conditions, each a probability per scene drawn from its own random stream (off by default): `TWEEZERS` (tweezers gripping the head, or across the blade back no further than 0.35 blade heights, with the key lifted), `TOUCH_KEYS` (another key touching or overlapping the tip or the back near it, on top clear of the cuts or underneath), `BG_EXTRA` (felt, cloth, cutting mat, printed paper, glossy surface or a palm instead of the drawn surface), `FINISH` (printed patterns with bright milled faces, worn plating, patina or grime) and `FINGER_BACK` (a thumb against the blade back in handheld scenes, 0.2 by default).
- `EXTRA_ASSETS=1`: adds a third CC0 pool, disjoint from the training and test pools (300 HDRIs, indoor and studio first, and 476 surface textures): `.venv/bin/python engine/fetch_assets.py --extra data/assets_extra 300 482`, listed in `data/assets_extra/MANIFEST.txt`.
- `WIDE=1` (`render_wide`): the widest plausible variation, for training. Every catalog type equally often (60% of scenes) or a random spec; taller blanks (half the catalog keys, up to 10% taller with the cut roots unchanged); random keyway grooves (40%); any bow shape; 0 to 3 fingertips across the head, against the blade back or anywhere above the key; tweezers, touching keys, rings and other keys; texture pools, extra surfaces including graph and lined paper; HDRI strength 0.15 to 1.5, small hard lights (40%) and warm or cool tints; image long side 1280 to 1920 px at 4:3, 16:9 or 1:1; main, ultrawide (13 to 16 mm) or telephoto (45 to 120 mm) lenses; tilt up to 40 degrees; key length 0.2 to 0.95 of the frame; focus sometimes missed by 3 to 15%; exposure targets 0.5 to 0.92 or none. A view is kept only if the blade is inside the frame with at least 45 px per blade height, occluders cover at most `MAX_OCC_BLADE` (0.25) of the blade and `MAX_OCC_CUTS` (0.15) of the band holding the cuts, and no other key lies wholly in the frame with less than 15% of it hidden; otherwise the camera is redrawn (`CAM_RETRY`, 8). Its defaults (`EXTRA_ASSETS=1`, `SAMPLES=12,16,24` and the real-photo probabilities) can be overridden.
- `SAMPLES` (Cycles samples drawn per scene, default `24,32,48`). Exposure is set on the finished render rather than from preview renders, and render data persists between a scene's views; together these make a view about 1.7 times faster with identical labels (exposures differ slightly, because metering now uses the final image).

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
| `v6_wild` | 29,499 | real-photo conditions, 2 views per scene, `EXTRA_ASSETS=1 TWEEZERS=0.2 TOUCH_KEYS=0.25 BG_EXTRA=0.3 FINISH=0.2 PLATED=0.15 AMERICAN=0.85` with six recipes: `HANDHELD=1 TILT_MAX=30 LENS=22,30 TILT_AXIS=long FINGER_BACK=0.35` from 13000000 and 13500000, `HANDHELD=1 TILT_MAX=30 LENS=22,30 FINGER_BACK=0.35` from 13100000, `HANDHELD=1 TILT_MAX=20 FINGER_BACK=0.35` from 13200000, the default preset from 13300000 and `RENDER_PRESET=clear SPAN_MIN=0.3 TILT_MAX=15` from 13400000 (used by locator v7 and reader s3b) |
| `v7_wide` | 58,841 | `WIDE=1`, 2 views per scene, 4 workers from 15000000, 15100000, 15200000 and 15300000 (fine-tuning tests of section 25; not used by a shipped model) |

Development sets (training assets, never trained on): `dev18` (720, 40 per type), `dev_clear` (400), `dev_hand` (430), `dev_tilt` (540, long-axis tilt 0 to 35 degrees) `clear_v1` (245, the first clear benchmark), and `dev_american` (200, seed 11500000) and `dev_american300` (200, seed 11600000, after the American blade height changed to .300 in), both `AMERICAN=0.85 HANDHELD=1 FAMILY_CYCLE=1 FAMILIES=AM,AM5` with the held-out assets. `dev_wide` (600, seed 16000000, 31 or 32 per type) is `WIDE=1 FAMILY_CYCLE=1` with the held-out assets. `dev_wild` (400, seed 14000000, 21 or 22 per type) has the real-photo conditions turned up, with the held-out assets: `ASSET_DIR=data/assets_test TWEEZERS=0.35 TOUCH_KEYS=0.4 BG_EXTRA=0.4 FINISH=0.3 FINGER_BACK=0.35 HANDHELD=1 TILT_MAX=20 LENS=22,30 FAMILY_CYCLE=1`.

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
- **Speed options**: both trainers use channels-last weights, `cudnn.benchmark`, fused AdamW and pinned batches; `--compile` runs the model (and teacher) through `torch.compile` (needs the Python headers, `python3.13-dev`). Training is GPU-bound: the data loaders supply 2 to 3 times what the GPU consumes.
- **Degradation** (`--degrade P`, both models, `common.degrade`): with probability P a training photo or crop is downscaled, sharpened (edge halos), chroma subsampled and compressed as JPEG or WebP, sometimes after motion blur, as phones and video sites process photos. The locator's version reduces the long side to 200 to 800 px first.
- **Edge-position loss** (`--edge-w W`, reader, `train_reader.edge_loss`): adds the position error in pixels of the near face's top and bottom edge in each column, where BCE and Dice score pixels. At 0.1 it lost real photos (RESEARCH.md section 30).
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
| **locator v6c** | v5 | v1, v2_hand, v2_hand3, v2_hand4, v3_plated, v5_american + `loc_pseudo` listed 6 times, `--crop-p 0.25` | 3,000, 6e-5 | previous shipped; KeyNet 98.6%, `dev_american300` 97.0% given, web photos 26 of 56 given (from 24) |
| **locator v7** | v6c | as v6c + v6_wild, `loc_pseudo` listed 12 times, `--degrade 0.3` | 6,000, 6e-5 | **shipped** (v1.2.0); KeyNet 98.6% with reader s1, `dev_wild` 83.3% given (from 76.0%) |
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
| **reader s1** | ImageNet-12k ConvNeXt-Nano, decoder `--width 0.5` | as v9, `--ortho`, `--teacher` reader v9 | 20,000, 4e-4 | previous shipped; half the size, 2.3x faster on CPU; KeyNet 98.4%, BSides 9/9, `real_web` test 26.5% given, `devtilt` 94.8% given |
| reader s2 | s1 | + `v5_american` | 5,000 | `dev_american300` 99.0% and KeyNet 98.9% with locator v6c, but web photos 23 of 56 given (from 26); not shipped |
| reader s3 | s1 | as s1 + v5_american, v6_wild, `--distill 0.5 --degrade 0.35` | 10,000, 1.5e-4 | KeyNet 99.5% and `dev_wild` 89.5% given with locator v7, but misplaces the blade back on some flat photos (graph-paper slides) and loses web test photos; not shipped |
| **reader s3b** | s1 | as s1 + v5_american, v6_wild, `--distill 1.0 --degrade 0.25` | 8,000, 8e-5 | **shipped** (v1.2.0); with locator v7: KeyNet 99.2%, web photos 32 of 56 given (from 26), `dev_wild` 88.0% given |
| locator kh1 | v7 | same render sets as reader kh1 + Keyharvest locator pseudo-labels (45 training and 24 validation records listed 6 times), `--teacher v7 --distill 0.5 --crop-p 0.25 --degrade 0.3` | 6,000, 4e-5 | shipped in v1.3.0, then withdrawn (no gain on unseen sources; trained on photos that are not openly licensed); with reader kh1: KeyNet 99.5%, keyharvest test 16.7% auto / 33.3% given (from 8.3% / 16.7%), web test 41.2% / 58.8% (from 41.2% / 61.8%) |
| reader kh1 | s3b | as s3b with `v1, v2_hand, v3_plated, v5_american, v6_wild`, `--teacher s3b --distill 0.5`, `--real` = `pseudo_v2` + keyharvest reader pseudo-labels (45 crops listed 4 times), `--real-frac 0.35 --degrade 0.25` | 8,000, 6e-5 | shipped in v1.3.0, then withdrawn; with locator kh1: keyharvest val 28.6% / 47.6% (from 19.0% / 33.3%), test 16.7% / 33.3% (from 8.3% / 16.7%) |
| reader kh2 | s3b | full render mix (`v1, v2_hand, v2_hand3, v3_plated, v4_hard, v5_american, v6_wild`), `--distill 1.0`, keyharvest labels with per-column weights (52 crops) | 8,000, 6e-5 | evaluated with locator kh1 (keyharvest test 27.8% given, web test 50.0% given); not shipped |
| reader c1 | s3b | as s3b (`v1, v2_hand, v2_hand3, v3_plated, v4_hard, v5_american, v6_wild`, `--teacher` reader v9 `--distill 1.0 --degrade 0.25`, `pseudo_v2` at `--real-frac 0.35`) | 8,000, 6e-5 | control for e1; DEV photos 28.7% auto / 36.6% given (s3b 28.0% / 37.2%), KeyNet 99.5%; not shipped (RESEARCH.md section 30) |
| reader e1 | s3b | as c1, `--edge-w 0.1` | 8,000, 6e-5 | DEV photos 22.6% / 31.1%, KeyNet 99.5%; not shipped |
| locator, reader w25 to w100L | v7, s3b | as v7 and s3b + 25%, 50% or 100% of `v7_wide` | 6,000 and 8,000 (w100L: 12,000 and 16,000) | within a few real photos of v7 + s3b either way; not shipped (RESEARCH.md section 25) |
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

The shipped locator is locator v5 fine-tuned with American Lock renders and real KeyNet landmarks (v6c), then with real-photo conditions (v7); the shipped reader is a distilled student of reader v9 (s1), fine-tuned the same way (s3b):

```
D=../data/synth/v1,../data/synth/v2_hand,../data/synth/v2_hand3,../data/synth/v3_plated,../data/synth/v4_hard
../.venv/bin/python train_reader.py --two-face --ortho --encoder convnext_nano.in12k --width 0.5 --teacher ../runs/reader_v9/last.pt \
    --data $D --real ../data/keynet/pseudo_v2 --real-frac 0.35 --steps 20000 --lr 4e-4 --out ../runs/reader_s1
LD_LOCATOR=../runs/locator_v5/last.pt ../.venv/bin/python pseudo_locator.py ../data/keynet/loc_pseudo
P=../data/keynet/loc_pseudo
../.venv/bin/python train_locator.py --init ../runs/locator_v5/last.pt \
    --data ../data/synth/v1,../data/synth/v2_hand,../data/synth/v2_hand3,../data/synth/v2_hand4,../data/synth/v3_plated,../data/synth/v5_american,$P,$P,$P,$P,$P,$P \
    --crop-p 0.25 --steps 3000 --lr 6e-5 --out ../runs/locator_v6c
S=../data/synth; PP=$P,$P,$P,$P,$P,$P,$P,$P,$P,$P,$P,$P
../.venv/bin/python train_locator.py --init ../runs/locator_v6c/last.pt \
    --data $S/v1,$S/v2_hand,$S/v2_hand3,$S/v2_hand4,$S/v3_plated,$S/v5_american,$S/v6_wild,$PP \
    --crop-p 0.25 --degrade 0.3 --steps 6000 --lr 6e-5 --out ../runs/locator_v7
../.venv/bin/python train_reader.py --two-face --ortho --encoder convnext_nano.in12k --width 0.5 --init ../runs/reader_s1/last.pt \
    --teacher ../runs/reader_v9/last.pt --distill 1.0 --data $S/v1,$S/v2_hand,$S/v2_hand3,$S/v3_plated,$S/v4_hard,$S/v5_american,$S/v6_wild \
    --real ../data/keynet/pseudo_v2 --real-frac 0.35 --degrade 0.25 --steps 8000 --lr 8e-5 --out ../runs/reader_s3b
../.venv/bin/python export_onnx.py --locator ../runs/locator_v7/last.pt --reader ../runs/reader_s3b/last.pt --fp16
```

Pseudo-labels (`train/pseudo_keynet.py`): for each fine-tuning photo the pipeline traces the edge, the exact spec outline of the known bitting is fitted to it, and only fits that pass a residual gate become labels. Pixels far from the fitted outline get zero weight.

`train/pseudo_keyharvest.py` writes reader crops and locator labels for records that pass a model-based fit check. This is not verification of the source labels; the label review is in `data/keyharvest/manifest.jsonl` (`review`, `use`), and only records whose `use` is `train` get training labels. The split keeps every record that shares a source, key ID, stated key or photo hash together, and `--eval-dirs` writes the evaluation folders.

**v1.3.0 split caveat:** The locator loader assigns splits from filenames, and the v1.3.0 label writer saved each locator label under the file number after the one it checked, so all 24 accepted validation records ended up in the locator's training pool (fixed since). Its split also let sources span splits. Treat its keyharvest scores as development results; RESEARCH.md section 29 scores it on test records from unseen sources.

A 12,000-step reader run takes about 1.75 h; the locator takes about 0.4 s per step. The reader's validation reports root-depth error in mm, the fraction of roots within half a depth step and, for two-face readers, the far-face offset error. These are render metrics. Whether a model shipped was always decided on real photos (BSides, KeyNet and the web development photos).

## Decoder

The decoder has no trained weights. It fits every catalog type to the traced edge with an exact search (`train/decode.py`, `train/dpdecode.py`; the browser port is `web/src/lib/decode.ts` and `dp.ts`). Its settings were tuned on development renders and development photos and frozen before held-out sets were scored, with one exception: the December 3 changes (blade tops in the final search, American Lock blade .300 in, locator v6c) were also chosen with the held-out web test photos in view (RESEARCH.md section 23), so those photos are no longer an untouched test. The stronger Weiser prior of December 15 was priced on the Weiser and Kwikset renders of `dev_wild` (RESEARCH.md section 30). The decoder that ships is the one in the repository.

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
- Real-photo comparisons: `eval_report.py ROWS... [--vs ROWS...] [--kh-splits train,val] [--by-type] [--tiers]` reads the per-photo rows of `bench_decoder.py --rows`. It gives exact accuracy per set (and per type) with 95% intervals that resample whole sources (a video, post or listing; both faces of a KeyNet key), and with `--vs` a paired comparison: the photos only one model reads exactly, a paired cluster-bootstrap interval for the difference and an exact McNemar p-value. Keyharvest rows are kept only for the listed splits and when the manifest `use` is not `exclude`.
- Confidence tiers: `calibrate.py ROWS... --kh-splits train,val` fits `decode.confidence`, a logistic model of "the automatic reading is exact" on four features (log fit error, log smallest cut or bitting margin, log gap to the next key type, log resolution), with five-fold cross-validation grouped by source. The tier thresholds are set on the real photos (KeyNet only reports and gets a quarter weight in the fit). It prints the coefficients and thresholds for `decode.py` and `decode.ts`, a risk-coverage table and the cross-validated tiers.
- Decoder variants: `bench_decoder.py CACHE... --variants JSON [--per-family N]` scores settings (as `family_report.py --variants`) on the same cached edges in one worker pool, with gains and losses against the first variant and the share and errors of high-confidence results. Do not change `decode.py` or `dpdecode.py` on the machine while a run is in progress.
- Real-photo misses: `truth_fit.py PHOTO_DIR OUT_DIR` draws the photo with the four landmarks, the straightened crop with the true and decoded outlines on the cut gauge, and the traced edge, and says whether the truth fits worse (edge, datum or spec) or better (search); `datum_report.py CACHE...` lists the datum offset and depth-scale ratio each needs. `spec_fit.py CACHE... --families AM,AM5` rescales a type's blank and reports how well the labelled bitting fits and how many photos decode exactly at each scale; a right spec fits best at 1.
- Unlabelled photos: `web_pseudo.py` (cache, then `stamp_ocr.py`, select, labels) writes locator and reader labels for photos whose stamped code fits the traced edge for one physical key; see RESEARCH.md section 26.
- Labelled real photos: `pseudo_keyharvest.py MANIFEST IMAGE_DIR OUT_DIR [--only train,val] [--col-tol 0.02] [--eval-dirs]` writes reader crops (`reader_train`, `reader_val`, `reader_test`), locator labels (`loc`) and, with `--eval-dirs`, `eval_train/`, `eval_val/` and `eval_test/` for `eval_photos.py`. See the split caveat above.
- Stamped codes: `stamp_data.py` (KeyNet head crops), `stamp_ocr.py` (PP-OCRv4 through RapidOCR, run from a separate environment with `rapidocr_onnxruntime`), `stamp_check.py CACHE OCR.json --tol 0.003` (accept a stamp only if it fits the traced edge).
- `LD_TTA=1` (every read) or `LD_TTA=final` (final read) averages the reader over four half-pixel crop shifts.
- Diagnostics: `oracle_decode.py` decodes the true outline in the pipeline's own crop (is it the decoder or the reader?), `reader_edge_error.py` and `station_bias.py` measure the traced edge, `tilt_oracle.py` decodes with the true tilt, `debug_one.py` plots one decode, and `analyze_failures.py` and `decoder_lab.py` slice KeyNet results by image property.
