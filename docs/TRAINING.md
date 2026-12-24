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

Long jobs ran as `systemd-run --user --unit=NAME -p MemoryMax=20G ...`, so that running out of memory kills one job and not the desktop session.

## Inputs that are not in the repository

- **Lighting and surfaces.** CC0 Poly Haven HDRIs and textures at 1k. The training pool (160 HDRIs, 254 textures) and the disjoint test pool (100 and 100) are listed in `data/assets/MANIFEST.txt` and `data/assets_test/MANIFEST.txt`:
  ```bash
  .venv/bin/python engine/fetch_assets.py --manifest data/assets/MANIFEST.txt data/assets
  .venv/bin/python engine/fetch_assets.py --manifest data/assets_test/MANIFEST.txt data/assets_test
  ```
- **KeyNet** (Zenodo 7749369, CC BY 4.0): 319 factory-cut Schlage SC1 keys, both faces, 512 x 512. Put `keynet.h5` (MD5 `812dbe9f046eebc12b4657aff5708253`) in `data/keynet/`, then run `cd train && ../.venv/bin/python prepare_keynet.py`. The split by physical key is fixed in `data/keynet/meta.json`: 135 keys (`test`) were used only to make pseudo-labels for fine-tuning, and 184 keys (`val`) for evaluation. The 184 were analysed repeatedly during development, so treat them as a development set, not a blind test.
- **Labelled online photos.** 234 photos with a stated bitting, from videos, posts and slides, used only for evaluation. The images belong to their creators and the labels are other people's key codes, so neither is published. `eval_photos.py` scores your own labelled photos.
- **Trained models.** Attached to the GitHub release (see the README), or rebuilt with the commands below.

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
- `REAL_SHAPE=0.9`: fraction of keys drawn with the shapes measured on photos of real keys (`engine/geometry.py`). Tips come to a point 0.30 to 0.56 blade heights above the back with a back bevel of 1.0 to 3.8 mm, Kwikset blades are 1.077 in long instead of .99, grooves are wide and run 1 to 9 mm past the shoulder before they taper out, some blades have a shallow milled step, American Lock necks have rounded corners, fillets and varying heights, and every key keeps a neck between the bow and the shoulder. Fingers are modelled with joints, creases, pores and a nail instead of plain ellipsoids. **Use it for new sets.** Without it (the default, which reproduces the sets below) every groove ends just behind the shoulder and every tip is blunt, and models learn those cues: locator v7 finds the shoulder on 97% of the old American Lock renders but on 43% of renders whose grooves and necks were corrected.
- `WIDE=1` (`render_wide`): the widest plausible variation, for training. Every catalog type equally often (60% of scenes) or a random spec; taller blanks (half the catalog keys, up to 10% taller with the cut roots unchanged); random keyway grooves (40%); any bow shape; 0 to 3 fingertips across the head, against the blade back or anywhere above the key; tweezers, touching keys, rings and other keys; texture pools, extra surfaces including graph and lined paper; HDRI strength 0.15 to 1.5, small hard lights (40%) and warm or cool tints; image long side 1280 to 1920 px at 4:3, 16:9 or 1:1; main, ultrawide (13 to 16 mm) or telephoto (45 to 120 mm) lenses; tilt up to 40 degrees; key length 0.2 to 0.95 of the frame; focus sometimes missed by 3 to 15%; exposure targets 0.5 to 0.92 or none. A view is kept only if the blade is inside the frame with at least 45 px per blade height, occluders cover at most `MAX_OCC_BLADE` (0.25) of the blade and `MAX_OCC_CUTS` (0.15) of the band holding the cuts, and no other key lies wholly in the frame with less than 15% of it hidden; otherwise the camera is redrawn (`CAM_RETRY`, 8). Its defaults (`EXTRA_ASSETS=1`, `SAMPLES=12,16,24` and the real-photo probabilities) can be overridden.
- `BRAND_HEADS=0.95` (with `WIDE=1`): probability that a key gets the head its brand usually has: the six-sided one with three spokes (`kwikset3`) or the stepped one (`schlage5`), with the proportions of real blanks. Off by default.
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
| `v9_am` | 1,461 | corrected shapes, American Lock: `WIDE=1 REAL_SHAPE=0.9 SAMPLES=8 AMERICAN=1 FAMILY_CYCLE=1 FAMILIES=AM5,AM5,AM`, 2 views per scene, from 20000000 (the first scenes use the default samples) |
| `v9_all` | 7,313 | corrected shapes, every type: `WIDE=1 REAL_SHAPE=0.9 SAMPLES=8`, 2 views per scene, from 20100000, 20300000 and 20500000; it grew while locator v8 and reader s4 trained (4,868 at the end) and was complete for reader s5 |
| `v10_am` | 1,128 | as `v9_am` with modelled fingers: `WIDE=1 REAL_SHAPE=0.95 SAMPLES=8 FINISH=0.1 COLOR_WEIGHT=2 AMERICAN=1 FAMILY_CYCLE=1 FAMILIES=AM5,AM5,AM`, 2 views per scene, from 24000000 (reader s5) |
| `v10_all` | 9,472 | as `v9_all` with modelled fingers: `WIDE=1 REAL_SHAPE=0.95 SAMPLES=8 FINISH=0.1 COLOR_WEIGHT=2` (`COLOR_WEIGHT`: how often keys are painted, 6 by default), 2 views per scene, from 24100000 and 24200000 (reader s5) |
| `v11_heads` | 7,640 | as `v10_all` with `BRAND_HEADS=0.95 AMERICAN=0.95 FAMILY_CYCLE=1`, mostly Kwikset, Schlage and American Lock types, 2 views per scene, from 26000000 (head v1) |
| `open_loc` | 62 | openly licensed photos (`licenses/training-photo-credits.md`) with the four landmarks marked by hand or checked by eye, in the label format of `pseudo_locator.py` |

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
- **Locator students**: `train_locator.py --encoder --width --teacher CKPT --distill W` mirrors the reader options (config.json beside the checkpoint, read by `models.load_locator`). A ConvNeXt-Nano student distilled on renders only lost real-photo accuracy.
- **Speed options**: both trainers use channels-last weights, `cudnn.benchmark`, fused AdamW and pinned batches; `--compile` runs the model (and teacher) through `torch.compile` (needs the Python headers, `python3.13-dev`). Training is GPU-bound: the data loaders supply 2 to 3 times what the GPU consumes.
- **Degradation** (`--degrade P`, both models, `common.degrade`): with probability P a training photo or crop is downscaled, sharpened (edge halos), chroma subsampled and compressed as JPEG or WebP, sometimes after motion blur, as phones and video sites process photos. The locator's version reduces the long side to 200 to 800 px first.
- **Edge-position loss** (`--edge-w W`, reader, `train_reader.edge_loss`): adds the position error in pixels of the near face's top and bottom edge in each column, where BCE and Dice score pixels. At 0.1 it lost real-photo accuracy, so the shipped reader does not use it.
- **Reader options added for v10 and students**: until v9 the synthetic training crops were sheared affine crops while the pipeline reads straight (orthogonal) crops; `--ortho` trains on straight crops. `--encoder` and `--width` (decoder channel multiplier) build a smaller reader and write `config.json` beside the checkpoint, which `models.load_reader` reads in `pipeline.py` and `export_onnx.py`. `--teacher CKPT --distill W` adds a loss toward the teacher's outline on every pixel, which covers the parts of real crops that the pseudo-labels leave unlabelled.

### Lineage

Steps, learning rates and data for v1 to v4 are reconstructed from the training logs (step counts, warmup and the cosine schedule), the eval logs (`runs/*/log.jsonl`) and file times. From v5 on they are the exact commands.

| Model | Start | Data | Steps, peak lr | Outcome |
|---|---|---|---|---|
| locator v2 | ImageNet | v1 (9,199 growing to 13,703) | 30,000, 5e-4 | shipped until November 29 |
| locator v3 | v2 | v1, v2_hand, v2_hand3, `--crop-p 0.5` | 10,000, 2e-4 | finds tight real crops, but grossly misses more held-out renders |
| **locator v4** | v3 | v1, v2_hand, v2_hand3, v2_hand4, `--crop-p 0.25` | 6,000, 1.5e-4 | previous shipped |
| **locator v5** | v4 | v1, v2_hand, v2_hand3, v2_hand4, v3_plated, `--crop-p 0.25` (+ `occlude_bow`, scale 0.5–1.25) | 6,000, 1.2e-4 | previous shipped; 33/34 located on held-out `real_web` test with zoomed locate |
| **locator v6c** | v5 | v1, v2_hand, v2_hand3, v2_hand4, v3_plated, v5_american + `loc_pseudo` listed 6 times, `--crop-p 0.25` | 3,000, 6e-5 | previous shipped; KeyNet 98.6%, `dev_american300` 97.0% given, web photos 26 of 56 given (from 24) |
| **locator v7** | v6c | as v6c + v6_wild, `loc_pseudo` listed 12 times, `--degrade 0.3` | 6,000, 6e-5 | previous shipped (v1.2.0); KeyNet 98.6% with reader s1, `dev_wild` 83.3% given (from 76.0%) |
| reader v2 | ImageNet | v1 (9,185 growing to 13,984) | scheduled for 60,000 at 4e-4, stopped at 21,500; checkpoint at 20,000 | synthetic only |
| reader v3 | v2 | v1 + KeyNet pseudo-labels `pseudo_r1` (made with locator v2 and reader v2) | 12,000, 1.5e-4 | |
| reader v4 | v3 | v1 + KeyNet pseudo-labels `pseudo` (made with reader v3) | 12,000, 1.2e-4 | shipped until November 29 |
| **reader v5** | v4, head duplicated to 2 channels | v1, v2_hand, v2_hand3 + `pseudo`, `--two-face` | 12,000, 1.2e-4 | previous shipped; measures tilt |
| **reader v8** | v5 | v1, v2_hand, v2_hand3, v3_plated + `pseudo_v2` (`--real-frac 0.35`, tip-background supervision + tip-band loss weight) | 7,000, 1.0e-4 | fixes tip overrun; KeyNet 96.5% auto / 96.5% given with locator v5 |
| reader v9 | v8 | + `v4_hard` (`--real-frac 0.35`) | 5,000, 6.0e-5 | previous shipped; KeyNet 96.7% auto / 96.7% given, `real_web` test 29.4% given (`KW1` 62.5%), `devtilt` 94.8% given |
| **reader s1** | ImageNet-12k ConvNeXt-Nano, decoder `--width 0.5` | as v9, `--ortho`, `--teacher` reader v9 | 20,000, 4e-4 | previous shipped; half the size, 2.3x faster on CPU; KeyNet 98.4%, `real_web` test 26.5% given, `devtilt` 94.8% given |
| **reader s3b** | s1 | as s1 + v5_american, v6_wild, `--distill 1.0 --degrade 0.25` | 8,000, 8e-5 | previous shipped (v1.2.0); with locator v7: KeyNet 99.2%, web photos 32 of 56 given (from 26), `dev_wild` 88.0% given |
| **locator v8** | v7 | v1, v2_hand3, v3_plated, v6_wild, `v9_am` listed 10 times, `v9_all` 14, `loc_pseudo` 12, `open_loc` 40, `--crop-p 0.25 --degrade 0.3 --bs 14` | 12,000, 1e-4 | **shipped** (v1.4.0); right shoulder on 20 of 44 real photos v7 failed on (v7: 2) |
| reader s4 | s3b | v2_hand3, v3_plated, v6_wild, `v9_am` listed 7 times, `v9_all` 16, `--teacher` s3b `--distill 0.3 --degrade 0.3 --real-frac 0.3` | 14,000, 1e-4 | with locator v8: online development photos 32.3% auto / 42.1% given, KeyNet 98.6% |
| **reader s4b** | 70% s3b + 30% s4 (`blend.py`) | | | previous shipped (v1.4.0); with locator v8 and the longer Kwikset blade: online development photos 37.2% / 43.3% (from 30.5% / 37.2%), test photos 32.9% / 41.4% (from 30.0% / 40.0%), KeyNet 99.2%, `dev_wild` 82.5% / 91.5% |
| **reader s5** | s4 | v3_plated, v6_wild, `v9_am` listed 4 times, `v9_all` 5, `v10_am` 5, `v10_all` 7, `--teacher` s3b `--distill 0.15 --degrade 0.35 --real-frac 0.25` | 24,000, 1.2e-4 | **shipped** (v1.5.0); with locator v8 and the soft adjacent-cut limit: online development photos 39.6% / 47.0% (from 37.2% / 43.3%), test photos 41.4% / 52.9% (from 32.9% / 41.4%), KeyNet 98.9%, `dev_wild` 87.5% / 94.8% |
| **head v1** | ImageNet ConvNeXt-Atto (`head.py`) | v11_heads, v10_am 1,000, v9_am 600, v10_all 5,000, `loc_pseudo` | 5,000, 3e-4 | **shipped** (v1.6.0); names the key's head (Kwikset, Schlage, American Lock, other) on 139 of 171 online development photos and all 368 KeyNet photos |
| locator t6, reader t6 | v8, s5 | as v8 and s5 with v11_heads added | 10,000, 8e-5 and 16,000, 8e-5 | not shipped: better on renders (220 of 270 with the type given, from 200), worse on the online development photos (80 of 171 together, from 99), also when averaged with the models they started from |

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

The shipped locator is locator v5 fine-tuned with American Lock renders and real KeyNet landmarks (v6c), then with real-photo conditions (v7); the shipped reader is a distilled student of reader v9 (s1), fine-tuned the same way (s3b). Both were then fine-tuned on renders with corrected key shapes (v8, s4), and the reader was blended with the one it started from (s4b, v1.4.0). The shipped reader (s5) continues from s4 on more of those renders, this time with modelled fingers, and is not blended:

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
N=$S/v9_am; A=$S/v9_all; O=../data/open_loc; rep() { for i in $(seq $1); do printf ",$2"; done; }
../.venv/bin/python train_locator.py --init ../runs/locator_v7/last.pt \
    --data $S/v1,$S/v2_hand3,$S/v3_plated,$S/v6_wild$(rep 10 $N)$(rep 14 $A)$(rep 12 $P)$(rep 40 $O) \
    --crop-p 0.25 --degrade 0.3 --steps 12000 --lr 1e-4 --bs 14 --out ../runs/locator_v8
../.venv/bin/python train_reader.py --two-face --ortho --encoder convnext_nano.in12k --width 0.5 --init ../runs/reader_s3b/last.pt \
    --teacher ../runs/reader_s3b/last.pt --distill 0.3 --data $S/v2_hand3,$S/v3_plated,$S/v6_wild$(rep 7 $N)$(rep 16 $A) \
    --real ../data/keynet/pseudo_v2 --real-frac 0.3 --degrade 0.3 --steps 14000 --lr 1e-4 --bs 12 --out ../runs/reader_s4
../.venv/bin/python blend.py ../runs/reader_s3b/last.pt ../runs/reader_s4/last.pt 0.3 ../runs/reader_s4b
N2=$S/v10_am; A2=$S/v10_all
../.venv/bin/python train_reader.py --two-face --ortho --encoder convnext_nano.in12k --width 0.5 --init ../runs/reader_s4/last.pt \
    --teacher ../runs/reader_s3b/last.pt --distill 0.15 --data $S/v3_plated,$S/v6_wild$(rep 4 $N)$(rep 5 $A)$(rep 5 $N2)$(rep 7 $A2) \
    --real ../data/keynet/pseudo_v2 --real-frac 0.25 --degrade 0.35 --steps 24000 --lr 1.2e-4 --bs 12 --out ../runs/reader_s5
../.venv/bin/python export_onnx.py --locator ../runs/locator_v8/last.pt --reader ../runs/reader_s5/last.pt --fp16
../.venv/bin/python head.py train ../runs/head_v1 --data $S/v11_heads,$S/v10_am:1000,$S/v9_am:600,$S/v10_all:5000,$P --steps 5000 --seed 1
../.venv/bin/python head.py export ../runs/head_v1/last.pt ../web/public/models/head.onnx
```

Pseudo-labels (`train/pseudo_keynet.py`): for each fine-tuning photo the pipeline traces the edge, the exact spec outline of the known bitting is fitted to it, and only fits that pass a residual gate become labels. Pixels far from the fitted outline get zero weight.

A 12,000-step reader run takes about 1.75 h; the locator takes about 0.4 s per step. The reader's validation reports root-depth error in mm, the fraction of roots within half a depth step and, for two-face readers, the far-face offset error. These are render metrics. Whether a model shipped was always decided on real photos (KeyNet and the online development photos).

## Decoder

The decoder has no trained weights. It fits every catalog type to the traced edge with an exact search (`train/decode.py`, `train/dpdecode.py`; the browser port is `web/src/lib/decode.ts` and `dp.ts`). Its settings were tuned on development renders and development photos and frozen before held-out sets were scored, with one exception: the December 3 changes (blade tops in the final search, American Lock blade .300 in, locator v6c) were also chosen with the held-out web test photos in view, so those photos are no longer an untouched test. The stronger Weiser prior of December 15 was priced on the Weiser and Kwikset renders of `dev_wild`. Codes that break a maker's adjacent-cut limit (MACS) are allowed at a small fit penalty (`dpdecode.DP_OVER`, 0.003 per depth step), because some real keys do. Among the codes the search finds, `train/rank.py` picks the most probable one: on real photos the shape of the cuts fits the right code to about a tenth of a depth step, and what goes wrong is the depth scale and slight slopes, so those are scored separately. The decoder that ships is the one in the repository.

## Evaluation

```bash
cd train
# Cache the traced edges once per model pair; decoding then runs offline and in parallel.
LD_LOCATOR=../runs/locator_v4/last.pt LD_READER=../runs/reader_v5/last.pt ./eval_all.sh shipped devtilt devhand realdev keynet
LD_CACHE_ONLY=1 ../.venv/bin/python cache_bench.py ../data/synth/big_clear_s100 ../runs/analysis/shipped/big_clear_s100 --locator ../runs/locator_v4/last.pt --reader ../runs/reader_v5/last.pt
# Per type: n, automatic exact and its 95% lower bound, physically equivalent, type given and its bound, per-cut accuracy, confusions.
../.venv/bin/python family_report.py ../runs/analysis/shipped/big_clear_s100 --rowcache
../.venv/bin/python eval_photos.py PHOTO_DIR   # your own photos named FAMILY_BITTING_x.jpg
```

- "Exact" means the key type and every cut are right. "Type given" means the user picked or confirmed the key type. "Physically equivalent" counts an automatic answer of a different type that cuts the same key (within 0.015 inch in position and 0.008 inch in depth), such as Lockwood LW4 against Schlage SC1.
- The exact search runs in C (`train/dpcore.c`, compiled on first use with `cc -march=native` into `~/.cache/lockdecoder`), with identical results to the numba version it falls back to without a compiler. One call covers a whole grid of alignments, which makes a decode about 2.5 times faster than one call per alignment. `LD_NATIVE=0` turns it off.
- `--rowcache` stores decoded rows keyed by a hash of `decode.py`, `dpdecode.py`, `rank.py` and `catalog.json`, so any decoder change re-decodes everything and no stale result is reused. `--variants` evaluates decoder settings without editing the code.
- The 95% lower bounds are one-sided Clopper-Pearson. 59 of 59 is the smallest result whose bound clears 95%; 19 of 20 only shows 78%.
- Browser parity: `train/export_parity.py` exports cached edges with Python's decodes, and `web/scripts/parity.ts` decodes them with the browser code. The automatic decode, the type-given decode, the confidence tier and the probability must all match.
- Real-photo comparisons: `eval_report.py ROWS... [--vs ROWS...] [--kh-splits train,val] [--by-type] [--tiers]` reads the per-photo rows of `bench_decoder.py --rows`. It gives exact accuracy per set (and per type) with 95% intervals that resample whole sources (a video, post or listing; both faces of a KeyNet key), and with `--vs` a paired comparison: the photos only one model reads exactly, a paired cluster-bootstrap interval for the difference and an exact McNemar p-value. `--kh-splits` selects splits of the unpublished labelled photos.
- Ranking and confidence: `fit_rank.py tables OUT.pkl CACHE...` decodes cached edges and keeps the features of every candidate code (`rank.py`); `fit_rank.py fit TABLES... --head HEADS.npz` learns the weights as a conditional logit and reports accuracy on photos from sources the weights have not seen, ten folds grouped by source. Weights of error terms are kept from turning positive. It prints the weights for `rank.py` and `rank.ts`, and tier thresholds on the resulting probability for `decode.py` and `decode.ts`. Grouped folds do not protect against choosing features on the same photos: for v1.6.0 they promised 50% automatic on the development photos (from 38%) and about 58% with the type given (from 46%), while the photos kept out of development went from 41% to 49% and from 53% to 54%. The head counts as one likelihood with a floor (`rank.HEAD_FLOOR`), since copies come with off-brand heads.
- Decoder variants: `bench_decoder.py CACHE... --variants JSON [--per-family N]` scores settings (as `family_report.py --variants`) on the same cached edges in one worker pool, with gains and losses against the first variant and the share and errors of high-confidence results. Do not change `decode.py` or `dpdecode.py` on the machine while a run is in progress.
- Real-photo misses: `truth_fit.py PHOTO_DIR OUT_DIR` draws the photo with the four landmarks, the straightened crop with the true and decoded outlines on the cut gauge, and the traced edge, and says whether the truth fits worse (edge, datum or spec) or better (search).
- Stamped codes: `stamp_data.py` (KeyNet head crops), `stamp_ocr.py` (PP-OCRv4 through RapidOCR, run from a separate environment with `rapidocr_onnxruntime`), `stamp_check.py CACHE OCR.json --tol 0.003` (accept a stamp only if it fits the traced edge).
- `LD_TTA=1` (every read) or `LD_TTA=final` (final read) averages the reader over four half-pixel crop shifts.
