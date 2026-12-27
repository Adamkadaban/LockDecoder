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
- **Labelled online photos.** Photos with a stated bitting, from videos, posts, listings and shops, used only for evaluation: 171 for development, 29 from Reddit and shop listings that the fits were checked on, 71 kept out of development since v1.2.0, 98 collected for v1.7.0, which joined the development photos after one blind test, and 48 collected after that for the final test. The images belong to their creators and the labels are other people's key codes, so neither is published. All 417 labels were checked by eye. For 303 of them (217 development, 86 test) the labelled cuts were drawn on the straightened blade, with 40 false labels mixed in unmarked: 39 of these were found, all but one single-step error, and no true one was mistaken for false after a close-up. One label was wrong and one stays unclear, both in the test set. The other 114, which the decoder misreads, were looked at singly: among the 81 development photos the code can be read in the photo or the same key is confirmed in another one on 37, 26 rest on what the source says, and 18 are unclear or guesses; none of the 33 test ones was found wrong. `fit_rank.py --uncertain` counts doubtful labels for half: these 18 and 14 others. `evaluate.py` scores your own labelled photos.
- **Openly licensed photos.** 1,004 photos of keys from Wikimedia Commons, LockWiki, Flickr, Open Images, CommonCatalog, ORBIT, uCO3D and others. They carry no codes, so they can only teach where a key's outline is. The ones used are credited in `licenses/training-photo-credits.md`.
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
- `REAL_BLANK=1` (share of scenes; turns on `WIDE`): keys built like real ones (`engine/blanks.py`, `engine/realblank.py`) instead of plates with grooves. Blades are milled over their whole length to a keyway cross-section, so where the cuts sit they are 0.8 to 1.6 mm thick and set back from one or both faces, and the cutters lift out along an arc behind the shoulder. Kwikset, Schlage (mostly C, sometimes another keyway), Master M1 and BEST keys use the CC0 cross-sections and outlines in `engine/blanks.json` (written by `engine/import_blanks.py`); American Lock blanks follow photos; every other type gets a random plausible cross-section. Blade lengths come from the catalog, and blade heights lie within 1% of it on most keys and up to 4% above on some, with the cut depths unchanged. The metal has milling lines and tooth bands, fine scratches, pressed lettering, bevels, burrs, tarnish and wear, and walls left by cutting show the bare metal. Roll and yaw reach 35 degrees, mostly under 20. The phone and photographer are mirrored in the key, most of the HDRI's colour cast is removed, and tone curves are closer to a phone's; backgrounds, hands, other keys and lights are those of `WIDE`. The plastic sheet over 5% of the keys reflects without refracting; in the other modes it shifts a tilted key against its labels (`laminate` in the labels; at 28 degrees 0.08 mm for the near face and 0.5 mm for the far one). Defaults: `SAMPLES=16` (with 8 the thin side strip breaks up), `FINISH=0.12`, `PLATED=0.08`. `python engine/check_blanks.py` checks the shapes against the functions the labels are drawn from. A mixed set: `REAL_BLANK=1 FAMILY_CYCLE=1 FAMILIES=KW1,SC1,AM5,Y1,WR5,KW1,SC1,AM5,SA,LW4,KW1,SC1,AM5,AR,M1,KW1,SC1,AM5,BEST7,CR6,SC4,AM,KW10,Y2,WR6,SC4,AM,SA5,LW5,KW1P engine/render_worker.sh data/synth/v12 27000000 30000 3`. A worker takes up to 2.8 GB of GPU memory. Extra label fields, for every image of such a set (keys drawn the old way have both edges on their flat faces):
  - `near_px`, `far_px`: closed polygons, in image pixels, of the blade's outline on the surface turned to the camera and on the other one, closed across the shoulder. Each point lies on the surface as milled at that point, so near and far cut edges differ by the thickness at the cuts and the bottom edges by the thickness there. Both are drawn whole, also where something hides them. The bevel left by deburring lies just inside them: 0.01 to 0.07 mm wide, on one face in eight 0.10 to 0.24 mm. `near_key_px`, `far_key_px`: the same with neck and bow, the counterpart of `outline` through `H_vis` and `H_hid`.
  - `H_cut`: key frame (mm) to pixels for the camera-side surface of the thinned part, where the cut edges are; `H_cut_far` for its other side. `H_vis` and `H_hid` remain the planes of the plate's faces, which the cut edges of a set-back side do not lie on. On a few keyways (such as Schlage K) the deepest cuts reach below the thinned part into the slope next to it; there `near_px` is exact and `H_cut` is not.
  - `roll`, `yaw` (degrees): between the face's normal and the line from the middle of the cuts to the camera. Roll is positive when the walls of the cuts show, yaw when the camera is towards the tip.
  - `profile` (such as `KW1`, `SC-C`, `american`, `generated`), `side` (`front` is the face seen with the tip to the right and the cuts up, the reverse of KeyNet's photos), `cut_thickness`, `setback_near`, `setback_far` (mm, at the cuts), `landmarks_px` (on the near surface), `metal`, `tip_x`, `real_blank`.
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
| `v12_all` | 6,170 | real blanks, with the mixed set of `REAL_BLANK` above: 3 views per scene, from 27000000 and 27015000 (the reader and the ruler) |
| `v13_all`, `v14_all`, `v15_all` | 357, 660, 3,183 | as `v12_all` after corrections found by looking at the renders beside photos, from 29000000, 30000000 and 31000000 (the ruler) |
| `open_loc` | 62 | openly licensed photos (`licenses/training-photo-credits.md`) with the four landmarks marked by hand or checked by eye, in the label format of `pseudo_locator.py` |

Development sets (training assets, never trained on): `dev18` (720, 40 per type), `dev_clear` (400), `dev_hand` (430), `dev_tilt` (540, long-axis tilt 0 to 35 degrees) `clear_v1` (245, the first clear benchmark), and `dev_american` (200, seed 11500000) and `dev_american300` (200, seed 11600000, after the American blade height changed to .300 in), both `AMERICAN=0.85 HANDHELD=1 FAMILY_CYCLE=1 FAMILIES=AM,AM5` with the held-out assets. `dev_wide` (600, seed 16000000, 31 or 32 per type) is `WIDE=1 FAMILY_CYCLE=1` with the held-out assets. `dev_wild` (400, seed 14000000, 21 or 22 per type) has the real-photo conditions turned up, with the held-out assets: `ASSET_DIR=data/assets_test TWEEZERS=0.35 TOUCH_KEYS=0.4 BG_EXTRA=0.4 FINISH=0.3 FINGER_BACK=0.35 HANDHELD=1 TILT_MAX=20 LENS=22,30 FAMILY_CYCLE=1`.

Held-out benchmarks (`ASSET_DIR=data/assets_test`, `FAMILY_CYCLE=1`, seeds never used elsewhere):

```bash
RENDER_PRESET=clear FAMILY_CYCLE=1 ASSET_DIR=data/assets_test engine/render_worker.sh data/synth/big_clear 8000000 9000 1
HANDHELD=1 TILT_MAX=15 FAMILY_CYCLE=1 ASSET_DIR=data/assets_test engine/render_worker.sh data/synth/big_hand 8500000 9000 1
HANDHELD=1 TILT_MAX=30 LENS=22,30 FAMILY_CYCLE=1 ASSET_DIR=data/assets_test engine/render_worker.sh data/synth/big_tilt 9500000 1800 1   # half with TILT_AXIS=long
```

`big_clear` and `big_hand` have 500 renders per type; `big_clear_s100` and `big_hand_s100` are the first 100 per type. `big_tilt` has 100 per type. Renders whose key edge is invisible (clipped or black on both sides of the outline) were excluded from scoring up to v1.6.0, as were Weiser renders whose bitting breaks the corrected MACS.

These sets give keys heads and grooves at random, so since v1.7.0, which tells types apart by both, they only measure reading with the type given. Some of their types also have dimensions that were corrected in the catalog since; `evaluate.py` leaves those out (`drawn_to_catalog`). `v12_test` replaces them: 317 scenes from 27900000 of the recipe of `v12_all`, never trained on.

Look at a contact sheet (`engine/qa.py`) of every new render configuration before using it. That is how the bad materials, unwelded meshes, camera clipping, blown-out exposures, fingers over the cuts and missing plated keys were found.

## Models

Definitions are in `train/models.py`, `train/calib.py` (ruler) and `train/head.py`, data loading and augmentation in `train/common.py`. The locator has a ConvNeXt-Tiny encoder (`timm`, `convnext_tiny.fb_in22k`), the reader and the ruler a ConvNeXt-Nano, the head recogniser a ConvNeXt-Atto.

- **Locator**: heatmap head at stride 4 on a 512 x 512 letterboxed photo, 4 landmarks (shoulder at the bitting edge, shoulder at the back, back at the tip, tip). Augmentation: scale, rotation in quarter turns plus jitter, translation, photometric jitter and, with `--crop-p`, random tight crops that cut off the bow or most of the frame.
- **Reader**: a U-Net that predicts the amodal outline of the blade in a canonical 768 x 320 strip where the blade height is 180 px. With `--two-face` a second channel predicts the far face, whose offset measures roll about the long axis. Training crops perturb the rectification so the reader does not depend on an exact crop, and `--wide` places a share of them as badly as the locator does at its worst. Real photos with known outlines (`--outlines`, `common.RealOutlines`) supply 25% of each batch, with per-pixel weights: KeyNet photos with the outline of their code (`keynet_outlines.py`) and openly licensed photos whose edges were marked by hand. `--blow` overexposes crops, `--bands` draws the light and dark bands that follow real cut edges, and `--recut` gives a crop new cuts, so that a flat spanning two equal cuts is not read as a ridge between them.
- **Ruler** (`train/calib.py`): says where every 8 x 8 px cell of the reader's strip sits on the key, with a confidence. A smooth map fitted to these votes gives the depth of the traced edge from the grooves, the head, the tip and the walls of the cuts, not only from the blade's top edge, which many photos do not show. It is trained on renders, whose camera is known, and on KeyNet photos, whose code gives the map. Small classifiers on its features (`calib.py makers`) name the maker from the grooves.
- **Head recogniser** (`train/head.py`): Kwikset, Schlage, American Lock or other, from the shape of the head.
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
| **reader s5** | s4 | v3_plated, v6_wild, `v9_am` listed 4 times, `v9_all` 5, `v10_am` 5, `v10_all` 7, `--teacher` s3b `--distill 0.15 --degrade 0.35 --real-frac 0.25` | 24,000, 1.2e-4 | previous shipped (v1.5.0); with locator v8 and the soft adjacent-cut limit: online development photos 39.6% / 47.0% (from 37.2% / 43.3%), test photos 41.4% / 52.9% (from 32.9% / 41.4%), KeyNet 98.9%, `dev_wild` 87.5% / 94.8% |
| **head v1** | ImageNet ConvNeXt-Atto (`head.py`) | v11_heads, v10_am 1,000, v9_am 600, v10_all 5,000, `loc_pseudo` | 5,000, 3e-4 | **shipped** (v1.6.0); names the key's head (Kwikset, Schlage, American Lock, other) on 139 of 171 online development photos and all 368 KeyNet photos |
| **reader s6** | s5 | v3_plated, `v9_am` and `v9_all` listed 2 times, `v10_am` 2, `v10_all` 3, `v12_all` 12, hand-marked outlines of openly licensed photos listed 5 times and KeyNet outlines, `--real-frac 0.25 --degrade 0.35 --wide 0.35 --blow 0.12 --bands 0.2` | 16,000, 1.5e-4 | **shipped** (v1.7.0) |
| **ruler v1** | ImageNet-12k ConvNeXt-Nano (`calib.py`) | v3_plated, v6_wild, `v9_am` 4 times, `v9_all` 5, `v10_am` 5, `v10_all` 7, `v11_heads` 3; then `v12_all` 2, `v13_all`, `v14_all` 3, `v15_all` 5; KeyNet outlines in both | 16,000, 3e-4 and 14,000, 2.5e-4 | **shipped** (v1.7.0); with locator v8, reader s6 and the new decoder: final test 65.5% auto / 67.2% given, reading cuts alone (v1.6.0: 38.7% / 46.2%), KeyNet 99.7% |
| large reader, large ruler | DINOv2 ViT-B/14 | as reader s6 and ruler v1, with `v13_all` to `v15_all` in both | 10,000 | not shipped: 86 million weights and no better on the online development photos (reader: 142.4 and 133.6 of 200 read with the type given and without, shipped 142.6 and 133.4) |
| locator t6, reader t6 | v8, s5 | as v8 and s5 with v11_heads added | 10,000, 8e-5 and 16,000, 8e-5 | not shipped: better on renders (220 of 270 with the type given, from 200), worse on the online development photos (80 of 171 together, from 99), also when averaged with the models they started from |

The commands that built the models up to v1.6.0, starting from ImageNet weights, are in this file at the tag `v1.6.0`; some of the scripts they use were removed since. From the released checkpoints, the models of v1.7.0 were built with (paths relative to `train/`):

```bash
cd train
S=../data/synth; rep() { for i in $(seq $1); do printf ",$2"; done; }
../.venv/bin/python keynet_outlines.py ../data/outlines/keynet
O=../data/outlines/open   # openly licensed photos marked by hand, in the format of common.RealOutlines
../.venv/bin/python train_reader.py --two-face --ortho --encoder convnext_nano.in12k --width 0.5 --init ../runs/reader_s5/last.pt \
    --data $S/v12_all$(rep 11 $S/v12_all)$(rep 2 $S/v9_am)$(rep 2 $S/v9_all)$(rep 2 $S/v10_am)$(rep 3 $S/v10_all),$S/v3_plated \
    --outlines $O$(rep 4 $O),../data/outlines/keynet --real-frac 0.25 --degrade 0.35 --wide 0.35 --blow 0.12 --bands 0.2 \
    --steps 16000 --lr 1.5e-4 --bs 12 --out ../runs/reader_s6
../.venv/bin/python calib.py train ../runs/ruler_v0 --data $S/v3_plated,$S/v6_wild,$S/v9_am*4,$S/v9_all*5,$S/v10_am*5,$S/v10_all*7,$S/v11_heads*3 \
    --keynet ../data/outlines/keynet --steps 16000
../.venv/bin/python calib.py train ../runs/ruler_v1 --init ../runs/ruler_v0/last.pt --data $S/v12_all*2,$S/v15_all*5,$S/v14_all*3,$S/v13_all \
    --keynet ../data/outlines/keynet --keynet-frac 0.12 --steps 14000 --lr 2.5e-4
../.venv/bin/python calib.py makers ../runs/ruler_v1 --init ../runs/ruler_v1/last.pt --data $S/v12_all,$S/v13_all,$S/v14_all,$S/v15_all
../.venv/bin/python export_onnx.py --fp16
```

A 12,000-step reader run takes about 1.75 h; the locator takes about 0.4 s per step. The reader's validation reports root-depth error in mm, the fraction of roots within half a depth step and, for two-face readers, the far-face offset error. These are render metrics. Whether a model shipped was always decided on real photos.

## Decoder

The decoder has no network. It fits the key types of the catalog to the traced edge with an exact search (`train/decode.py`, `train/dpdecode.py`; the browser port is `web/src/lib/decode.ts` and `dp.ts`). Every type gets a quick search first. The four that fit best, and always KW1, SC1 and AM5, are then read in full, under up to three assumptions about where the key sits in the crop: the shoulder and the uncut blade beside it as they were traced, and the two best of 23 placements that lay the type's nominal length back from the tip, for crops placed wrongly and for hidden shoulders. Codes that break a maker's adjacent-cut limit (MACS) are allowed at a small fit penalty (`dpdecode.DP_OVER`), because some real keys do.

On real photos the shape of the cuts fits the right code to about a tenth of a depth step. What goes wrong is that the whole key reads a step too deep or too shallow. So `train/rank.py` (`rank.ts`) scores every plausible code: those the search finds, the same codes moved as a whole, single-cut changes, and codes read straight off the cut heights over a range of scales. A code's score adds up how well single cuts and the whole edge fit, how much perspective it needs, what two rulers say about its depth (the uncut blade behind the shoulder, and the ruler network), and whether deep and shallow cuts lie as far apart as they should. The ruler network reads the two faces of a key slightly differently, because grooves do not lie exactly where it learned them, so its offset is set per maker and face. The offsets also depend on the photo: casual photos read Schlage keys 0.2 to 0.4 steps shallow, KeyNet's, taken flat and from afar, not at all. With the casual photos' offsets alone KeyNet fell from 99.7% to 97.8%, so Schlage gets the mean of both (`fit_rank.py --clean`), which costs the casual development photos nothing measurable. The best code of every type then competes with those of the other types on its score, the distance from the last cut to the tip (measured with the fit's perspective taken out: a 6-pin key with its tip farther away than its head otherwise looks as short as a 5-pin one), the shoulder, the number of cuts, how common the type is, the maker the head and the grooves point to, and whether the edge rises again after the last cut, as it does after every real one.

If the chosen reading puts the key's size more than 9% or its shoulder more than 0.16 blade heights from where the crop put them, the photo is read once more from a crop placed by that reading.

The locator judges corners, and corners can mislead it where keys overlap, or where a padlock's shackle or the edge of a box looks like a blade. Reading tells most such places apart, because no code fits them well. So when a reading is less than 60% likely, up to four other places that look like a blade in parts of the photo are read as well, and one that scores clearly better is taken (`Pipeline.steps` in `train/pipeline.py`, `compare` in `client.ts`). On the 298 development photos this read 6 more with the type given and 7 more without, and lost none.

The weights are learned from the labelled development photos by `fit_rank.py`. More terms were tried than are used. Of two rulers taken out for v1.7.0 (cut spacing, and the head's height at the shoulder) neither helped once the ruler network was there, and leaving them out read more photos from unseen sources.

Better rulers can only do so much. On 29 development keys that appear in several photos, the whole-key error varies by 0.21 depth steps between photos of the same key and by 0.25 steps between keys: about half of it lies in how the keys were cut or copied. Two rulers with different networks make nearly the same errors on real photos (correlation 0.79), and so do two readers.

## Evaluation

```bash
cd train
# Per type and overall, automatic and with the type given, with 95% intervals; keynet, folders of renders, or your own photos named FAMILY_BITTING_x.jpg.
../.venv/bin/python evaluate.py keynet PHOTO_DIR --out ../runs/analysis/shipped --misses ../runs/analysis/misses
# Another model on the same photos, compared photo by photo.
LD_READER=../runs/my_reader/last.pt ../.venv/bin/python evaluate.py keynet PHOTO_DIR --vs ../runs/analysis/shipped/rows.jsonl
```

- "Exact" means the key type and every cut are right. "Type given" means the user picked or confirmed the key type.
- Intervals resample whole sources (a video, post or listing; both faces of a KeyNet key), because several photos of one key say little more than one. `--vs` counts the photos only one of two runs reads and gives an exact McNemar p-value.
- `--misses` draws the photos misread with their type given: the traced edge, the reading's cuts and the true ones.
- The exact search runs in C (`train/dpcore.c`, compiled on first use with `cc -march=native` into `~/.cache/lockdecoder`), with identical results to the numba version it falls back to without a compiler, which is about five times slower. `LD_NATIVE=0` turns it off.
- Ranking and confidence: `fit_rank.py tables OUT.pkl DIR/given --given` and `fit_rank.py tables OUT.pkl DIR/auto` measure every candidate code of the photos `evaluate.py --out DIR` kept. `fit_rank.py fit GIVEN.pkl+AUTO.pkl --clean KEYNET_GIVEN.pkl` learns the weights as conditional logits and reports accuracy on photos from sources they have not seen, eight folds grouped by source. Weights of misfits are kept from turning positive. It prints everything to paste into `rank.py`, `decode.py`, `rank.ts` and `decode.ts`. `--uncertain` halves the weight of photos whose labels are guesses.
- Grouped folds do not protect against choosing terms and models on the same photos. For v1.6.0 they promised 50% automatic on the development photos (from 38%) and about 58% with the type given (from 46%), while the photos kept out of development went from 41% to 49% and from 53% to 54%. For v1.7.0 they promised 69% and 74% on photos with certain labels, and the final test gave 66% and 69%. Only photos that nothing was chosen on say what a change is worth, and only once.
- **Final test of v1.7.0**, 119 online photos from 65 sources, 48 of them never seen before, in the app itself with stamped codes: 71.4% exact automatically (95% interval 61 to 80) and 73.9% with the key type picked (64 to 82). The live v1.6.0 read 43.7% and 52.1% of the same photos. On the 48 new photos alone it is 60.4% and 64.6% (v1.6.0: 31.2% and 41.7%). "Likely" was right on 24 of 26, "Matches stamp" on 30 of 31. The first run gave 73.1% and 76.5%. Two corrections followed, and the figures above are from the version with both: two Lockwood keys in the test showed that the catalog had their cuts a step too low, and KeyNet showed that clean photos of Schlage keys were read too deep. The wrong label was found and corrected afterwards; it had been marked against v1.7.0, whose reading was right, and in favour of v1.6.0, so before that the figures were 0.8 points lower for the one and 0.8 higher with the type picked for the other. The same check showed that the three 5-pin keys on Sargent's keyway, one of them in the test, have LSDA's depths and not Sargent's. That type (`LSA5`) was added after the test, so reading them is not counted in these figures.
- **Changes since that test**, both made because of other photos. The check of the blade's length counts perspective, and the weights that choose the key type were refitted: from sources left out of the fit, 199.4 instead of 195.8 of the 298 development photos are read automatically (the mean of five splits), and with the type given nothing changes. The renders with true blanks went from 218 to 226 of 298, KeyNet stayed at 367 of 368. And the app offers a second reading only if it is at least half as likely as the first. The old rule would offer one on 248 of the 834 readings of online photos (417 photos, automatic and with the type given), where the first one is right 153 times and the second 40 times; the new one does on 68, with 34 and 18. The app reads 86 of the 119 test photos automatically with both changes (72.3%, one more, none lost), but those photos are not unseen any more, so the figures above are the fair ones. Its info box shows how often each label is right with the changes: "Matches stamp" on 30 of 31, "Likely" on 28 of 30, "Uncertain" or "Two readings fit" on 19 of 32, "Rough estimate" on 9 of 26.
- The last cut is misread more often than the others (14% against 8% with the type given, not counting keys read a step off throughout): the others have a slope on either side that is scored. Scoring the slope behind the last cut too, up to the peak before the tip, made the decoder doubt it less often but read no more photos (212.0 instead of 212.2 with the type given), so it is not used.
- Browser parity: `export_parity.py DIR/given N OUT.json` exports kept photos with Python's readings, and `node scripts/parity_check.mjs OUT.json` (in `web/`) reads them with the browser code. Readings, runner-up, confidence tier, probability, cut positions and margins must all match.
- Stamped codes: `stamp_data.py` (KeyNet head crops), `stamp_ocr.py` (PP-OCRv4 through RapidOCR, run from a separate environment with `rapidocr_onnxruntime`), `stamp_check.py DIR/given OCR.json` (accept a stamp only if the traced edge allows it).
- `LD_TTA=1` (every read) or `LD_TTA=final` (final read) averages the reader over four half-pixel crop shifts.
