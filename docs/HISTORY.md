# Development history

A short chronological account of how LockDecoder was built: what was tried, what moved accuracy and speed, and what did not. `RESEARCH.md` holds the full experiment logs.

## Architecture choice

The goal was a static browser app that takes one photo of a house key (any background, orientation, or lighting) and outputs its key type and bitting code without uploading the photo.

Four designs were compared: a purely classical edge pipeline, end-to-end image-to-bitting, a hybrid of learned perception plus published key specs, and render-and-compare. The hybrid won: neural networks locate the blade and trace its outline in messy photos, while exact locksmith specs handle scale, cut spacing, valid depths, and MACS.

## Synthetic data engine

- Key geometry is built directly from published spec tables (`engine/catalog.json`), cross-checked against Deviant Ollam's charts, `ervanalb/keygen`, locksmith spec sheets, and Tyler J. Thomas's *Key Bitting Specifications*. `engine/check_catalog.py` verifies MACS consistency against cutter angle and root flat.
- Scenes render in Blender 5.3 (Cycles on GPU), randomizing key specs (catalog types plus random plausible keys), bitting, wear, head shape, grooves, chamfers, stamping, finish, Poly Haven HDRIs and textures, lights, rings, other keys, fingers, and camera lenses. Labels are projected directly from the 3D geometry.
- Visual QA contact sheets (`engine/qa.py`) caught bugs that metrics missed: wrong material slots, unwelded meshes, camera clipping, blown-out highlights, floating fingers hiding cuts, and missing dark-plated keys.
- Blender's native memory grew 12 to 18 MB per scene from glibc arena fragmentation plus a smaller native leak in scene construction. Calling `malloc_trim(0)` per scene, capping arenas (`MALLOC_ARENA_MAX=2`), and restarting workers every 150 scenes (`engine/render_worker.sh`) keeps each renderer under ~2 GB.

## First models and the exact search

- Initial ConvNeXt-Tiny locator and U-Net reader trained on 24k renders (`v1`) plus spec-fitted pseudo-labels from 135 real KeyNet Schlage SC1 keys (184 keys held out for validation).
- First KeyNet single-photo accuracy was **45% exact**. Failure analysis showed 89 of 198 errors were search mistakes: fixing alignment before picking depths locked into the wrong position.
- Replacing local search with an exact Viterbi dynamic program over cuts (`train/dpdecode.py`, `web/src/lib/dp.ts`) raised KeyNet single-photo accuracy to **67%** (91% with both sides). Classical sub-pixel edge refinement on top of the learned outline hurt (35 to 37%) because glare and brass texture pull intensity edges off the true outline.

## Benchmark audit and catalog expansion

- An audit caught scene overlap between early train and validation splits and unbalanced per-type counts. Held-out render benchmarks were rebuilt with unseen seeds and 100 unseen HDRIs + 100 unseen textures (`data/assets_test`), scored with frozen decoders and one-sided 95% Clopper-Pearson bounds.
- Expanded the catalog to all 15 single-sided residential types in Snap Decoder plus Arrow, American (5- and 6-pin), and BEST SFIC A2 (19 types total).

## Tilt measurement and honest confidence

- Real handheld photos collected from public videos, posts, and slides (`data/real_web`) exposed two failure modes: missed small/cropped keys, and whole-key one-depth shifts caused by rolling the key about its long axis.
- Long-axis tilt foreshortens blade height by `cos(theta)`, stretching the height-normalized crop by `1/cos(theta)`. Adding a second output channel to the reader for the far-face outline measures tilt (`tan(theta) = far_offset / thickness_ratio`) within ~3 degrees so the decoder centers its depth-to-spacing prior at `cos(theta)` per key type.
- The exact search also records the runner-up bitting across all alignments. When two bittings fit nearly equally well (worn keys or deep-first-cut Weiser/Yale keys with no uncut plateau), the app shows both readings ("Two readings fit") and never reports high confidence.

## Straight crops, tip supervision, and zoomed locate

- Crops previously took their vertical axis from the least certain landmark (`shoulder_back`), shearing flat KeyNet scans by ~6 degrees on average. Keeping the crop perpendicular to the blade back (`ortho=True`) raised KeyNet from **76.6% to 86.7% automatic** with no retraining.
- Adding dark-plated keys (`v3_plated`) fixed black keys with bright milled grooves, but an early fine-tune (`reader v7`) traced past the tip on KeyNet, turning 5-pin `SC1` into 6-pin `SC4`. Root cause: `pseudo_keynet.py` masked out (`weight = 0`) everything past the fifth cut.
- Regenerating straight-crop KeyNet pseudo-labels with explicit background supervision past the nominal tip (`pseudo_v2`) plus tip-boundary loss weighting (`reader v8`) and targeted weak-type tilted renders (`v4_hard`, `reader v9`) pushed KeyNet to **96.7%**.
- Adding bow-occlusion augmentation, plated renders, and a coarse-to-fine zoomed locate pass (`locator v5`) lifted held-out `real_web` locate rate from 13/20 to **33/34**.

## Distillation, stamp OCR, and mobile speed

- **Distilled reader (`reader s1`):** A ConvNeXt-Nano student with a half-width decoder, distilled from `reader v9` on straight crops, cut model size in half (**32 MB**), ran **2.3x faster**, and pushed KeyNet to **98.4% exact automatic and type-given** (95% lower bound 96.8%).
- **Stamped-code OCR:** Optional on-device PP-OCRv4 (`stamp_det.onnx`, `stamp_rec.onnx`) reads digits stamped on the head and accepts a code only when it is valid for the key type and fits the traced edge within tolerance (145 of 146 accepted stamps exact on KeyNet).
- **Two-side agreement:** Adding a second, different photo of the other face keeps the better-fitting side and promotes matching reads to high confidence (173 of 184 KeyNet keys agree, 100% exact).
- **Browser performance:** Ported the inner DP loop to WebAssembly SIMD (`web/wasm/dpcore.c`), scheduled full searches first across up to 6 workers, reused coarse grids instead of recomputing them, precompiled WebGPU shaders, and added `coi-serviceworker` for multi-threaded WASM on GitHub Pages. On mobile, total decode time dropped from ~89 s to ~24 s (with WASM SIMD cutting the matching step from 66 s to 7 s).

## Real-photo audit and American Lock

- **Cut gauges on every miss:** `train/truth_fit.py` draws each real photo's landmarks and the straightened crop with the labelled and decoded outlines on the cut gauge. The labels held up, and every catalog type agrees with Deviant Ollam's charts and *Key Bitting Specifications*.
- **Taller blanks:** fitting labelled photos at different blank scales (`train/spec_fit.py`) showed real Kwikset blanks about 3% taller than the catalog and American Lock 6 to 9% taller. The final search now also tries blade tops 4% and 8% higher, and the American blade height is .300 in.
- **American neck:** American Lock 1100 keys have a long neck before the shoulder the cuts are measured from. Renders now include it, and **locator v6c**, trained on them plus 267 real KeyNet landmark labels so Schlage keys did not regress, finds it. KeyNet stays at 98.6%; the held-out web test went from 26.5% to 52.9% with the type given, though those photos guided these choices.
- **Stamps:** the browser checks a stamped code against four candidate types instead of one, which fixes American Lock keys whose cuts alone were misread.

## Real-photo conditions

- **What renders were missing:** tweezers, a second key against the tip, thumbs over the blade back, cloth, cutting mats and palms behind the key, printed and worn key finishes, and images degraded by phones and video sites. Renders now include all of them (with a new pool of 300 HDRIs and 476 textures), and training images are degraded on the fly.
- **Locator v7 and reader s3b**, fine-tuned on 29,499 such renders: on 400 held-out renders with these conditions, exact reads with the type given went from 76% to 88% (keys touching the tip 64% to 85%, printed or worn finishes 46% to 77%). KeyNet rose to 99.2%, and the web photos to 32 of 56 with the type given (from 26). A first reader (s3) was better on renders but misplaced the blade back on photos of keys on graph paper; keeping the original distillation weight fixed it.
- **More data did not help:** a renderer about 1.7 times faster and a preset varying everything a phone photo plausibly varies produced 58,841 more renders, but fine-tuning on 25%, 50% or 100% of them left real-photo accuracy within a few photos of v1.2.0. The earlier gains came from new kinds of data, not volume; real photos of keys in hand are the next source.
