# Results

Raw per-type reports from `train/family_report.py`. Columns: `n`, automatic exact (key type and every cut), its one-sided 95% lower bound, `phys` (automatic answer cuts the same physical key, even if the type name differs), exact with the key type given, its lower bound, per-cut accuracy with the type given, and where automatic type errors went. `docs/TRAINING.md` explains how each set was made.

## Shipped models (locator v7, reader s3b, release v1.2.0)

Locator v7 and reader s3b, fine-tuned with `v6_wild` (tweezers, touching keys, new surfaces and finishes, extra lighting and textures) and degraded training images (RESEARCH.md section 24).

The files below were made with the earlier decoder. The current decoder (December 15) gives Weiser WR5 and WR6 a prior of 0.012 instead of 0.002 (WR6 was unlisted, 0.004), which only changes readings in which a Weiser type competes, and replaces the confidence tiers with a model fitted on real photos (RESEARCH.md section 30). With it: KeyNet 99.2% / 99.2% and the second web collection 12.5% / 20.8% are unchanged; web test photos 44.1% / 61.8% (one more automatic); `dev_wild` 80.8% / 88.0%; held-out clear 98.3% / 99.5%, handheld 96.5% / 98.9%, tilted 84.2% / 92.0% (every reading lost is a Weiser render read as Kwikset). Development and test photos, with source-clustered intervals: RESEARCH.md section 30.

| File | Set |
|---|---|
| `l7s3b_keynet.txt` | KeyNet, 368 photos (99.2% auto / 99.2% given) |
| `l7s3b_realdev.txt` | web development photos, 22 supported (50.0% auto / 63.6% given) |
| `l7s3b_realtest.txt` | web test photos, 34 (38.2% auto / 52.9% given) |
| `l7s3b_bsides.txt` | BSides key at 9 sizes (9/9) |
| `l7s3b_devwild.txt` | 400 held-out renders with real-photo conditions (81.8% auto / 88.0% given; `l6cs1_devwild.txt`: 71.5% / 76.0% for v1.1.0) |
| `l7s3b_devwide.txt` | 600 held-out `WIDE=1` renders (56.5% auto / 65.0% given) |
| `l7s3b_devam300.txt` | 200 American Lock renders (97.5%) |
| `l7s3b_dev18.txt` | 720 development renders across 18 types (92.1% auto / 94.0% given) |
| `l7s3b_big_clear_s100.txt`, `l7s3b_big_hand_s100.txt`, `l7s3b_big_tilt.txt` | held-out render benchmarks; without `AM`: clear 98.5% / 99.5%, handheld 97.0% / 98.9%, tilted 84.7% / 92.0% |

## Withdrawn release v1.3.0 (locator kh1, reader kh1)

Shipped on December 15 and withdrawn the same day: no gain on Keyharvest records from unseen sources, and trained on photos that are not openly licensed (RESEARCH.md sections 28 and 29).

The kh1 reader used 45 Keyharvest training records. The locator training pool also included all 24 accepted validation records. Its validation score is not held out. One test record shares a disputed key ID with a validation record in that pool. The reports count target annotations, not distinct images, and call catalog exclusions "renders" even for photos (RESEARCH.md section 28).

| File | Set |
|---|---|
| `lkh1_khval.txt` | Keyharvest validation, 42 targets on 41 photos, 40 targets after MACS exclusion (30.0% auto / 50.0% given) |
| `lkh1_khtest.txt` | Keyharvest test, 36 targets on 33 photos, 35 targets after MACS exclusion (17.1% auto / 34.3% given) |
| `lkh1_realdev.txt` | web development photos, 22 supported (40.9% auto / 59.1% given; `l7s3b_realdev.txt`: 50.0% / 63.6%) |
| `lkh1_realtest.txt` | web test photos, 34 (41.2% auto / 58.8% given; `l7s3b_realtest.txt` with the neck rule: 41.2% / 61.8%) |

KeyNet validation with locator kh1 and reader kh1 (`eval.py keynet`): 99.5% automatic and with the type given (99.2% with v7 + s3b).

## Previous shipped models (locator v6c, reader s1, blade-top grid, American Lock .300 in)

Locator v6c (American Lock necks, real KeyNet landmarks) with `reader s1`, the decoder trying taller blade tops in the final search, and the American Lock blade at .300 in (RESEARCH.md section 23). The held-out web test photos guided these changes.

| File | Set |
|---|---|
| `l6cs1_keynet.txt` | KeyNet, 368 photos (98.6% auto / 98.6% given) |
| `l6cs1_realdev.txt` | web development photos, 22 supported (31.8% auto / 36.4% given) |
| `l6cs1_realtest.txt` | web test photos, 34 (35.3% auto / 52.9% given; `AM5` 28.6% given) |
| `l6cs1_bsides.txt` | BSides key at 9 sizes (9/9) |
| `l6cs1_devam300.txt` | 200 American Lock renders with the .300 in blank and long necks (97.0% auto and given) |
| `l6cs1_big_clear_s100.txt`, `l6cs1_big_hand_s100.txt`, `l6cs1_big_tilt.txt` | held-out render benchmarks. Without `AM` (rendered with the old .283 in blank, so it no longer fits the catalog): clear 98.6% auto / 99.6% given, handheld 97.0% / 99.1%, tilted 84.1% / 91.5% |
| `l6cs1_devtilt.txt` | 540 tilted development renders; its `AM` renders also use the old blank |

## Previous shipped models (locator v5, distilled reader s1, straight crops, zoomed locate, 19-family catalog)

Locator v5 paired with `reader s1` (distilled student reader, half the size of `reader v9` and 2.3× faster).

| File | Set |
|---|---|
| `l5s1_keynet.txt` | KeyNet, 184 real Schlage SC1 keys, 368 photos (98.4% auto / 98.4% given, 95% lower bound 96.8%) |
| `l5s1_realdev.txt` | web development photos, 22 supported (45.5% auto/given; `SC4` 5/6) |
| `l5s1_realtest.txt` | held-out web test photos, 34 total (26.5% given / 20.6% auto; 33/34 located) |
| `l5s1_dev18.txt` | 712 development renders across 18 types (99.3% given / 97.3% auto) |
| `l5s1_devtilt.txt` | 540 long-axis tilted renders (0-35 degrees, 30 per type; 94.8% given / 86.7% auto) |
| `l5s1_devhand.txt` | 383 earlier handheld development renders |

## Teacher models (locator v5, reader v9)

Locator v5 (adds plated renders, bow-occlusion and small-scale augmentation), reader v9 (reader v8 fine-tuned with `v4_hard`: targeted handheld tilted/plated renders of `BEST7`, `WR5`, `WR6`, `Y1`, `Y2`, `AM`, `AM5`), coarse-to-fine zoomed locate, and `AM5` added to the catalog.

| File | Set |
|---|---|
| `l5r9_keynet.txt` | KeyNet, 184 real Schlage SC1 keys, 368 photos (96.7% auto / 96.7% given, 95% lower bound 94.8%) |
| `l5r9_realdev.txt` | web development photos, 22 supported (including 2 `AM5`) |
| `l5r9_realtest.txt` | held-out web test photos, 34 total (29.4% given / 23.5% auto; `KW1` 62.5%; 33 of 34 located) |
| `l5r9_devtilt.txt` | 540 long-axis tilted renders (0-35 degrees, 30 per type; 94.8% given / 87.2% auto / 88.5% phys) |

## Locator v5 + reader v8 (full 18-family held-out render benchmarks)

| File | Set |
|---|---|
| `l5r8_keynet.txt` | KeyNet, 184 real Schlage SC1 keys, 368 photos (96.5% auto / 96.5% given, 95% lower bound 94.4%) |
| `l5r8_realdev.txt` | web development photos, 22 supported (including 2 `AM5`) |
| `l5r8_realtest.txt` | held-out web test photos, 34 total (20 previously supported + 14 `AM5`; 33 of 34 located) |
| `l5r8_big_clear_s100.txt` | 100 per type (18 types, 1,786 valid), clear preset (99.7% given / 98.7% auto / 99.2% phys) |
| `l5r8_big_hand_s100.txt` | 100 per type (18 types, 1,789 valid), handheld preset (99.0% given / 97.2% auto / 97.7% phys) |
| `l5r8_big_tilt.txt` | 100 per type (18 types, all 1,800), tilted handheld 0-30 degrees (91.8% given / 84.7% auto / 86.3% phys) |

## Previous shipped configuration

Locator v4, reader v5, straight crops, the 18-family catalog.

| File | Set |
|---|---|
| `shipped_keynet.txt` | KeyNet, 184 real Schlage SC1 keys, 368 photos (development set) |
| `shipped_realdev.txt` | web development photos, 20 of supported types |
| `shipped_handheld_300.txt` | 300 held-out handheld renders (note: taking every 6th of an 18-family cyclic set only sampled 3 families: `Y1`, `AM`, `LW4`) |
| `shipped_tilted_300.txt` | 300 held-out tilted renders (note: taking every 6th only sampled 3 families: `SC4`, `SA`, `CR6`) |

## Full held-out benchmarks, before the straight-crop change

Locator v4, reader v5, the same decoder, crops from the previous geometry (on these renders the crop change was neutral: 297 against 298 of 300 handheld, 276 against 273 of 298 tilted).

| File | Set |
|---|---|
| `benchmark_clear_1800.txt` | 100 per type, clear preset |
| `benchmark_handheld_1800.txt` | 100 per type, handheld |
| `benchmark_tilted_1800.txt` | 100 per type, handheld, tilt 0 to 30 degrees, half about the long axis; 11 blown-out renders excluded |
| `weiser_handheld_all.txt` | every held-out handheld render of both Weiser types |

## Earlier models, for comparison

| File | Configuration |
|---|---|
| `v4_benchmark_clear_9000.txt`, `v4_benchmark_handheld_9000.txt` | locator v2, reader v4, the decoder frozen on November 28 (`runs/frozen3`), all 500 renders per type |
| `reader_v7_*.txt` | reader v7 (trained with plated keys), straight crops: better on BSides and the web photos, worse automatic decoding on KeyNet; not shipped |
