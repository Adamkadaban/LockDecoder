# Results

Raw per-type reports from `train/family_report.py` for the shipped models (locator v7, reader s3b, release v1.2.0). Columns: `n`, automatic exact (key type and every cut), its one-sided 95% lower bound, `phys` (automatic answer cuts the same physical key, even if the type name differs), exact with the key type given, its lower bound, per-cut accuracy with the type given, and where automatic type errors went. `docs/TRAINING.md` explains how each set was made.

These files predate the current decoder, which gives the Weiser types a stronger prior. That only changes readings in which a Weiser type competes. The last column has the current rates where they were measured again.

| File | Set | In the file (auto / given) | Current decoder |
|---|---|---|---|
| `l7s3b_keynet.txt` | KeyNet, 368 photos of real Schlage SC1 keys | 99.2% / 99.2% | 99.2% / 99.2% |
| `l7s3b_big_clear_s100.txt` | held-out clear renders (without `AM`) | 98.5% / 99.5% | 98.3% / 99.5% |
| `l7s3b_big_hand_s100.txt` | held-out handheld renders (without `AM`) | 97.0% / 98.9% | 96.5% / 98.9% |
| `l7s3b_big_tilt.txt` | held-out tilted renders (without `AM`) | 84.7% / 92.0% | 84.2% / 92.0% |
| `l7s3b_devwild.txt` | 400 held-out renders with real-photo conditions | 81.8% / 88.0% | 80.8% / 88.0% |
| `l7s3b_devam300.txt` | 200 American Lock renders | 97.5% / 97.5% | |
| `l7s3b_dev18.txt` | 720 development renders across 18 types | 92.1% / 94.0% | |

The `AM` rows of the three held-out sets were rendered before the American Lock blade height was corrected, so they no longer fit the catalog.
