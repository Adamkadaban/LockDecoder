# Results

Raw per-type reports from `train/family_report.py` for the shipped models (locator v8, reader s5, head v1, release v1.6.0) and decoder. Columns: `n`, automatic exact (key type and every cut), its one-sided 95% lower bound, `phys` (automatic answer cuts the same physical key, even if the type name differs), exact with the key type given, its lower bound, per-cut accuracy with the type given, and where automatic type errors went. `docs/TRAINING.md` explains how each set was made.

| File | Set | Automatic / type given |
|---|---|---|
| `l8s5h1_keynet.txt` | KeyNet, 368 photos of real Schlage SC1 keys | 99.7% / 99.7% |
| `l8s5h1_big_clear_s100.txt` | held-out clear renders, 16 types | 98.3% / 99.4% |
| `l8s5h1_big_hand_s100.txt` | held-out handheld renders, 16 types | 97.4% / 98.8% |
| `l8s5h1_big_tilt.txt` | held-out tilted renders, 16 types | 87.1% / 92.8% |
| `l8s5h1_devwild.txt` | 400 held-out renders with real-photo conditions, all types | 87.0% / 93.8% |
| `l8s5h1_devam300.txt` | 200 American Lock renders | 98.5% / 99.0% |

The 16 types leave out the `AM` and `KW10` rows of the three held-out sets, because those renders were drawn with blanks that no longer match the catalog. The `AM` blade was too low. The `KW10` blade was 1.14 in long: real Kwikset blades are longer, 1.08 in for the 5-pin KW1 (median of 34 photos) and 1.19 and 1.24 in for the two KW10 keys measured, against 1.227 in the catalog. The short `KW10` renders are often read as KW1 (20%, 25% and 26% automatic); on renders with the right length the two catalog lengths score the same.

The renders give keys random heads, whatever their type, so the head recogniser cannot help on them and slightly lowers the automatic column for Kwikset and Schlage types.
