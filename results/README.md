# Results

Raw per-type reports from `train/family_report.py` for the shipped models (locator v8, reader s4b, release v1.4.0) and decoder. Columns: `n`, automatic exact (key type and every cut), its one-sided 95% lower bound, `phys` (automatic answer cuts the same physical key, even if the type name differs), exact with the key type given, its lower bound, per-cut accuracy with the type given, and where automatic type errors went. `docs/TRAINING.md` explains how each set was made.

| File | Set | Automatic / type given |
|---|---|---|
| `l8s4b_keynet.txt` | KeyNet, 368 photos of real Schlage SC1 keys | 99.2% / 99.2% |
| `l8s4b_big_clear_s100.txt` | held-out clear renders, 16 types | 98.4% / 99.5% |
| `l8s4b_big_hand_s100.txt` | held-out handheld renders, 16 types | 96.9% / 98.9% |
| `l8s4b_big_tilt.txt` | held-out tilted renders, 16 types | 84.6% / 92.2% |
| `l8s4b_devwild.txt` | 400 held-out renders with real-photo conditions, all types | 82.5% / 91.5% |
| `l8s4b_devam300.txt` | 200 American Lock renders | 98.0% / 98.0% |

The 16 types leave out the `AM` and `KW10` rows of the three held-out sets, because those renders were drawn with blanks that no longer match the catalog. The `AM` blade was too low. The `KW10` blade was 1.14 in long: real Kwikset blades are longer, 1.08 in for the 5-pin KW1 (median of 34 photos) and 1.19 and 1.24 in for the two KW10 keys measured, against 1.227 in the catalog. The short `KW10` renders are often read as KW1 (60%, 71% and 65% automatic); on renders with the right length the two catalog lengths score the same.
