# Results

Per-type reports for the shipped models (locator v8, reader s6, ruler v1, head v1, release v1.7.0) and decoder, from `train/evaluate.py`. Columns: photos, sources (a video, post or listing; both faces of a KeyNet key), exact automatically (key type and every cut), exact with the key type given, and key type right automatically. The last lines give 95% intervals, which resample whole sources, and how often each confidence tier was right. `docs/TRAINING.md` explains how each set was made.

| File | Set | Automatic / type given | v1.6.0 |
|---|---|---|---|
| `v1.7.0_online.txt` | 119 photos found online and kept out of development, read in the app | 71.4% / 73.9% | 43.7% / 52.1% (`v1.7.0_online_v1.6.0.txt`) |
| `v1.7.0_keynet.txt` | KeyNet, 368 photos of real Schlage SC1 keys | 99.7% / 99.7% | 99.7% / 99.7% |
| `v1.7.0_true_blanks.txt` | 298 renders of keys with true blanks and their makers' heads, 17 types, never trained on | 73.2% / 89.9% | 65.8% / 74.2% |
| `v1.7.0_clear.txt` | 260 older clear renders, 13 types | 71.2% / 97.3% | 98.3% / 99.4% (16 types) |
| `v1.7.0_american.txt` | 200 older American Lock renders | 82.0% / 92.0% | 98.5% / 99.0% |

The two older sets are read worse than by v1.6.0. Their keys are plates with heads and grooves that real keys do not have, and v1.7.0 uses both: it tells types apart by them and measures a key's size by where its grooves lie. Real keys and the renders with true blanks are what it is made for. The handheld, tilted and hard sets of earlier releases are of the same kind and are no longer reported.

Kwikset keys from before 1992 (`KW1P`) differ from `KW1` only in their depths and are far rarer, so they are nearly always taken for `KW1` unless the type is picked. The clear set leaves out types whose dimensions were corrected in the catalog after the renders were made: American Lock, Lockwood, BEST and the 6-pin Kwikset, whose blades were drawn too short.
