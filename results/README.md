# Results

Per-type reports for release v1.9.0 (its decoder and the models of v1.7.0: locator v8, reader s6, ruler v1, head v1), from `train/evaluate.py`. Columns: photos, sources (a video, post or listing; both faces of a KeyNet key), exact automatically (key type and every cut), exact with the key type given, and key type right automatically. The last lines give 95% intervals, which resample whole sources, and how often each confidence tier was right. `docs/TRAINING.md` explains how each set was made.

| File | Set | Automatic / type given | v1.8.0 | v1.7.0 |
|---|---|---|---|---|
| `v1.9.0_online.txt` | 182 photos found online and kept out of development, read in the app | 76.9% / 81.9% | 74.2% / 79.7% (`v1.9.0_online_v1.8.0.txt`) | 70.3% / 75.3%, with two later fixes |
| `v1.9.0_keynet.txt` | KeyNet, 368 photos of real Schlage SC1 keys | 100% / 100% | 99.7% / 99.7% | 99.7% / 99.7% |
| `v1.9.0_true_blanks.txt` | 298 renders of keys with true blanks and their makers' heads, 17 types, never trained on | 80.5% / 92.3% | 75.8% / 90.3% | 73.2% / 89.9% |
| `v1.9.0_clear.txt` | 260 older clear renders, 13 types | 75.0% / 97.7% | 72.7% / 97.3% | 71.2% / 97.3% |
| `v1.9.0_american.txt` | 200 older American Lock renders | 86.0% / 95.5% | 86.5% / 92.0% | 82.0% / 92.0% |

Only the online photos were read with stamped codes. The keys of the two older sets are plates with heads and grooves that real keys do not have. The decoder tells types apart by both and measures a key's size by where its grooves lie, so it reads them worse than real keys and the renders with true blanks, which it is made for. The handheld, tilted and hard sets of earlier releases are of the same kind and are no longer reported.

Kwikset keys from before 1992 (`KW1P`) differ from `KW1` only in their depths and are far rarer, so they are nearly always taken for `KW1` unless the type is picked. The clear set leaves out types whose dimensions were corrected in the catalog after the renders were made: American Lock, Lockwood, BEST and the 6-pin Kwikset, whose blades were drawn too short.
