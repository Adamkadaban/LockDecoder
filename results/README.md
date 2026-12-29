# Results

Per-type reports for release v1.11.0 and for v1.10.0, which has the same networks (locator v8, reader s6 and ruler v1 of v1.7.0, key type v1) in 16 instead of 8 bits, from `train/evaluate.py`, and for the online photos from the app itself. Columns: photos, sources (a video, post or listing; both faces of a KeyNet key), exact automatically (key type and every cut), exact with the key type given, and key type right automatically. The last lines give 95% intervals, which resample whole sources, and how often each confidence tier was right. `docs/TRAINING.md` explains how each set was made.

| File | Set | Automatic / type given | v1.9.0 |
|---|---|---|---|
| `v1.11.0_online.txt` | 257 photos found online and kept out of development, read in the app | 83.3% / 85.2% | |
| `v1.10.0_online.txt` | the same 257 photos | 82.5% / 84.4% | 76.3% / 82.5% (`v1.10.0_online_v1.9.0.txt`) |
| `v1.10.0_online_new.txt` | the 75 of them that were collected for v1.10.0 | 81.3% / 86.7% | 74.7% / 84.0% |
| `v1.10.0_keynet.txt` | KeyNet, 368 photos of real Schlage SC1 keys | 98.9% / 98.9% | 100% / 100% |
| `v1.10.0_true_blanks.txt` | 304 renders of keys with true blanks, 16 of each of 19 types, never trained on | 72.0% / 78.9% | 58.6% / 78.6% (`v1.10.0_true_blanks_v1.9.0.txt`) |

Only the online photos were read with stamped codes. Schlage keys now get the depth offset of casual photos instead of the mean with KeyNet's, which reads more casual photos and a few less of KeyNet's. The renders of earlier releases are no longer reported: their blades have the lengths that the catalog gave before, and those of the oldest sets have heads and grooves that real keys do not have, by which the decoder tells types apart.

Kwikset keys from before 1992 (`KW1P`) differ from `KW1` only in their depths and are far rarer, so they are nearly always taken for `KW1` unless the type is picked.
