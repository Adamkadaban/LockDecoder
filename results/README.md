# Results

Per-type reports for release v1.12.0 and, to compare, of v1.11.0 and v1.10.0, which have the same older networks in 8 and in 16 bits. The online photos and all of v1.12.0 were read in the app itself, the older KeyNet and render reports are from `train/evaluate.py`, which reads the same. Columns: photos, sources (a video, post or listing; both faces of a KeyNet key), exact automatically (key type and every cut), exact with the key type given, and key type right automatically. Readings held back as "Key type not recognized" count as misses. The last lines give 95% intervals, which resample whole sources, and how often each confidence tier was right. `docs/TRAINING.md` explains how each set was made.

| File | Set | Automatic / type given | Before |
|---|---|---|---|
| `v1.12.0_online.txt` | 257 photos found online and kept out of development | 82.9% / 84.4% | 83.3% / 85.2% (`v1.11.0_online.txt`) |
| `v1.12.0_keynet.txt` | KeyNet, 368 photos of real Schlage SC1 keys | 98.9% / 98.9% | 98.9% / 98.9% (`v1.10.0_keynet.txt`) |
| `v1.12.0_true_blanks.txt` | 304 renders of keys with true blanks, 16 of each of 19 types, never trained on | 65.1% / 79.6% | 72.0% / 78.9% (`v1.10.0_true_blanks.txt`) |

Only the online photos were read with stamped codes. Of the renders 47 are held back in v1.12.0, 19 of which would have been right: without a stamped code or a maker's name, and with types that are mostly rare, the app is less sure that it knows a key at all.

Kwikset keys from before 1992 (`KW1P`) differ from `KW1` only in their depths and are far rarer, so they are nearly always taken for `KW1` unless the type is picked.
