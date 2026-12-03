"""Extract KeyNet (Zenodo 7749369, CC BY 4.0) from data/keynet/keynet.h5 into the PNGs the
pipeline reads (data/keynet/png/NNN_obverse.png, NNN_reverse.png). The split by physical key is
fixed in data/keynet/meta.json (135 keys for pseudo-label fine-tuning, 184 held out for
evaluation); this script checks the bittings there against the HDF5 file.
usage: python prepare_keynet.py"""
import json
from pathlib import Path

import cv2
import h5py

ROOT = Path(__file__).resolve().parent.parent
K = ROOT / "data/keynet"
meta = json.loads((K / "meta.json").read_text())
(K / "png").mkdir(exist_ok=True)
with h5py.File(K / "keynet.h5", "r") as f:
    for m in meta:
        assert list(f["bittings"][m["id"]]) == m["bitting"], m["id"]
        for side in ("obverse", "reverse"):
            cv2.imwrite(str(K / f"png/{m['id']:03d}_{side}.png"), f[side][m["id"]][:, :, ::-1])
print("wrote", 2 * len(meta), "photos to", K / "png")
