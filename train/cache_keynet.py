"""Cache pipeline outputs (crop, outline probability, traced edges) for KeyNet val photos so decoder
variants can be evaluated offline and in parallel.

usage: python cache_keynet.py [LOCATOR] [READER] [OUT_DIR]
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import DEFAULT_LOCATOR, DEFAULT_READER, Pipeline  # noqa

ROOT = Path(__file__).resolve().parent.parent


def main():
    loc = (sys.argv[1] if len(sys.argv) > 1 else None) or DEFAULT_LOCATOR
    rd = (sys.argv[2] if len(sys.argv) > 2 else None) or DEFAULT_READER
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "runs/analysis/cache_v4"
    out.mkdir(parents=True, exist_ok=True)
    print(f"KeyNet evaluation: locator={loc}, reader={rd}", flush=True)
    P = Pipeline(loc, rd)
    meta = [m for m in json.load(open(ROOT / "data/keynet/meta.json")) if m["split"] == "val"]
    shard = os.environ.get("SHARD")  # "i/n": process every n-th key starting at i
    if shard:
        i, n = map(int, shard.split("/"))
        meta = meta[i::n]
    for m in meta:
        for side in ("obverse", "reverse"):
            img = cv2.imread(str(ROOT / f"data/keynet/png/{m['id']:03d}_{side}.png"))
            o = P.run(img)
            np.savez_compressed(out / f"{m['id']:03d}_{side}.npz", top=o["top"], bot=o["bot"],
                                prob=o["prob"].astype(np.float16), crop=o["crop"], M=o["M"],
                                truth=np.array(m["bitting"]), target=o.get("target") or 0,
                                far_offset=np.nan if o.get("far_offset") is None else o["far_offset"])
    print("cached", len(meta) * 2)


if __name__ == "__main__":
    main()
