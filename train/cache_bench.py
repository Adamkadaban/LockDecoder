"""Run the full pipeline on a labelled render directory and cache outputs for offline decoding.
usage: python cache_bench.py SRC_DIR OUT_DIR [--locator CKPT] [--reader CKPT]"""
import argparse, json, os, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pipeline import Pipeline  # noqa
ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--locator", default=None, help="default: the shipped locator (pipeline.DEFAULT_LOCATOR)")
ap.add_argument("--reader", default=None, help="default: the shipped reader (pipeline.DEFAULT_READER)")
ap.add_argument("--ppb", type=float, default=0, help="downscale each photo to this many source px per blade height")
a = ap.parse_args()
P = Pipeline(a.locator, a.reader)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
n = 0
import os
files = sorted(Path(a.src).glob("*.json"))
if os.environ.get("SHARD"):
    i, k = map(int, os.environ["SHARD"].split("/"))
    files = files[i::k]
for f in files:
    lab = json.loads(f.read_text())
    if lab["family"] == "RANDOM" or (out / f"{f.stem}.npz").exists():
        continue
    img = cv2.imread(str(f.with_suffix(".jpg")))
    if a.ppb:
        src = lab["px_per_mm"] * lab["spec"]["blade_h"]
        if src > a.ppb:
            img = cv2.resize(img, None, fx=a.ppb / src, fy=a.ppb / src, interpolation=cv2.INTER_AREA)
    o = P.run(img)
    np.savez_compressed(out / f"{f.stem}.npz", top=o["top"], bot=o["bot"], M=o["M"], head=o.get("head"), target=o.get("target") or 0,
                        truth=np.array(lab["bitting"]), family=lab["family"], px_per_bh=o.get("px_per_bh") or 0,
                        far_offset=np.nan if o.get("far_offset") is None else o["far_offset"],
                        tilt=lab["view_tilt"], scores=o["scores"])
    n += 1
print("cached", n)
