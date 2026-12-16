"""Cache pipeline outputs for arbitrary labelled photos (used for the BSides photo at several sizes
and the clear-photo renders). usage: python cache_photos.py pxl|clear OUT_DIR"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, str(Path(__file__).parent))
from pipeline import Pipeline  # noqa
ROOT = Path(__file__).resolve().parent.parent
P = Pipeline()  # LD_LOCATOR / LD_READER select other models


def save(out, name, img, truth, family):
    o = P.run(img)
    np.savez_compressed(out / f"{name}.npz", top=o["top"], bot=o["bot"], M=o["M"], target=o.get("target") or 0,
                        truth=np.array(truth), family=family, px_per_bh=o.get("px_per_bh") or 0,
                        far_offset=np.nan if o.get("far_offset") is None else o["far_offset"])


what, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
if what == "pxl":
    # The BSides photo is personal and not in the repository; its file name carries the label:
    # data/photos/bsides_<type>_<bitting>.jpg.
    src = sorted((ROOT / "data/photos").glob("bsides_*.jpg"))[0]
    _, family, code = src.stem.split("_")
    full = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(src)).convert("RGB")), cv2.COLOR_RGB2BGR)
    for sz in (8160, 6000, 5000, 4000, 3000, 2500, 2000, 1600, 1400):
        img = full if sz == 8160 else cv2.resize(full, None, fx=sz / 8160, fy=sz / 8160, interpolation=cv2.INTER_AREA)
        save(out, f"pxl_{sz}", img, [int(c) for c in code], family)
else:
    for f in sorted((ROOT / "data/synth/clear_v1").glob("*.json")):
        lab = json.loads(f.read_text())
        save(out, f.stem, cv2.imread(str(f.with_suffix(".jpg"))), lab["bitting"], lab["family"])
print("done")
