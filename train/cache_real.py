"""Cache traced edges for labelled real photos (FAMILY_BITTING_x.jpg) so decoder variants can be
compared offline. usage: python cache_real.py PHOTO_DIR OUT_DIR"""
import os
import sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, str(Path(__file__).parent))
import pipeline as PL
PL.CACHE_ONLY = True
from pipeline import Pipeline  # noqa
from eval_photos import parse  # noqa
ROOT = Path(__file__).resolve().parent.parent
P = Pipeline()  # LD_LOCATOR / LD_READER select other models
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for f in sorted(Path(sys.argv[1]).iterdir()):
    lab = parse(f.name)
    if lab is None or f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        continue
    img = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(f)).convert("RGB")), cv2.COLOR_RGB2BGR)
    o = P.run(img)
    np.savez_compressed(out / f"{f.stem}.npz", top=o["top"], bot=o["bot"], M=o["M"], head=o.get("head"), target=o.get("target") or 0,
                        truth=np.array(lab[1]), family=lab[0], px_per_bh=o.get("px_per_bh") or 0,
                        far_offset=np.nan if o.get("far_offset") is None else o["far_offset"], scores=o["scores"])
print("ok")
