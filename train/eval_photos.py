"""Score your own labelled key photos, per key type.

Name each photo FAMILY_BITTING[_anything].jpg, e.g. KW1_25341_kitchen.jpg or SC1_37465_1.heic.png
(family ids as in engine/catalog.json; Sargent depth 0 is written as code 10, so use a dash-separated
bitting such as SA_1-10-3-5-2-7 when any code has two digits).

usage: python eval_photos.py DIR [--out OVERLAY_DIR]
"""
import os
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa
from family_report import lower95  # noqa
from pipeline import Pipeline, draw_result  # noqa

ROOT = Path(__file__).resolve().parent.parent
IDS = {f.id for f in D.FAMILIES}


def parse(name):
    parts = Path(name).stem.split("_")
    if len(parts) < 2 or parts[0] not in IDS:
        return None
    b = parts[1]
    codes = [int(c) for c in b.split("-")] if "-" in b else [int(c) for c in b]
    return parts[0], codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    P = Pipeline()  # LD_LOCATOR / LD_READER select other models
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    by = defaultdict(list)
    for f in sorted(Path(a.dir).iterdir()):
        lab = parse(f.name)
        if lab is None or f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        fam, truth = lab
        img = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(f)).convert("RGB")), cv2.COLOR_RGB2BGR)
        o = P.run(img)
        res = o["results"]
        auto = res[0] if res else None
        given = D.decode(o["top"], o["bot"], fixed=fam, px_per_bh=o.get("px_per_bh"),
                         far_offset=o.get("far_offset")) if res else []
        g = given[0]["codes"] if given else None
        auto_ok = bool(auto and auto["family"] == fam and auto["codes"] == truth)
        tier = D.confidence(res, o.get("px_per_bh"))
        by[fam].append((auto_ok, g == truth))
        print(f"{f.name:40s} truth {fam} {truth}  auto {auto['family'] if auto else '-'} "
              f"{auto['codes'] if auto else '-'} ({tier})  given {g}  {'OK' if g == truth else 'MISS'}")
        if out:
            draw_result(o, out / f"{f.stem}.jpg")
    print(f"\n{'family':6s} {'n':>3s} {'auto':>6s} {'given':>6s} {'given lb95':>10s}")
    for fam, rs in sorted(by.items()):
        n, ka, kg = len(rs), sum(r[0] for r in rs), sum(r[1] for r in rs)
        print(f"{fam:6s} {n:3d} {ka / n:6.3f} {kg / n:6.3f} {lower95(kg, n):10.3f}")


if __name__ == "__main__":
    main()
