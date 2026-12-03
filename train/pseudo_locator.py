"""Real locator training data from KeyNet: for each photo of the fine-tune split ("test", never the
evaluation split "val"), the shipped pipeline locates and decodes the key with its type given; when
it reads the known bitting exactly, the landmarks it used are taken as right and written as a
locator label (image + JSON in the render label format, landmarks in image pixels).

usage: python pseudo_locator.py OUT_DIR [--split test]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
from common import LANDMARKS  # noqa: E402
from pipeline import Pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIRST_ID = 12000000  # file numbers (is_val splits on them); clear of every render seed range


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    P = Pipeline()
    meta = [m for m in json.load(open(ROOT / "data/keynet/meta.json")) if m["split"] == a.split]
    kept = 0
    for m in meta:
        for s, side in enumerate(("obverse", "reverse")):
            img = cv2.imread(str(ROOT / f"data/keynet/png/{m['id']:03d}_{side}.png"))
            o = P.run(img)
            if not o["results"]:
                continue
            given = D.decode(o["top"], o["bot"], fixed="SC1", px_per_bh=o.get("px_per_bh"), far_offset=o.get("far_offset"))
            if not given or given[0]["codes"] != m["bitting"]:
                continue
            idx = FIRST_ID + 2 * m["id"] + s
            cv2.imwrite(str(a.out / f"{idx}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            lm = {k: [float(v) for v in p] for k, p in zip(LANDMARKS, np.asarray(o["landmarks"])[:4])}
            (a.out / f"{idx}.json").write_text(json.dumps(dict(landmarks=lm, H_vis=np.eye(3).tolist(), family="SC1",
                                                               bitting=m["bitting"], source=f"keynet {m['id']:03d}_{side}")))
            kept += 1
    print(f"kept {kept} of {2 * len(meta)} photos")


if __name__ == "__main__":
    main()
