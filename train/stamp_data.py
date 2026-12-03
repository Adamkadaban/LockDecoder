"""Head crops for the stamped-code reader: the key head in the canonical key frame (blade to the
right, bitting edge up), never mirrored, from the pipeline's crop affine.

usage: python stamp_data.py OUT_DIR   (KeyNet: data/keynet/png, labels from data/keynet/meta.json)
Writes OUT_DIR/{id}_{side}.png and OUT_DIR/labels.json ({name: {"code": str, "split": str}}; the
reverse side carries the stamped bitting, the obverse the brand only, so its code is "").
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as PL  # noqa: E402
from common import PX, X0, Y1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# Head window in blade heights (bh): x from the shoulder (0) toward the bow, y up from the blade back.
HX = (-2.7, 0.15)
HY = (-1.05, 2.05)
RES = 48  # px per bh


def head_affine(M):
    """2x3 affine from head-crop pixels to image pixels."""
    s = PX / RES
    T = np.array([[s, 0, (HX[0] - X0) * PX + 0.5 * s - 0.5],
                  [0, s, (Y1 - HY[1]) * PX + 0.5 * s - 0.5],
                  [0, 0, 1]])
    return (np.vstack([M, [0, 0, 1]]) @ T)[:2]


def head_crop(img, M):
    A = head_affine(M)
    w, h = round((HX[1] - HX[0]) * RES), round((HY[1] - HY[0]) * RES)
    scale = np.sqrt(abs(np.linalg.det(A[:, :2])))
    if scale > 1.2:  # area-downsample very fine sources first
        f = 1.0 / scale
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        A = A * f
    out = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    if np.linalg.det(A[:, :2]) < 0:  # the canonical frame mirrors this view: undo it so text reads normally
        out = cv2.flip(out, 0)
    return out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    PL.CACHE_ONLY = True
    P = PL.Pipeline()
    labels = {}
    for m in json.loads((ROOT / "data/keynet/meta.json").read_text()):
        for side in ("obverse", "reverse"):
            name = f"{m['id']:03d}_{side}"
            img = cv2.imread(str(ROOT / f"data/keynet/png/{name}.png"))
            o = P.run(img)
            if not np.isfinite(o["top"]).any():
                continue
            cv2.imwrite(str(out / f"{name}.png"), head_crop(img, o["M"]))
            labels[name] = dict(code="".join(map(str, m["bitting"])) if side == "reverse" else "", split=m["split"])
    (out / "labels.json").write_text(json.dumps(labels, indent=0))
    print("wrote", len(labels))


if __name__ == "__main__":
    main()
