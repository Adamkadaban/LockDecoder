"""Real training outlines from KeyNet: the outline of the known code fitted to the traced edge, for the reader
(common.RealOutlines) and the ruler (calib.KeyNet). Only photos of the fine-tuning keys, never of the evaluation keys.

usage: python keynet_outlines.py OUT_DIR

The pipeline traces each photo; top(x) = a x + b + H0 ideal(x; code, sx, dx, k) is fitted to the traced edge over a grid of
(sx, dx, k). Fits with a large residual are left out, and only the blade between the shoulder and the last cut, and
the background past the tip, count in the loss.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import PX, RealOutlines  # noqa: E402
from decode import FAMILIES, XS, _ideal  # noqa: E402
from pipeline import Pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SC1 = next(f for f in FAMILIES if f.id == "SC1")
STATIONS = SC1.first + np.arange(SC1.pins) * SC1.spacing


def fit(top, roots):
    """(sx, dx, k), (a, b, H0) and the residual's median and 95th percentile of the best fit, or None."""
    best = None
    for k in np.arange(-0.04, 0.041, 0.02):
        for sx in np.arange(0.88, 1.121, 0.01):
            for dx in np.arange(-0.15, 0.151, 0.01):
                ideal = _ideal(SC1, STATIONS, roots, sx, dx, k)
                last = sx * STATIONS[-1] / (1 + k * STATIONS[-1]) + dx
                cols = np.isfinite(top) & (XS > dx + 0.08) & (XS < last + 0.3 * sx * SC1.spacing) & np.isfinite(ideal)
                if cols.sum() < 200:
                    continue
                A = np.c_[XS[cols], np.ones(cols.sum()), ideal[cols]]
                line = np.linalg.lstsq(A, top[cols], rcond=None)[0]
                off = np.abs(A @ line - top[cols])
                if best is None or np.median(off) < best[2]:
                    best = (sx, dx, k), line, np.median(off), np.percentile(off, 95)
    return best


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    P = Pipeline()
    left, up, W, H = RealOutlines.CANVAS
    x, y = left + (np.arange(W) + 0.5) / PX, up - (np.arange(H) + 0.5)[:, None] / PX
    kept = seen = 0
    for m in json.loads((ROOT / "data/keynet/meta.json").read_text()):
        if m["split"] != "test":
            continue
        roots = SC1.roots[[list(SC1.codes).index(c) for c in m["bitting"]]]
        for side in ("obverse", "reverse"):
            seen += 1
            name = f"{m['id']:03d}_{side}"
            img = cv2.imread(str(ROOT / f"data/keynet/png/{name}.png"))
            o = P.run(img, family="SC1")
            f = fit(o["top"], roots)
            if f is None or f[2] > 0.012 or f[3] > 0.05 or not 0.85 < f[1][2] < 1.15:
                continue
            (sx, dx, k), (a, b, H0) = f[:2]
            back = a * x + b
            top = back + H0 * np.interp(x, XS, np.nan_to_num(_ideal(SC1, STATIONS, roots, sx, dx, k)))
            near = np.clip(np.minimum((top - y) * PX + 0.5, (y - back) * PX + 0.5), 0, 1)

            def at(v):
                return sx * v / (1 + k * v) + dx
            past = x > at(STATIONS[-1] + SC1.tail) + 0.08
            near[:, past] = 0
            weight = np.zeros((H, W), np.uint8)
            weight[:, (((x > dx + 0.05) & (x < at(STATIONS[-1]) + 0.3 * sx * SC1.spacing)) | past) & (x < 4.2)] = 255
            cv2.imwrite(str(out / f"{name}.png"), img)
            np.savez_compressed(out / f"{name}.npz", M=o["M"], fit=np.array([sx, dx, k, a, b, H0]), stations=STATIONS, roots=roots,
                                near=(near * 255).astype(np.uint8), near_w=weight, far=np.zeros((H, W), np.uint8), far_w=np.zeros((H, W), np.uint8))
            kept += 1
    print(f"kept {kept} of {seen} photos")


if __name__ == "__main__":
    main()
