"""Pseudo-label real KeyNet photos with the exact spec outline of their known bitting.

For each photo in the fine-tune split, the pipeline gives a crop and a measured top edge. We fit
  top(x) = a*x + b + H0 * ideal(x; true bitting, sx, dx, k)
over a grid of (sx, dx, k) with linear least squares for (a, b, H0). The back line a*x+b and the
true cut profile then define a label mask; columns outside the blade are marked "ignore".
Fits with a large residual are rejected.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CH, CW, PX, X0, Y1  # noqa
from decode import FAMILIES, XS, _ideal  # noqa
from keyprofile import edges  # noqa
from pipeline import Pipeline  # noqa

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/keynet/pseudo"
SC1 = [f for f in FAMILIES if f.id == "SC1"][0]


def fit(top, bitting):
    idx = np.array([list(SC1.codes).index(c) for c in bitting])
    roots = SC1.roots[idx]
    xs_true = SC1.first + np.arange(SC1.pins) * SC1.spacing
    best = None
    valid = ~np.isnan(top)
    for k in np.arange(-0.04, 0.041, 0.02):
        for sx in np.arange(0.88, 1.121, 0.01):
            for dx in np.arange(-0.15, 0.151, 0.01):
                ideal = _ideal(SC1, xs_true, roots, sx, dx, k)
                last = sx * xs_true[-1] / (1 + k * xs_true[-1]) + dx
                cols = valid & (XS > dx + 0.08) & (XS < last + 0.3 * sx * SC1.spacing) & ~np.isnan(ideal)
                if cols.sum() < 200:
                    continue
                A = np.c_[XS[cols], np.ones(cols.sum()), ideal[cols]]
                sol, *_ = np.linalg.lstsq(A, top[cols], rcond=None)
                resid = np.abs(A @ sol - top[cols])
                err = np.median(resid)
                if best is None or err < best[0]:
                    best = (err, sx, dx, k, sol, cols, np.percentile(resid, 95))
    return best


def main(split="test", limit=None):
    P = Pipeline(sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else None)
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = [m for m in json.load(open(ROOT / "data/keynet/meta.json")) if m["split"] == split][:limit]
    kept = rej = 0
    for m in meta:
        for side in ("obverse", "reverse"):
            img = cv2.imread(str(ROOT / f"data/keynet/png/{m['id']:03d}_{side}.png"))
            out = P.run(img, family="SC1")
            top, _ = edges(out["prob"])
            b = fit(top, m["bitting"])
            if b is None:
                rej += 1
                continue
            err, sx, dx, k, (a, bb, H0), cols, p95 = b
            if err > 0.012 or p95 > 0.05 or not (0.85 < H0 < 1.15):
                rej += 1
                continue
            idx = np.array([list(SC1.codes).index(c) for c in m["bitting"]])
            ideal = _ideal(SC1, SC1.first + np.arange(SC1.pins) * SC1.spacing, SC1.roots[idx], sx, dx, k)
            ytop = a * XS + bb + H0 * ideal
            ybot = a * XS + bb
            vtop = (Y1 - ytop) * PX - 0.5
            vbot = (Y1 - ybot) * PX - 0.5
            vv = np.arange(CH)[:, None]
            mask = np.clip(np.minimum(vv - vtop[None, :] + 0.5, vbot[None, :] - vv + 0.5), 0, 1).astype(np.float32)
            weight = np.zeros_like(mask)
            # Supervise the blade between the shoulder region and just before the tip,
            # plus the guaranteed background past the nominal tip so real-photo fine-tuning
            # does not bleed past the tip into shadow/chamfer.
            last = sx * (SC1.first + 4 * SC1.spacing) / (1 + k * (SC1.first + 4 * SC1.spacing)) + dx
            tip_true = (SC1.first + 4 * SC1.spacing) + SC1.tail
            tip_x = sx * tip_true / (1 + k * tip_true) + dx
            colmask = (XS > dx + 0.05) & (XS < last + 0.3 * sx * SC1.spacing)
            bgmask = XS > tip_x + 0.08
            mask[:, bgmask] = 0.0
            weight[:, colmask | bgmask] = 1.0
            stem = f"{m['id']:03d}_{side}"
            cv2.imwrite(str(out_dir / f"{stem}_crop.png"), out["crop"])
            np.savez_compressed(out_dir / f"{stem}.npz", mask=mask, weight=weight)
            kept += 1
    print(f"kept {kept} rejected {rej}")


if __name__ == "__main__":
    main()
