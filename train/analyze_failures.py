"""Failure-pattern analysis on KeyNet: image properties and pipeline diagnostics vs correctness.

Writes runs/analysis/keynet_features.json and prints accuracy by bins.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from decode import FAMILIES, XS, _ideal, blade_frame  # noqa
from keyprofile import edges  # noqa
from pipeline import Pipeline  # noqa

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs/analysis"
SC1 = [f for f in FAMILIES if f.id == "SC1"][0]


def truth_fit(top, bitting):
    """Best fit of the true SC1 profile to the measured top edge (free alignment and datum)."""
    idx = np.array([list(SC1.codes).index(c) for c in bitting])
    xs_true = SC1.first + np.arange(5) * SC1.spacing
    best = None
    valid = ~np.isnan(top)
    for k in (-0.03, 0.0, 0.03):
        for sx in np.arange(0.9, 1.101, 0.01):
            for dx in np.arange(-0.12, 0.121, 0.01):
                ideal = _ideal(SC1, xs_true, SC1.roots[idx], sx, dx, k)
                last = sx * xs_true[-1] / (1 + k * xs_true[-1]) + dx
                cols = valid & (XS > dx + 0.08) & (XS < last + sx * SC1.flat / 2 + 0.03) & ~np.isnan(ideal)
                if cols.sum() < 150:
                    continue
                A = np.c_[XS[cols], np.ones(cols.sum()), ideal[cols]]
                sol, *_ = np.linalg.lstsq(A, top[cols], rcond=None)
                err = float(np.mean(np.abs(A @ sol - top[cols])))
                if best is None or err < best[0]:
                    best = (err, sx, dx, k, sol)
    return best


def main(n=184):
    P = Pipeline()
    meta = [m for m in json.load(open(ROOT / "data/keynet/meta.json")) if m["split"] == "val"][:n]
    rows = []
    for m in meta:
        for side in ("obverse", "reverse"):
            img = cv2.imread(str(ROOT / f"data/keynet/png/{m['id']:03d}_{side}.png"))
            out = P.run(img)
            res = out["results"]
            sc1 = [r for r in res if r["family"] == "SC1"]
            sc1 = sc1[0] if sc1 else None
            M = out["M"]
            scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))  # source px per crop px
            ex = M[:, 0]
            angle = float(np.degrees(np.arctan2(ex[1], ex[0])))
            # Blade region stats in the crop.
            crop = out["crop"]
            prob = out["prob"]
            blade = prob > 0.5
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
            bg = (prob < 0.05)
            sharp = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
            contrast = float(abs(gray[blade].mean() - gray[bg].mean())) if blade.any() and bg.any() else 0.0
            tf = truth_fit(out["top"], m["bitting"])
            rows.append(dict(
                id=m["id"], side=side, truth=m["bitting"],
                pred=sc1["codes"] if sc1 else None, sc1_err=sc1["err"] if sc1 else None,
                auto=(res[0]["family"], res[0]["codes"]) if res else None, auto_err=res[0]["err"] if res else None,
                key_ok=bool(sc1 and sc1["codes"] == m["bitting"]),
                auto_ok=bool(res and res[0]["family"] == "SC1" and res[0]["codes"] == m["bitting"]),
                truth_fit_err=tf[0] if tf else None,
                px_per_bh=180 * scale, angle=angle, sharp=sharp, contrast=contrast,
                bright=float(gray[blade].mean()) if blade.any() else None,
                sat=float(hsv[..., 1][blade].mean()) if blade.any() else None,
                hue=float(hsv[..., 0][blade].mean()) if blade.any() else None,
                lm_score=float(min(out["scores"][:3])), target=out.get("target"),
                max_depth=max(m["bitting"]), min_depth=min(m["bitting"]),
                max_adjacent=int(max(abs(a - b) for a, b in zip(m["bitting"], m["bitting"][1:]))),
            ))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "keynet_features.json").write_text(json.dumps(rows))
    print("saved", len(rows))


if __name__ == "__main__":
    main()
