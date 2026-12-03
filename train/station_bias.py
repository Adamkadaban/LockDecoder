"""Signed reader edge error at each cut's root flat (crop px; - = traced deeper than truth), by
station index counted from the tip, on labelled renders.
usage: python station_bias.py SRC_DIR [N] [--reader CKPT]"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import outline_mask, PX, invert_affine, apply_h  # noqa
from keyprofile import edges, x_col  # noqa
from pipeline import Pipeline  # noqa
ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("n", nargs="?", type=int, default=150)
ap.add_argument("--reader", default=None); a = ap.parse_args()
P = Pipeline(None, a.reader)
by = {}
for f in sorted(Path(a.src).glob("*.json"))[: a.n]:
    lab = json.loads(f.read_text())
    o = P.run(cv2.imread(str(f.with_suffix(".jpg"))))
    if not o["results"]:
        continue
    gt = outline_mask(lab["outline"], lab["H_vis"], o["M"])
    tp, _ = edges(o["prob"]); tg, _ = edges(gt)
    Minv = invert_affine(o["M"])
    flat = lab["spec"]["flat"]
    n = len(lab["roots"])
    for i, (x, y) in enumerate(lab["roots"]):
        # root flat centre and half-width in image px -> crop columns
        pts = apply_h(lab["H_vis"], [[x - flat / 2 + 0.05, y], [x + flat / 2 - 0.05, y]])
        cp = pts @ Minv[:, :2].T + Minv[:, 2]
        u0, u1 = sorted(int(round(c)) for c in cp[:, 0])
        if u1 <= u0:
            u1 = u0 + 1
        e = (tp[u0:u1 + 1] - tg[u0:u1 + 1]) * PX
        e = e[~np.isnan(e)]
        if len(e):
            # station index from the tip end of the key (0 = nearest the tip)
            from_tip = n - 1 - i if lab["stop"] != "tip" else n - 1 - i
            by.setdefault(from_tip, []).append(float(np.mean(e)))
for k in sorted(by):
    v = np.array(by[k])
    print(f"station {k} from tip: n={len(v)} mean {v.mean():+.2f} px  median {np.median(v):+.2f}  |e|>2px {np.mean(np.abs(v) > 2):.3f}")
