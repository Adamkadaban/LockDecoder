"""Reader edge accuracy on labelled renders: traced top edge vs the ground-truth outline, in the
pipeline's own final crop. Separates reader precision from decoder behaviour.
usage: python reader_edge_error.py SRC_DIR [N] [--reader CKPT] [--dump OUT.json]"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import outline_mask, PX  # noqa
from keyprofile import edges  # noqa
from pipeline import Pipeline  # noqa
import decode as D  # noqa

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("n", nargs="?", type=int, default=100)
ap.add_argument("--reader", default=None)
ap.add_argument("--dump", default="")
a = ap.parse_args()
P = Pipeline(None, a.reader)
rows = []
for f in sorted(Path(a.src).glob("*.json"))[: a.n]:
    lab = json.loads(f.read_text())
    img = cv2.imread(str(f.with_suffix(".jpg")))
    o = P.run(img)
    if not o["results"]:
        continue
    gt = outline_mask(lab["outline"], lab["H_vis"], o["M"])
    t_pred, _ = edges(o["prob"])
    t_gt, _ = edges(gt)
    # Bitting region in crop columns: from the shoulder to the last cut + a bit (key-frame mm -> bh).
    bh = lab["spec"]["blade_h"]
    last = max(x for x, _ in lab["roots"]) / bh
    m = (D.XS > 0.05) & (D.XS < last + 0.1) & ~np.isnan(t_pred) & ~np.isnan(t_gt)
    e = (t_pred - t_gt)[m] * PX  # crop px, + = predicted edge too high (cut reads shallow)
    rows.append(dict(name=f.stem, family=lab["family"], med=float(np.median(np.abs(e))), p95=float(np.percentile(np.abs(e), 95)),
                     bias=float(np.median(e)), mx=float(np.max(np.abs(e))), ppb=float(o["px_per_bh"]),
                     step_px=float(lab["spec"]["increment"] / bh * PX)))
med = np.array([r["med"] for r in rows]); p95 = np.array([r["p95"] for r in rows]); bias = np.array([r["bias"] for r in rows])
print(f"n={len(rows)} median|err| px: {np.median(med):.2f} (images' 90th pct {np.percentile(med, 90):.2f}); "
      f"p95|err| median {np.median(p95):.2f}; bias median {np.median(bias):+.2f} (5..95: {np.percentile(bias, 5):+.2f}..{np.percentile(bias, 95):+.2f})")
if a.dump:
    Path(a.dump).write_text(json.dumps(rows))
