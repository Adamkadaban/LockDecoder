"""Renders where a person could not see the key edge: the bands just inside and just outside the
key outline are both mostly clipped (white) or mostly black. Flagged renders are listed so
benchmarks can exclude them (family_report.py --exclude) instead of counting decoder failures.
usage: python visibility.py SRC_DIR [OUT.json]  (OUT: list of invisible render names)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import apply_h  # noqa

CLIP = 0.6  # fraction of clipped pixels in both bands above which the edge is invisible


def invisible(img, lab):
    pts = apply_h(lab["H_vis"], np.array(lab["outline"], np.float64).reshape(-1, 2))
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
    bh = lab["px_per_mm"] * lab["spec"]["blade_h"]
    r = max(2, int(round(0.08 * bh)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inner = (m > 0) & (cv2.erode(m, k) == 0)
    outer = (cv2.dilate(m, k) > 0) & (m == 0)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if inner.sum() < 50 or outer.sum() < 50:
        return True
    hi = min((g[inner] >= 250).mean(), (g[outer] >= 250).mean())
    lo = min((g[inner] <= 5).mean(), (g[outer] <= 5).mean())
    return bool(max(hi, lo) > CLIP)


def one(f):
    lab = json.loads(f.read_text())
    img = cv2.imread(str(f.with_suffix(".jpg")))
    return f.stem, invisible(img, lab)


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.json"))
    with Pool(4) as p:
        res = dict(p.map(one, files))
    bad = sorted(k for k, v in res.items() if v)
    out = sys.argv[2] if len(sys.argv) > 2 else "/dev/stdout"
    Path(out).write_text(json.dumps(bad))
    print(f"n={len(res)} invisible: {len(bad)}", file=sys.stderr)
