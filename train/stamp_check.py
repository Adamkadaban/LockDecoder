"""Check OCR'd stamped-code candidates against the traced edge.

A candidate is used only if it is a valid bitting for the decoded key type (right number of cuts,
codes in the depth table, MACS) and fits the traced edge almost as well as the edge decode itself
(within TOL in the decoder's error units). An OCR misreading of one digit moves a cut by several
depth steps, so it fits the edge clearly worse and is rejected.

usage: python stamp_check.py CACHE_DIR OCR.json [--family SC1] [--tol 0.002]
CACHE_DIR holds pipeline caches (*.npz with top, bot, truth, px_per_bh, far_offset); OCR.json maps the
same photo names to [[digits, confidence], ...] from stamp_ocr.py.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
from truth_fit import fit_codes  # noqa: E402

ARGS = None


def valid(f, codes):
    return (len(codes) == f.pins and all(c in f.codes for c in codes) and
            all(abs(a - b) <= f.macs for a, b in zip(codes, codes[1:])))


def stamp_choice(f, h, xtip, best, cands, tol):
    """The highest-confidence candidate consistent with the edge, or None."""
    for digits, conf in cands:
        codes = [int(c) for c in digits]
        if not valid(f, codes):
            continue
        if codes == best["codes"]:
            return codes
        g = lambda c, s: np.arange(c - s, c + s + 1e-9, s / 2)  # noqa: E731
        r = fit_codes(f, h, xtip, codes, g(best["sx"], 0.02), g(best["dx"], 0.02), g(best["k"], 0.01))
        if r is not None and r["err"] <= best["err"] + tol:
            return codes
    return None


def one(path):
    d = np.load(path, allow_pickle=True)
    fam = ARGS.family or (str(d["family"]) if "family" in d else "SC1")
    truth = d["truth"].tolist()
    top, bot = d["top"].astype(float), d["bot"].astype(float)
    if not np.isfinite(top).any():
        return dict(name=path.stem, edge=False, combined=False, stamp=None)
    ppb = float(d["px_per_bh"]) if "px_per_bh" in d and float(d["px_per_bh"]) > 0 else \
        180 * min(float(np.sqrt(abs(np.linalg.det(d["M"][:, :2])))), float(d["target"]) or 1.0)
    off = float(d["far_offset"]) if "far_offset" in d else np.nan
    res = D.decode(top, bot, fixed=fam, px_per_bh=ppb, far_offset=off if np.isfinite(off) else None)
    if not res:
        return dict(name=path.stem, edge=False, combined=False, stamp=None)
    best = res[0]
    f = next(x for x in D.FAMILIES if x.id == fam)
    h, _ = D.blade_heights(top, bot)
    stamp = stamp_choice(f, h, D.tip_x(h), best, OCR.get(path.stem, []), ARGS.tol)
    final = stamp or best["codes"]
    return dict(name=path.stem, edge=best["codes"] == truth, combined=final == truth, stamp=stamp,
                stamp_ok=stamp == truth if stamp else None)


def main():
    global ARGS, OCR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("ocr", type=Path)
    ap.add_argument("--family", default="")
    ap.add_argument("--tol", type=float, default=0.002)
    ap.add_argument("--procs", type=int, default=6)
    ARGS = ap.parse_args()
    OCR = json.loads(ARGS.ocr.read_text())
    files = sorted(ARGS.cache.glob("*.npz"))
    with Pool(ARGS.procs, initializer=globals().update, initargs=({"ARGS": ARGS, "OCR": OCR},)) as pool:
        rows = pool.map(one, files)
    for side in ("reverse", "obverse", ""):
        rs = [r for r in rows if r["name"].endswith(side)]
        n = len(rs)
        st = [r for r in rs if r["stamp"]]
        print(f"{side or 'all':8s} n {n:4d}  edge exact {sum(r['edge'] for r in rs) / n:6.1%}  with stamp check "
              f"{sum(r['combined'] for r in rs) / n:6.1%}  stamp used {len(st):4d} (wrong {sum(not r['stamp_ok'] for r in st)})")


OCR = {}

if __name__ == "__main__":
    main()
