"""Checks a key type's catalog geometry against labelled real photos: rescales the blank (blade height,
and with it every catalog length in blade heights) and reports, per scale, how well the labelled
bitting fits the traced edge and how many photos decode exactly with the type given. A spec that is
right fits best at scale 1; a real blank taller than the catalog shows up as a better fit above 1.

usage: python spec_fit.py CACHE_DIR [CACHE_DIR ...] [--scales 0.94,0.96,...] [--families AM,AM5]
(caches from cache_real.py; each photo's key type and bitting are read from the cache)
"""
import argparse
import dataclasses
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
from truth_fit import fit_codes  # noqa: E402


def scaled(f: D.Fam, s: float) -> D.Fam:
    """The same key type on a blank s times as tall: every length in blade heights shrinks by s."""
    return dataclasses.replace(f, first=f.first / s, spacing=f.spacing / s, roots=f.roots / s, flat=f.flat / s,
                               increment=f.increment / s, tail=f.tail / s)


def one(args):
    path, s = args
    d = np.load(path, allow_pickle=True)
    fam, truth = str(d["family"]), d["truth"].tolist()
    top, bot = d["top"].astype(float), d["bot"].astype(float)
    if not np.isfinite(top).any():
        return path.stem, fam, s, None, None
    M = d["M"]
    ppb = 180 * min(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), float(d["target"]) or 1.0)
    off = float(d["far_offset"]) if "far_offset" in d and np.isfinite(d["far_offset"]) else None
    i = next(k for k, f in enumerate(D.FAMILIES) if f.id == fam)
    orig = D.FAMILIES[i]
    D.FAMILIES[i] = f = scaled(orig, s)
    try:
        res = D.decode(top, bot, fixed=fam, px_per_bh=ppb, far_offset=off)
        h, xsh = D.blade_heights(top, bot)
        if h is None:
            return path.stem, fam, s, None, None
        xtip = D.tip_x(h)
        tf = fit_codes(f, h, xtip, truth, np.arange(0.88, 1.125, 0.01), np.arange(xsh - 0.08, xsh + 0.085, 0.02),
                       np.arange(-0.04, 0.045, 0.02) if f.stop == "shoulder" else np.arange(-0.04, 0.045, 0.01))
        ok = bool(res) and res[0]["codes"] == truth
        return path.stem, fam, s, (tf["err"] if tf else None), ok
    finally:
        D.FAMILIES[i] = orig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("caches", nargs="+", type=Path)
    ap.add_argument("--scales", default="0.94,0.97,1.0,1.03,1.06,1.09,1.12")
    ap.add_argument("--families", default="")
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    scales = [float(x) for x in a.scales.split(",")]
    want = set(a.families.split(",")) if a.families else None
    files = [p for c in a.caches for p in sorted(c.glob("*.npz"))
             if want is None or str(np.load(p, allow_pickle=True)["family"]) in want]
    with Pool(a.procs) as pool:
        rows = pool.map(one, [(p, s) for p in files for s in scales], chunksize=1)
    by = defaultdict(lambda: defaultdict(list))
    for name, fam, s, err, ok in rows:
        if err is not None:
            by[fam][s].append((name, err, ok))
    for fam in sorted(by):
        print(f"{fam}:")
        for s in scales:
            r = by[fam][s]
            if not r:
                continue
            errs = np.array([e for _, e, _ in r])
            print(f"  scale {s:.2f}  photos {len(r):2d}  label fit median {np.median(errs):.4f} mean {errs.mean():.4f}"
                  f"  exact with type given {sum(ok for *_, ok in r)}")
        best = defaultdict(list)
        for s in scales:
            for name, e, _ in by[fam][s]:
                best[name].append((e, s))
        print("  best scale per photo: " + ", ".join(f"{n} {min(v)[1]:.2f}" for n, v in sorted(best.items())))


if __name__ == "__main__":
    main()
