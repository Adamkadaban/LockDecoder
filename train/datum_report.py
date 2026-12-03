"""Datum of the true bitting versus the decoded one on cached real photos (type given).

For each photo, fits the true codes and the decoded codes to the traced edge (best alignment) and
prints their datum offset beta (blade-back shift, bh), depth scale ratio a = gamma / sx and fit error.
A systematic beta or a for the truth points at a biased traced edge or datum, not a search problem.

usage: python datum_report.py CACHE_DIR [CACHE_DIR ...]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
from truth_fit import fit_codes  # noqa: E402


def one(path):
    d = np.load(path, allow_pickle=True)
    fam = str(d["family"]) if "family" in d else "SC1"
    truth = d["truth"].tolist()
    top, bot = d["top"].astype(float), d["bot"].astype(float)
    if not np.isfinite(top).any():
        return None
    ppb = float(d["px_per_bh"]) if "px_per_bh" in d and float(d["px_per_bh"]) > 0 else \
        180 * min(float(np.sqrt(abs(np.linalg.det(d["M"][:, :2])))), float(d["target"]) or 1.0)
    off = float(d["far_offset"]) if "far_offset" in d else np.nan
    res = D.decode(top, bot, fixed=fam, px_per_bh=ppb, far_offset=off if np.isfinite(off) else None)
    if not res:
        return None
    best = res[0]
    f = next(x for x in D.FAMILIES if x.id == fam)
    if len(truth) != f.pins:
        return None
    h, xsh = D.blade_heights(top, bot)
    xtip = D.tip_x(h)
    g = lambda c, s, st: np.arange(c - s, c + s + 1e-9, st)  # noqa: E731
    tf = fit_codes(f, h, xtip, truth, g(best["sx"], 0.1, 0.02), g(best["dx"], 0.08, 0.02), g(best["k"], 0.02, 0.02))
    if tf is None:
        return None
    diff = np.array(best["codes"]) - np.array(truth)
    return (path.parent.name, path.stem, fam, float(np.mean(diff)), best["beta"], best["gamma"] / best["sx"], best["err"],
            tf["beta"], tf["gamma"] / tf["sx"], tf["err"], ppb)


def main():
    files = [p for c in sys.argv[1:] for p in sorted(Path(c).glob("*.npz"))]
    with Pool(6) as pool:
        rows = [r for r in pool.map(one, files) if r]
    print(f"{'set':8s} {'photo':34s} {'fam':5s} {'shift':>6s} | {'beta':>6s} {'a':>5s} {'err':>6s} | truth {'beta':>6s} {'a':>5s} {'err':>6s}")
    for r in rows:
        if r[3] != 0:
            print(f"{r[0]:8s} {r[1][:34]:34s} {r[2]:5s} {r[3]:+6.2f} | {r[4]:+6.3f} {r[5]:5.3f} {r[6]:6.4f} | "
                  f"      {r[7]:+6.3f} {r[8]:5.3f} {r[9]:6.4f}")
    for name in sorted({r[0] for r in rows}):
        rs = [r for r in rows if r[0] == name]
        ok = [r for r in rs if r[3] == 0]
        bad = [r for r in rs if r[3] != 0]
        def m(rr, i):
            return np.median([r[i] for r in rr]) if rr else np.nan
        print(f"{name}: n {len(rs)}; correct: median beta {m(ok, 4):+.3f} a {m(ok, 5):.3f}; wrong: decoded beta {m(bad, 4):+.3f} "
              f"a {m(bad, 5):.3f}, truth beta {m(bad, 7):+.3f} a {m(bad, 8):.3f}")


if __name__ == "__main__":
    main()
