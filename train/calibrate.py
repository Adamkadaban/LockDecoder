"""Fit the confidence tiers (decode.confidence) to real photos.

usage: python calibrate.py ROWS... [--kh-splits train,val] [--keynet-weight 0.25] [--high 0.65] [--low 0.10]

ROWS are row files with features (family_report rows, written by bench_decoder.py --rows). A logistic
model of "the automatic reading is exact" is fitted on features both decoders compute from the top
two results (decode.conf_vector), with sources (a video, post or listing; a KeyNet key) as groups.
Five-fold grouped cross-validation, repeated over five fold assignments, gives out-of-sample
probabilities. The thresholds are chosen on the real photos (not KeyNet): readings at or above the
high threshold were exact at least --high of the time, readings below the medium threshold at most
--low of the time. KeyNet photos are many, easy and of one type, so they get a lower weight in the
fit and only report how they fall into the tiers. Prints the coefficients and thresholds for
decode.py and decode.ts, a risk-coverage table and the cross-validated tier table, and writes them
to calibration.json next to the first row file.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
import eval_report as ER  # noqa: E402


def feats(f):
    """Features from a row's feat dict (decode.confidence computes the same from results)."""
    return D.conf_vector(f["err"], f["mm"], f["gap"], f["ppb"])


def fit_logistic(X, y, w, lam=1.0, iters=50):
    """Weighted L2-regularised logistic regression by Newton steps (no penalty on the intercept)."""
    Xb = np.c_[np.ones(len(X)), X]
    beta = np.zeros(Xb.shape[1])
    R = np.diag([0.0] + [lam] * X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ beta))
        g = Xb.T @ (w * (p - y)) + R @ beta
        Hm = Xb.T @ (Xb * (w * p * (1 - p))[:, None]) + R
        step = np.linalg.solve(Hm, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def predict(beta, X):
    return 1 / (1 + np.exp(-(beta[0] + X @ beta[1:])))


def high_threshold(p, y, target):
    """Lowest probability t such that the readings with p >= t were exact at least target of the time."""
    order = np.argsort(-p)
    prec = np.cumsum(y[order]) / np.arange(1, len(p) + 1)
    ok = np.nonzero(prec >= target)[0]
    return float(p[order][ok[-1]]) if len(ok) else 1.0


def low_threshold(p, y, target):
    """Highest probability t such that the readings with p < t were exact at most target of the time."""
    order = np.argsort(p)
    prec = np.cumsum(y[order]) / np.arange(1, len(p) + 1)
    ok = np.nonzero(prec <= target)[0]
    if not len(ok):
        return float(p.min())
    return float(p[order][ok[-1] + 1]) if ok[-1] + 1 < len(p) else 1.0


def cv_probs(X, y, w, clusters, lam, seeds=5):
    """Out-of-fold probabilities: five-fold grouped cross-validation, averaged over fold assignments."""
    groups = sorted(set(clusters))
    out = np.zeros((seeds, len(y)))
    for s in range(seeds):
        rng = np.random.default_rng(s)
        fold_of = {g: i % 5 for i, g in enumerate(rng.permutation(groups))}
        fold = np.array([fold_of[c] for c in clusters])
        for k in range(5):
            tr = fold != k
            out[s, ~tr] = predict(fit_logistic(X[tr], y[tr], w[tr], lam), X[~tr])
    return out.mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--kh-splits", default="train,val")
    ap.add_argument("--keynet-weight", type=float, default=0.25)
    ap.add_argument("--high", type=float, default=0.65)
    ap.add_argument("--low", type=float, default=0.10)
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    smap = ER.source_map()
    every = list(ER.load(a.rows, smap, set(a.kh_splits.split(","))).values())
    rows = [r for r in every if r.get("feat")]
    X = np.array([feats(r["feat"]) for r in rows])
    y = np.array([float(r["auto_ok"]) for r in rows])
    kn = np.array([r["cluster"].startswith("keynet:") for r in rows])
    w = np.where(kn, a.keynet_weight, 1.0)
    p_cv = cv_probs(X, y, w, [r["cluster"] for r in rows], a.lam)
    t_high = high_threshold(p_cv[~kn], y[~kn], a.high)
    t_med = low_threshold(p_cv[~kn], y[~kn], a.low)
    beta = fit_logistic(X, y, w, a.lam)
    undecoded = [r for r in every if not r.get("feat")]
    print(f"{len(rows)} decoded photos ({int((~kn).sum())} real, {int(kn.sum())} KeyNet), "
          f"{len({r['cluster'] for r in rows})} sources, {int(y.sum())} exact; "
          f"{len(undecoded)} photos without a reading (low)")
    print("coefficients (intercept, then decode.conf_vector order):", [round(float(b), 4) for b in beta])
    print(f"thresholds: high {t_high:.4f}, medium {t_med:.4f}")
    pw, yw = p_cv[~kn], y[~kn]
    order = np.argsort(-pw)
    print("real photos by cross-validated probability: top k, threshold, exact in top k, exact in band, KeyNet at or above")
    prev = 0
    for k in sorted({*range(10, len(pw), 10), len(pw)}):
        t = pw[order][k - 1]
        print(f"  {k:4d}  {t:.3f}  {100 * yw[order][:k].mean():5.1f}%  {100 * yw[order][prev:k].mean():5.1f}%  "
              f"{100 * np.mean(p_cv[kn] >= t) if kn.any() else 0:5.1f}%")
        prev = k
    old = np.array([r["tier"] for r in rows])
    new = np.where(p_cv >= t_high, "high", np.where(p_cv >= t_med, "medium", "low"))
    for name, tiers in (("current rule", old), ("calibrated (cross-validated)", new)):
        print(name)
        for t in ("high", "medium", "low"):
            for part, sel in (("real", ~kn), ("keynet", kn)):
                m = (tiers == t) & sel
                if m.sum():
                    print(f"  {t:6s} {part:6s} {int(m.sum()):4d} photos, exact {100 * y[m].mean():5.1f}%")
    json.dump(dict(beta=[float(b) for b in beta], high=t_high, medium=t_med),
              open(Path(a.rows[0]).parent / "calibration.json", "w"), indent=1)


if __name__ == "__main__":
    main()
