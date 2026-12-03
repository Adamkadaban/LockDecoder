"""Audit family recognition and test whether locator confidence predicts a correct family.

Run on the workstation: python train/family_audit.py runs/analysis/l5r9 ROWCACHE_HASH
Uses existing realdev/realtest caches; does not load images or change predictions.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def load(root, version, index, split):
    prefix = "real" + split
    expected = {Path(r["file"]).stem: r for r in index if r["split"] == split}
    path = root / f"{prefix}.rows.{version}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    names = {r["name"] for r in rows}
    if not expected or len(rows) != len(names) or names != expected.keys():
        raise ValueError(f"{path}: expected one row per indexed {split} photo")
    keys, families, scores, correct, exact, count_status = [], [], [], [], [], []
    for r in rows:
        meta = expected[r["name"]]
        if "error" in r or meta["family"] != r["family"]:
            raise ValueError(f"{path}: cached evaluation error or family label mismatch")
        with np.load(root / prefix / (r["name"] + ".npz")) as cache:
            peaks = cache["scores"]
            if peaks.shape != (4,) or not np.all(np.isfinite(peaks)) or np.any((peaks < 0) | (peaks > 1)):
                raise ValueError("Invalid locator scores in cache")
            scores.append(min(peaks[:3]))
        keys.append(meta["kid"])
        families.append(r["family"])
        correct.append(r["auto_fam"] == r["family"])
        exact.append(r["auto_ok"])
        if r["auto_fam"] is None:
            count_status.append("no result")
        else:
            count_status.append("right" if len(r["auto_codes"]) == len(r["truth"]) else "wrong")
    return keys, np.array(families), np.array(scores), np.array(correct), np.array(exact), np.array(count_status)


def weights(keys):
    counts = Counter(keys)
    return np.array([1 / counts[k] for k in keys])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rowcache_hash")
    parser.add_argument("--index", type=Path, default=Path("data/real_web/index.json"))
    args = parser.parse_args()
    index = json.loads(args.index.read_text())
    dev, test = [load(args.root, args.rowcache_hash, index, split) for split in ("dev", "test")]
    dk, _, dx, dy, _, _ = dev
    tk, families, tx, ty, exact, count = test
    if set(dk) & set(tk):
        raise ValueError("Physical key in both splits")
    w, tw = weights(dk), weights(tk)
    scale = np.sqrt(np.average((dx - np.average(dx, weights=w)) ** 2, weights=w))
    if scale == 0 or len(np.unique(dy)) < 2:
        raise ValueError("Development set has no variation in score or correctness")
    mean = np.average(dx, weights=w)
    design = np.column_stack((np.ones(len(dx)), (dx - mean) / scale))

    def objective(coeff):
        logit = design @ coeff
        # One unit of weight per physical key, fixed L2 penalty on slope only.
        return (w @ (np.logaddexp(0, logit) - dy * logit) + 0.5 * coeff[1] ** 2,
                design.T @ (w * (expit(logit) - dy)) + np.array([0, coeff[1]]))

    fit = minimize(objective, [0., 0.], jac=True, method="BFGS")
    if not fit.success:
        raise RuntimeError(f"Calibration fit failed: {fit.message}")
    baseline = np.average(dy, weights=w)
    pred = expit(fit.x[0] + fit.x[1] * (tx - mean) / scale)
    print(f"Development: {len(dk)} photos, {len(set(dk))} keys. Test: {len(tk)} photos, {len(set(tk))} keys.")
    print(f"{'family':8} {'photos':>6} {'no result':>9} {'wrong count':>11} {'count OK':>8} {'type OK':>8} {'exact':>6}")
    for f in [*sorted(set(families)), "all"]:
        mask = np.ones(len(tk), dtype=bool) if f == "all" else families == f
        print(f"{f:8} {mask.sum():6d} {(count[mask]=='no result').sum():9d} {(count[mask]=='wrong').sum():11d}"
              f" {(count[mask]=='right').sum():8d} {ty[mask].sum():8d} {exact[mask].sum():6d}")
    print("Physical-key-weighted family correctness:", f"{np.average(ty, weights=tw):.1%}")
    print("Physical-key-weighted test Brier score (lower is better):")
    print(f"  constant development rate ({baseline:.1%}): {np.average((baseline - ty)**2, weights=tw):.4f}")
    print(f"  one-feature locator-confidence probe: {np.average((pred - ty)**2, weights=tw):.4f}")


if __name__ == "__main__":
    main()
