"""Learn rank.py's weights: a conditional logit over every candidate code of every key type.

usage: python fit_rank.py tables OUT.pkl CACHE_DIR... [--given] [--procs N]   candidate features of cached edges
       python fit_rank.py fit TABLES.pkl... [--test TABLES.pkl...] [--head HEAD.npz...] [--reps N]

`tables` decodes the caches of cache_bench.py or pipeline.py with every candidate kept. `fit` reports exact
accuracy on photos from sources the weights have not seen (ten folds by source, repeated), then the weights
fitted to everything. Weights of error terms cannot turn positive. A name before a colon scales a set in the
fit (0.3:keynet.pkl); sets given with --test are only scored.
"""
import argparse
import glob
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
import rank as K  # noqa: E402

HEADS = {"KW1": 0, "KW10": 0, "KW1P": 0, "SC1": 1, "SC4": 1, "AM": 2, "AM5": 2}  # head.py classes; others 3
FREE = ("spacing", "height", "spacing*height")  # every other weight is at most 0


def source(name):
    """Photos of one key or from one numbered source share a group."""
    m = re.match(r"([A-Z0-9]+)_(\d+)_([a-z]+)_?(\d*)", name)
    if not m:
        return name[:3]
    return m[3] + m[4] if m[3] == "src" else m[1] + m[2] + m[3]


def one(a):
    path, given = a
    D.KEEP_TABLE = True
    z = np.load(path, allow_pickle=True)
    fam = (str(z["family"]) if "family" in z else "") or "SC1"
    off = float(z["far_offset"]) if "far_offset" in z else np.nan
    R = D.decode(z["top"].astype(float), z["bot"].astype(float), fixed=fam if given else None,
                 px_per_bh=float(z["px_per_bh"]) or 50.0, far_offset=off if np.isfinite(off) else None)
    truth = (fam, tuple(int(v) for v in z["truth"]))
    label, rows = [], []
    for r in R:
        codes, F = r["table"]
        label += [(r["family"], tuple(int(v) for v in c)) for c in codes]
        rows.append(F.astype(np.float32))
    top = min(R, key=lambda r: r["score"]) if R else None
    return dict(name=Path(path).stem, family=fam, set=Path(path).parent.name, ok=bool(top) and (top["family"], tuple(top["codes"])) == truth,
                y=[i for i, v in enumerate(label) if v == truth], X=np.concatenate(rows) if rows else np.zeros((0, len(K.FEATURES) - 1)),
                fam=[v[0] for v in label], codes=[v[1] for v in label])


def fit(T, l2=0.3):
    from scipy.optimize import minimize
    T = [t for t in T if t["y"]]
    n = len(K.FEATURES)

    def f(b):
        L, g = l2 * b @ b, 2 * l2 * b
        for t in T:
            z = t["Z"] @ b
            p = np.exp(z - z.max())
            q = p[t["y"]]
            L -= t["w"] * np.log(q.sum() / p.sum())
            g = g + t["w"] * (p @ t["Z"] / p.sum() - q @ t["Z"][t["y"]] / q.sum())
        return L, g
    # The head's log-probability counts at most once.
    bounds = [(0, 1) if k == "head" else (None, None) if k in FREE else (None, 0) for k in K.FEATURES]
    return minimize(f, np.zeros(n), jac=True, method="L-BFGS-B", bounds=bounds).x


def right(T, b):
    return np.array([len(t["Z"]) > 0 and int((t["Z"] @ b).argmax()) in t["y"] for t in T])


def top_p(t, b):
    """Probability of the best code, as decode.probability gives it."""
    if not len(t["Z"]):
        return 0.0
    z = t["Z"] @ b
    return float(1 / np.exp(z - z.max()).sum())


def tiers(p, ok, high=0.8, low=0.2):
    """Thresholds so that readings above the first are exact at least `high` of the time, below the second at most `low`."""
    o = np.argsort(-p)
    q, c = p[o], np.cumsum(ok[o])
    n = np.arange(1, len(q) + 1)
    hi = max((i for i in range(9, len(q)) if c[i] / n[i] >= high), default=0)
    lo = min((i for i in range(hi, len(q) - 9) if (c[-1] - c[i]) / (len(q) - n[i]) <= low), default=len(q) - 1)
    for a in range(0, len(q), 20):
        print(f"   photos {a + 1}-{min(a + 20, len(q))}: probability {q[a]:.2f} to {q[min(a + 19, len(q) - 1)]:.2f}, exact {ok[o][a:a + 20].mean():.0%}")
    return float(q[hi]), float(q[lo])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("tables", "fit"))
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--given", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--head", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode == "tables":
        from multiprocessing import Pool
        files = [(f, a.given) for d in a.paths[1:] for f in sorted(glob.glob(f"{d}/*.npz"))]
        with Pool(a.procs) as p:
            R = p.map(one, files, chunksize=2)
        pickle.dump(R, open(a.paths[0], "wb"))
        print(f"{a.paths[0]}: {len(R)} photos, lowest fit error exact {sum(r['ok'] for r in R)}, true code a candidate {sum(bool(r['y']) for r in R)}")
        return
    heads = {}
    for h in a.head:
        z = np.load(h)
        heads.update({str(n): np.log(np.clip(p, K.HEAD_FLOOR, 1)) for n, p in zip(z["n"], z["P"])})

    def load(spec):
        w, path = spec.split(":", 1) if re.match(r"[\d.]+:", spec) else ("1", spec)
        T = pickle.load(open(path, "rb"))
        for t in T:
            q = heads.get(t["name"])
            t["Z"] = np.c_[t["X"], np.zeros(len(t["X"])) if q is None else q[[HEADS.get(f, 3) for f in t["fam"]]] - q.max()].astype(float)
            t["w"], t["g"] = float(w), path + source(t["name"])
        return T
    train = [load(p) for p in a.paths]
    everything = [t for T in train for t in T]
    groups = sorted({t["g"] for t in everything})
    hit, prob = np.zeros(len(everything)), np.zeros(len(everything))
    for s in range(a.reps):
        fold = {g: i % 10 for i, g in enumerate(np.random.default_rng(s).permutation(groups))}
        for i in range(10):
            te = [j for j, t in enumerate(everything) if fold[t["g"]] == i]
            b = fit([t for t in everything if fold[t["g"]] != i])
            hit[te] += right([everything[j] for j in te], b)
            prob[te] += [top_p(everything[j], b) for j in te]
    hit /= a.reps
    prob /= a.reps
    k = 0
    for p, T in zip(a.paths, train):
        h, q, ok = hit[k:k + len(T)], prob[k:k + len(T)], np.array([t["ok"] for t in T])
        if k == 0:  # confidence tiers on the first set (real photos)
            hi, lo = tiers(q, h)
            print(f"CONF_HIGH = {hi:.3f}, CONF_MEDIUM = {lo:.3f}: exact " + ", ".join(
                f"{n} {h[m].mean():.0%} of {m.sum()}" for n, m in (("high", q >= hi), ("medium", (q < hi) & (q >= lo)), ("low", q < lo))))
        k += len(T)
        print(f"{p}: {len(T)} photos, lowest fit error {ok.sum()}, ranked (unseen sources) {h.sum():.1f} (+{h[~ok].sum():.1f} -{(1 - h[ok]).sum():.1f})")
    b = fit(everything)
    for p in a.test:
        T = load(p)
        print(f"{p}: {len(T)} photos, not used in the fit: lowest fit error {sum(t['ok'] for t in T)}, ranked {right(T, b).sum()}")
    print("WEIGHTS = np.array([" + ", ".join(f"{v:.4f}" for v in b) + "])")
    if a.out:
        np.save(a.out, b)


if __name__ == "__main__":
    main()
