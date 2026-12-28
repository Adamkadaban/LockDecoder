"""Learn rank.py's numbers from labelled photos: the rulers' offsets per maker, the weights that choose a code within a
key type, those that choose the type, and how sure a reading is (decode.certainty).

usage: python fit_rank.py tables OUT.pkl CACHE_DIR... [--given] [--procs N]     measurements of cached edges
       python fit_rank.py fit GIVEN.pkl[+AUTO.pkl] [WEIGHT:MORE.pkl...] [--test GIVEN.pkl[+AUTO.pkl]...]
                      [--reps N] [--keep-codes]

`tables` decodes the photos evaluate.py --out kept, with every candidate code, --given only for the true key type.
A photo is read twice, with its type given and without, because the second look at a badly placed crop depends on the
reading. `fit` learns codes from the first and types from the second. It reports exact accuracy on photos from sources
nothing was learned from (eight folds by source, repeated), then the numbers fitted to everything, to be pasted into
rank.py, decode.py, pipeline.py and their mirrors rank.ts, decode.ts and client.ts in web/src/lib. Weights of misfits and penalties cannot turn positive. Further sets
only help to learn codes, scaled by the number before the colon; sets given with --test are only scored. --keep-codes leaves
what chooses the code within a type as it is in rank.py and learns only the rest.
"""
import argparse
import glob
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
import rank as K  # noqa: E402
from pipeline import cached, seen_from_front  # noqa: E402

CODE_FREE = [n.startswith("no ") for n in K.FEATURES]  # weights that may take either sign
TYPE_FREE = [n in ("code", "more cuts") for n in K.TYPE_FEATURES]
TYPE_ONCE = [n in ("head", "blade") for n in K.TYPE_FEATURES]  # a log-probability counts at most once
MIN_PHOTOS = 8  # per maker, for the rulers' offsets
PLACE_FIT = 0.684  # what a code's score counts for in all when places in a photo are compared (pipeline.OTHER_FIT)


def source(name):
    """Photos of one key or from one numbered source share a group."""
    m = re.match(r"([A-Z0-9]+)_(\d+)_([a-z]+)_?(\d*)", name)
    if not m:
        return re.sub(r"_(obverse|reverse)$", "", name)  # KeyNet: both faces of a key
    return m[3] + m[4] if m[3] == "src" else m[1] + m[2] + m[3]


def one(a):
    path, given = a
    z = np.load(path, allow_pickle=True)
    family = (str(z["family"]) if "family" in z else "") or "SC1"
    R = D.decode(**cached(z), fixed=family if given else None, table=True)
    types, ruled = layouts = [{r["family"]: r["tables"][i] for r in R if r["tables"][i:] and r["tables"][i]} for i in (0, 1)]
    if not given and any(family not in t for t in layouts):  # not on a shortlist: still needed to learn codes from
        for r in D.decode(**cached(z), fixed=family, table=True):
            for t, table in zip(layouts, r["tables"]):
                if table and family not in t:
                    t[family] = *table, "unlisted"
    return dict(name=Path(path).stem, family=family, truth=tuple(int(v) for v in z["truth"]), types=types, ruled=ruled, front=seen_from_front(z["M"]),
                blur=float(z["blur"]) if "blur" in z else D.BLUR)


def offsets(T):
    """rank.CENTRES of the photos T: by maker, the median reading of every ruler at the true code (the alignment is chosen by
    shape alone), for the ruler network by side, pulled towards both sides' where one side has few photos."""
    found = {}
    for t in T:
        codes, raw = t["types"].get(t["family"], ([], None))[:2]
        i = [i for i, c in enumerate(codes) if c == t["truth"]]
        if i:
            r = raw[min(i, key=lambda i: raw[i, 3] + 3 * raw[i, 0] + 0.3 * raw[i, 1])]
            found.setdefault(t["family"][:2], []).append((t["front"], *r[6:]))
    out = {}
    for maker, rows in found.items():
        front, height, ruler = np.array(rows, float).T
        if len(rows) < MIN_PHOTOS:
            continue
        both, sides = np.median(ruler[np.isfinite(ruler)]) if np.isfinite(ruler).any() else 0.0, []
        for side in (0, 1):
            r = ruler[(front == side) & np.isfinite(ruler)]
            sides.append(both + (np.median(r) - both) * len(r) / (len(r) + 3) if len(r) >= 6 else both)
        height = height[np.isfinite(height)]
        out[maker] = tuple(float(v) for v in (np.median(height) if len(height) >= MIN_PHOTOS else 0.0, *sides))
    return {maker: v for maker, v in out.items() if any(v)}


def maximise(P, start, bounds, l2):
    """Conditional logit: P holds (features, index of the true row, weight)."""
    from scipy.optimize import minimize

    def f(b):
        L, g = l2 * np.dot(b, b), 2 * l2 * b
        for Z, y, w in P:
            z = np.dot(Z, b)
            p = np.exp(z - z.max())
            p /= p.sum()
            L -= w * np.log(p[y])
            g = g + w * (np.dot(p, Z) - Z[y])
        return L, g
    return minimize(f, start, jac=True, method="L-BFGS-B", bounds=bounds).x


def once(codes, z):
    """Rows of the distinct codes, each where it scores best, best first."""
    out, had = [], set()
    for i in np.argsort(-z, kind="stable"):
        if codes[i] not in had:
            had.add(codes[i])
            out.append(i)
    return out


def fit_codes(T, centres, l2=0.3, rounds=4):
    P = []
    for t in T:
        codes, raw = t["types"].get(t["family"], ([], None))[:2]
        if t["w"] > 0 and t["truth"] in codes:
            P.append((K.terms(raw, centres(t["family"], t["front"])), codes, t["truth"], t["w"]))
    b = -np.ones(len(K.FEATURES))
    for _ in range(rounds):
        Q = []
        for Z, codes, y, w in P:
            i = once(codes, np.dot(Z, b))
            Q.append((Z[i], [codes[j] for j in i].index(y), w))
        b = maximise(Q, b, [(None, None) if free else (None, 0) for free in CODE_FREE], l2)
    return b


def read(types, front, b, centres, only=None):
    """[(type, its codes, their shares among them, type features)] of the types a photo was read as in one layout, or of `only`."""
    out = []
    for fam, (codes, raw, extra, *unlisted) in types.items():
        if (only and fam != only) or (unlisted and not only):
            continue
        z = np.dot(K.terms(raw, centres(fam, front)), b)
        i = once(codes, z)
        p = np.exp(z[i] - z[i[0]])
        x = extra[i[0]].copy()
        x[0] = z[i[0]]
        out.append((fam, [codes[k] for k in i], p / p.sum(), x))
    return out


def fit_types(T, b, centres, l2=0.5):
    """T: (photo read without its type, weight). Both layouts of its edge count half."""
    P = []
    for t, w in T:
        sides = [r for types in (t["types"], t["ruled"]) if (r := read(types, t["front"], b, centres))]
        for r in sides:
            y = [i for i, v in enumerate(r) if v[0] == t["family"]]
            if y:
                P.append((np.array([v[3] for v in r]), y[0], w / len(sides)))
    return maximise(P, np.zeros(len(K.TYPE_FEATURES)), [(0, 1) if one_ else (None, None) if free else (None, 0) for one_, free in zip(TYPE_ONCE, TYPE_FREE)], l2)


def first(t, b, bt, centres, only=None):
    """(type, code, probability) of the first reading: the mean of both layouts, as decode.together has it."""
    chance, sides = {}, [r for types in (t["types"], t["ruled"]) if (r := read(types, t["front"], b, centres, only))]
    for r in sides:
        u = np.array([np.dot(v[3], bt) for v in r])
        u = np.exp(u - u.max())
        for (fam, codes, shares, _), w in zip(r, u / u.sum()):
            for c, q in zip(codes, shares * w / len(sides)):
                chance[fam, c] = chance.get((fam, c), 0.0) + q
    (fam, code), p = max(chance.items(), key=lambda v: v[1], default=((None, None), 0.0))
    return fam, code, float(p)


def score(t, b, bt, centres):
    """(exact with the type given, exact without, type right, probability of the first reading: given, without)"""
    a = t["auto"]
    _, code, p = first(t, b, bt, centres, t["family"])
    fam, auto, q = first(a, b, bt, centres)
    return code == t["truth"], (fam, auto) == (a["family"], a["truth"]), fam == a["family"], p, q


def learn(T, more, keep=False):
    """Offsets, code weights and type weights from the labelled photos T; `more` only helps with the codes. keep: only the
    type weights, for the offsets and code weights of rank.py."""
    M = K.CENTRES if keep else offsets([t for t in T if t["w"] == 1])

    def centres(fam, front):
        return K.centres(fam[:2], front, M)
    b = K.WEIGHTS if keep else fit_codes(T + more, centres)
    return M, centres, b, fit_types([(t["auto"], t["w"]) for t in T], b, centres)


def sure(b, p, blur):
    """decode.certainty() of many readings."""
    odds, soft = np.array([D.sureness(*v) for v in zip(p, blur)]).T
    return 1 / (1 + np.exp(-(b[0] + b[1] * odds + b[2] * soft)))


def fit_certainty(p, blur, ok):
    from scipy.optimize import minimize
    return minimize(lambda b: -np.log(np.where(ok > 0.5, sure(b, p, blur), 1 - sure(b, p, blur))).sum() + 0.5 * np.dot(b, b), (0.0, 1.0, 0.0)).x


def tiers(p, ok, high=0.85, low=0.4, n=60):
    """Thresholds on the certainty: below the first, fewer than `high` of the next n readings are exact for the first
    time, below the second at most `low`."""
    o = np.argsort(-p)
    q, c = p[o], ok[o]
    for a in range(0, len(q), 20):
        print(f"   photos {a + 1}-{min(a + 20, len(q))}: {q[a]:.2f} to {q[min(a + 19, len(q) - 1)]:.2f}, exact {c[a:a + 20].mean():.0%}")
    share = np.convolve(c, np.ones(n) / n, "valid")  # exact among readings i to i + n - 1
    hi = min((i for i in range(n, len(share)) if share[i] < high), default=len(q) - 1)
    lo = min((i for i in range(hi, len(share)) if share[i] <= low), default=len(q) - 1)
    return float(q[hi]), float(q[lo])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("tables", "fit"))
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--given", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--keep-codes", action="store_true", help="learn only the choice of type and the certainty")
    ap.add_argument("--uncertain", default="", help="JSON list of photos whose labels are guesses: they count for half")
    a = ap.parse_args()
    if a.mode == "tables":
        from multiprocessing import Pool
        files = [(f, a.given) for d in a.paths[1:] for f in sorted(glob.glob(f"{d}/*.npz"))]
        with Pool(a.procs) as p:
            R = p.map(one, files, chunksize=1)
        pickle.dump(R, open(a.paths[0], "wb"))
        n = sum(t["truth"] in t["types"].get(t["family"], ([],))[0] for t in R)
        print(f"{a.paths[0]}: {len(R)} photos, true type listed {sum(len(t['types'].get(t['family'], '1234')) == 3 for t in R)}, true code a candidate {n}")
        return

    doubt = set(json.loads(Path(a.uncertain).read_text())) if a.uncertain else set()

    def load(spec):
        w, path = spec.split(":", 1) if re.match(r"[\d.]+:", spec) else ("1", spec)
        T, *auto = (pickle.load(open(p, "rb")) for p in path.split("+"))
        by = {t["name"]: t for t in (auto[0] if auto else T)}
        for t in T:
            t["w"], t["g"], t["auto"] = float(w) * (0.5 if t["name"] in doubt else 1.0), path + source(t["name"]), by[t["name"]]
        return T
    first, rest = load(a.paths[0]), [t for p in a.paths[1:] for t in load(p)]
    groups = sorted({t["g"] for t in first})
    S = np.zeros((len(first), 5))
    for s in range(a.reps):
        fold = {g: i % 8 for i, g in enumerate(np.random.default_rng(s).permutation(groups))}
        for i in range(8):
            train = [t for t in first if fold[t["g"]] != i]
            _, centres, b, bt = learn(train, rest, a.keep_codes)
            for j, t in enumerate(first):
                if fold[t["g"]] == i:
                    S[j] += np.array(score(t, b, bt, centres), float) / a.reps
    known = np.array([t["w"] == 1 for t in first])
    for name, k in [("photos", known | True)] + ([("with certain labels", known)] if doubt else []):
        print(f"{k.sum()} {name}, from unseen sources: exact with the type given {S[k, 0].sum():.1f} ({S[k, 0].mean():.1%}), "
              f"without {S[k, 1].sum():.1f} ({S[k, 1].mean():.1%}), type right {S[k, 2].mean():.1%}")
    fam = np.array([t["family"][:2] for t in first])
    print("   " + ", ".join(f"{m} {S[fam == m, 0].sum():.0f} and {S[fam == m, 1].sum():.0f} of {(fam == m).sum()}" for m in sorted(set(fam), key=lambda m: -(fam == m).sum())))
    p, ok, blur = np.r_[S[:, 3], S[:, 4]], np.r_[S[:, 0], S[:, 1]], np.r_[[t["blur"] for t in first], [t["auto"]["blur"] for t in first]]
    certainty, at, g = fit_certainty(p, blur, ok), np.zeros(len(p)), np.array([fold[t["g"]] for t in first] * 2)
    for i in range(8):
        at[g == i] = sure(fit_certainty(p[g != i], blur[g != i], ok[g != i]), p[g == i], blur[g == i])
    print("certainty, both ways of reading together:")
    hi, lo = tiers(at, ok)
    M, centres, b, bt = learn(first, rest, a.keep_codes)
    for p in a.test:
        T = load(p)
        R = np.array([score(t, b, bt, centres) for t in T], float)
        print(f"{p}: {len(T)} photos, not used in the fit: with the type given {R[:, 0].sum():.0f}, without {R[:, 1].sum():.0f}, type right {R[:, 2].sum():.0f}")
        for n, q in (("given", (sure(certainty, R[:, 3], np.array([t["blur"] for t in T])), R[:, 0])),
                     ("automatic", (sure(certainty, R[:, 4], np.array([t["auto"]["blur"] for t in T])), R[:, 1]))):
            print(f"   {n}: high {np.sum(q[1][q[0] >= hi]):.0f}/{np.sum(q[0] >= hi)}, medium {np.sum(q[1][(q[0] < hi) & (q[0] >= lo)]):.0f}/{np.sum((q[0] < hi) & (q[0] >= lo))}, "
                  f"low {np.sum(q[1][q[0] < lo]):.0f}/{np.sum(q[0] < lo)}")
    print(f"CERTAINTY = ({', '.join(f'{v:.2f}' for v in certainty)})\nCONF_HIGH = {hi:.2f}\nCONF_MEDIUM = {lo:.2f}")
    print("CENTRES = {" + ", ".join(f'"{k}": ({", ".join(f"{x:.2f}" for x in v)})' for k, v in M.items()) + "}")
    print("WEIGHTS = np.array([" + ", ".join(f"{v:.4f}" for v in b) + "])")
    print("TYPE_WEIGHTS = np.array([" + ", ".join(f"{v:.4f}" for v in bt) + "])")
    print(f"OTHER_FIT = {PLACE_FIT - bt[K.TYPE_FEATURES.index('code')]:.2f}")


if __name__ == "__main__":
    main()
