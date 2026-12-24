"""Choose between the codes that fit a traced edge.

The exact search (dpdecode.py) finds codes whose shape matches the edge. On real photos what separates
the right one from the rest is rarely the shape: the whole key reads a fraction of a depth step high or
low, or the error grows along the blade or with depth, because of tilt, perspective and how the key was
cut. Every plausible code is therefore scored on those errors separately, with weights learned by
fit_rank.py: how far off the depth scale would be by the cut spacing and by the blade height, the two
slopes, what is left once those are removed, and the fit itself. The scores of all key types share one
scale, so exp(score), normalised, is the probability of each code.

Mirrored in web/src/lib/rank.ts.
"""
import numpy as np

import decode as D

SEEN = 14          # codes of the exact search taken as they are
SCALES = np.arange(0.84, 1.161, 0.01)  # depth scales tried when reading codes straight off the cut heights
SLOPES = (-0.35, 0.0, 0.35)            # and slopes along the blade (depth steps from the middle to the tip)
FEATURES = ("spacing", "height", "spacing^2", "height^2", "spacing*height", "slope along^2", "slope depth^2", "rest^2",
            "edge", "search", "shoulder^2", "perspective^2", "worst cut", "type", "unranked", "head")
# Fitted by fit_rank.py; the head weight applies to the log-probability of the key's head (head.py).
WEIGHTS = np.array([-0.1593, 0.3454, -0.6689, -0.2018, -0.2261, 0.0000, -0.8985, -4.2374, -1.1847, -0.5803, -0.5311, -0.3167, -0.0915, -2.2790, -0.4115, 1.0000])

# Copies are sold with plastic, printed and off-brand heads, so no head rules a type out: its probability
# never counts as less than this.
HEAD_FLOOR = 0.15
HEAD_BRANDS = {"Kwikset": 0, "Schlage": 1, "American": 2}  # head.py CLASSES; every other brand is 3
BRAND = {f["id"]: f["brand"] for f in D.CATALOG}


def with_head(results, head):
    """Results re-ranked with the probabilities of the key's head (head.py CLASSES order)."""
    if head is None:
        return results
    lp = np.log(np.clip(head, HEAD_FLOOR, 1))
    for r in results:
        add = WEIGHTS[-1] * float(lp[HEAD_BRANDS.get(BRAND[r["family"]], 3)] - lp.max())
        r["util"] += add
        r["lse"] += add
        if r["alt_util"] is not None:
            r["alt_util"] += add
    return sorted(results, key=lambda r: -r["util"])


def _measure(f, h, xtip, p):
    """Cut heights and everything else that depends only on the alignment p = (sx, dx, k)."""
    sx, dx, k = p
    XS = D.XS
    st = np.asarray(D._station_true(f, sx, dx, k, xtip))
    xm = XS - D._origin(f, dx)
    den = sx - k * xm
    xt = np.where(den > 0.1, xm / np.maximum(den, 0.1), np.nan)
    act = h * (1 + k * xt)
    ok = np.isfinite(act)
    m = np.full(len(st), np.nan)
    for j, s in enumerate(st):
        q = (np.abs(xt - s) < max(f.flat / 2, 0.03)) & ok
        if q.sum() > 1:
            m[j] = np.median(act[q])
    xs = np.asarray(D._station_x(f, sx, dx, k, xtip))
    w = (XS > 0.03) & (XS < D._hi(f, xs, sx)) & ok
    d = np.maximum(np.abs(xt[None, w] - st[:, None]) - f.flat / 2, 0) * f.slope
    return m, act[w], d


def candidates(f, seen, measure):
    """{code: (alignment, search error or None)}: what the search saw, whole-key shifts of its best,
    single-cut changes, and codes read off the cut heights over a range of scales and slopes."""
    lo, hi, st = int(f.codes[0]), int(f.codes[-1]), int(f.codes[1] - f.codes[0])
    out = {}

    def add(code, p, e=None):
        code = tuple(int(v) for v in code)
        if code not in out and all(lo <= v <= hi for v in code):
            out[code] = (p, e)

    for e, c, p in seen[:SEEN]:
        add(c, p, e)
    for _, c, p in seen[:5]:
        for s in (-2, -1, 1, 2):
            add([v + s * st for v in c], p)
            add([min(max(v + s * st, lo), hi) for v in c], p)
    for c, (p, _) in list(out.items())[:2]:
        for i in range(len(c)):
            for s in (-st, st):
                add(c[:i] + (c[i] + s,) + c[i + 1:], p)
    x = np.linspace(-1, 1, f.pins)
    for p in list(dict.fromkeys(v[2] for v in seen[:8]))[:4]:
        m = measure(p)[0]
        if not np.isfinite(m).all():
            continue
        for q in SCALES:
            for sl in SLOPES:
                add(f.codes[np.abs(f.roots[None] - (m / q - sl * x * f.increment)[:, None]).argmin(1)], p)
    return out


def features(f, h, H0, xtip, seen, a_center):
    """Codes, their alignments and their features (all but the last three of FEATURES)."""
    memo = {}

    def measure(p):
        if p not in memo:
            memo[p] = _measure(f, h, xtip, p)
        return memo[p]

    miss = seen[min(len(seen), SEEN) - 1][0]
    index = {int(c): i for i, c in enumerate(f.codes)}
    codes, where, rows = [], [], []
    for c, (p, e) in candidates(f, seen, measure).items():
        sx, dx, k = p
        m, act, d = measure(p)
        g = np.isfinite(m)
        if g.sum() < f.pins - 1:
            continue
        r = f.roots[[index[v] for v in c]].astype(float)
        edge = np.minimum((r[:, None] + d).min(0) * np.median(m[g] / r[g]), 1.0)
        fit = np.mean(np.minimum(np.abs(act - edge), 0.08))
        x = (np.arange(f.pins) / (f.pins - 1) * 2 - 1)[g]
        m, r = m[g], r[g]
        u = np.median(m * H0 / (sx * a_center) - r) / f.increment
        w = np.median(m - r) / f.increment
        # Residuals after one scale (depth steps): slope along the blade, slope with depth, the rest.
        res = (m * (r @ r) / (m @ r) - r) / f.increment
        A = np.stack([x, (r - r.mean()) / f.increment / 3], 1)
        s = np.linalg.solve(A.T @ A + 0.3 * np.eye(2), A.T @ res)
        rest = np.sqrt(np.mean((res - A @ s) ** 2))
        off = 0.0 if f.stop == "tip" else dx - D._xsh
        codes.append(c)
        where.append(p)
        rows.append((u, w, u * u / 2, w * w / 2, u * w, (s[0] / 0.15) ** 2 / 5, (s[1] / 0.15) ** 2 / 5, (rest / 0.12) ** 2 / 5,
                     fit / 0.005, (miss if e is None else e) / 0.005, (off / 0.05) ** 2 / 5, (k / 0.03) ** 2 / 5,
                     max(np.abs(res).max() - 0.35, 0) * 5))
    return codes, where, np.clip(np.array(rows, float).reshape(-1, len(FEATURES) - 3), -20, 20)


UNRANKED = np.array([0, 0, 0, 0, 0, 0.0889, 0.0889, 0.3125, 2.4, 0, 0, 0, 0], float)  # a type without candidates


def table(f, h, H0, xtip, r, a_center):
    """(codes, alignments, features) of one key type's result r; one row without candidates."""
    kind = np.clip((r["score"] - r["err"]) / 0.005, -10, 10)
    if r.get("seen"):
        codes, where, F = features(f, h, H0, xtip, r["seen"], a_center)
        if codes:
            return codes, where, np.c_[F, np.full(len(F), kind), np.zeros(len(F))]
    row = UNRANKED.copy()
    row[9] = min(r["err"] / 0.005, 20)
    return [tuple(r["codes"])], [None], np.r_[row, kind, 1.0][None]
