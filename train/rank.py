"""Choose between the codes that fit a traced edge, and between key types.

The exact search (dpdecode.py) finds codes whose shape matches the edge. On real photos what separates
the right one from the rest is rarely the shape: the whole key reads a fraction of a depth step high or
low, because of tilt, perspective, blur and how the key was cut. Every plausible code is therefore scored
on how well its shape fits and on what up to two rulers say about its depth:

  height    the uncut blade behind the shoulder
  ruler     where the grooves and everything else in the picture put the edge (calib.py)

A code that is a step too deep throughout also makes the deep and shallow cuts look too close together
("contrast"), and one that is wrong in some cuts only disagrees with the ruler's reading of those cuts ("pattern").

Each code counts once, at its best alignment. The best code of every type then competes with those of the
other types (type_features). Both sets of weights are learned by fit_rank.py.

Mirrored in web/src/lib/rank.ts.
"""
import itertools
import math

import numpy as np

import decode as D

SEEN = 14          # codes of the exact search taken as they are
SCALES = np.arange(0.84, 1.161, 0.01)  # depth scales tried when reading codes straight off the cut heights
SLOPES = (-0.35, 0.0, 0.35)            # and slopes along the blade (depth steps from the middle to the tip)
NEGLIGIBLE = 12.0  # codes that score this much below the best one (a probability ratio of 160,000) are left out

FEATURES = ("rest", "search", "perspective", "profile", "contrast", "pattern", "height", "ruler", "no height")
WEIGHTS = np.array([-2.611, -0.283, -1.492, -0.315, -0.146, -1.162, -0.647, -1.004, -0.138])
TYPE_FEATURES = ("code", "tip far", "more cuts", "rare", "head", "blade", "one side")
TYPE_WEIGHTS = np.array([0.155, -0.924, 0.311, -1.870, 0.876, 0.812, -0.100])

# Steps by which each ruler has the edge above the true code, per maker: medians over labelled photos (fit_rank.py). For the uncut
# blade, then for the ruler on a key seen from the back and from the front (tip to the right, cuts up): the grooves
# of the two faces do not lie exactly where the ruler learned them. National's comes from renders of its
# blank (0.07) and the one real key there is (0.46).
CENTRES = {"SC": (0.23, 0.21, 0.38), "KW": (-0.05, 0.03, -0.12), "AM": (-0.03, -0.16, 0.23), "BE": (0.21, 0.00, 0.00), "NA": (0.00, 0.15, 0.15)}
CONTRAST = -0.025  # share of a step by which deep cuts read shallower than they are, per step of depth: a median too
# Copies are sold with plastic, printed and off-brand heads, so no head rules a type out: its probability
# never counts as less than this.
LOOKS_FLOOR = 0.02
LOOKS = ("SC1", "SC4", "KW1", "KW10", "Y1", "Y2", "WR5", "M1", "SA", "AR", "AM", "AM5", "BEST7", "SA5", "WR6", "CR6", "KW1P", "LW4", "LW5", "NA5")
SAME_BLANK = {"KW1P": "KW1", "LSA5": "SA5", "Y1B": "Y1", "Y2B": "Y2"}  # keys that look alike before they are cut
RARE = {"KW1": 0, "SC1": 0, "AM5": 0, "KW10": 1, "SC4": 1, "AM": 1, "NA5": 1, "LSA5": 3, "Y1B": 3, "Y2B": 3}  # every other type 2

# One cutter leaves the whole edge: its flat (times the catalog's), the slope of its sides (times the
# catalog's) and the blur of the photo are fitted per code, at a cost away from the usual.
FLATS = np.array([0.6, 0.9, 1.2, 1.5, 1.9])
SIDES = np.array([0.74, 0.8, 0.87, 0.94, 1.0, 1.08])
BLURS = (0.0, 0.018, 0.035)
PROFILE_COST = (np.log(FLATS / 1.1) ** 2)[:, None, None] + 12 * (np.log(SIDES / 0.97) ** 2)[None, :, None] + np.array([0.0, 0.1, 0.3])[None, None]


def soft(v, width):
    """Penalty that levels off: a reading that is far out is wrong, however far."""
    return np.log1p((v / width) ** 2)


def _kernel(sigma):
    r = int(4 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum()


def _smooth(E, kernel):
    r = len(kernel) // 2
    P = np.concatenate([np.repeat(E[..., :1], r, -1), E, np.repeat(E[..., -1:], r, -1)], -1)
    return sum(w * P[..., j:j + E.shape[-1]] for j, w in enumerate(kernel))


KERNELS = [None] + [_kernel(b * D.PX) for b in BLURS[1:]]


def _measure(f, view, p):
    """Cut heights and everything else that depends only on the alignment p = (sx, dx, k)."""
    sx, dx, k = p
    XS, h = D.XS, view.h
    st = np.asarray(D._station_true(f, sx, dx, k, view.xtip))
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
    xs = np.asarray(D._station_x(f, sx, dx, k, view.xtip))
    w = (XS > 0.03) & (XS < D._hi(f, xs, sx)) & ok
    return m, act[w], xt[w], st


def _profile(f, r, st, act, xt):
    """Misfit of the traced edge against the best edge one cutter can leave at these depths. Squared, so that one
    clear mismatch counts for more than a little everywhere."""
    w = (xt > st[0] - 0.3) & (xt < st[-1] + 0.12)
    if w.sum() <= 40:
        return 10.0
    a, dist = act[w], np.abs(xt[None, w] - st[:, None])
    V = np.maximum(dist[None] - f.flat * FLATS[:, None, None] / 2, 0)[:, None] * f.slope * SIDES[None, :, None, None]
    E = np.minimum((r[None, :, None] + V).min(2), 1.0)
    E = np.stack([E if k is None else _smooth(E, k) for k in KERNELS], 2)
    q = np.matmul(E, a) / (E * E).sum(-1)
    R = a - q[..., None] * E
    S = np.minimum(R * R, 0.0025).sum(-1) / (2 * 0.012 ** 2 * 8) + PROFILE_COST
    return min(float(S.min()) / 6, 20.0)


def candidates(f, seen, heights):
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
        m = heights(p)
        if not np.isfinite(m).all():
            continue
        for q in SCALES:
            for sl in SLOPES:
                add(f.codes[np.abs(f.roots[None] - (m / q - sl * x * f.increment)[:, None]).argmin(1)], p)
    return out


# Digits read on the key's head (stamp_ocr.py), as measured on real photos: how often a number with a digit per cut is the
# key's code (a little below the 9 in 10 of photos posted online) and how often one of another length is part of it; the
# least share of misread digits, which otherwise is what the text reader's confidence lacks to 1; how often digits are
# missing at an end (worn, hidden, out of the picture) or one is added, and how often a code is stamped tip first. Less
# evidence than STAMP_MIN does not count.
STAMP_WHOLE, STAMP_OTHER, STAMP_ERROR, STAMP_PART, STAMP_BACK, STAMP_MIN = 0.7, 0.3, 0.01, 0.06, 0.03, 2.0
STAMP_AGREES = 8.0  # the traced edge agrees with a stamped code that it puts less than this behind the best one


def stamp_evidence(code, stamps):
    """How much likelier the digits read on the head are if this code is stamped there than if they are some other number (a
    log). `stamps`: [(digits, confidence)], of which the best counts. The whole code of a 5-pin key is worth up to 12, with
    one digit wrong or missing 5 to 7."""
    n, best, code = len(code), 0.0, [v % 10 for v in code]
    for digits, conf, *_ in stamps:
        extra = len(digits) - n
        if len(digits) < 4 or extra > 1:
            continue
        p = (STAMP_OTHER if extra else STAMP_WHOLE) * min(max((conf - 0.45) / 0.45, 0.02), 1.0)
        wrong = min(max(1 - conf, STAMP_ERROR), 0.5)
        ways = [(code, at, STAMP_PART) for at in (0, -extra)] if extra else [(code, 0, 1.0), (code[::-1], 0, STAMP_BACK)]
        for c, at, r in ways:  # the digits start at cut `at` of c
            for i, d in enumerate(digits):
                if 0 <= at + i < n:
                    r *= 10 * (1 - wrong) if int(d) == c[at + i] else 10 * wrong / 9
            best = max(best, math.log1p(p / (1 - p) * r))
    return best if best >= STAMP_MIN else 0.0


def name_evidence(f, stamps):
    """How much the makers' names read on the head speak for a type (a log). They come with the stamped digits, as ("", evidence,
    types that carry the name); web/src/lib/stamp.ts namesIn finds them."""
    return sum(s[1] for s in stamps if len(s) > 2 and f.id in s[2])


UNCODED = ("NA5",)  # types whose keys never carry their code, so that digits on the head are some other number


def stamps_for(f, stamps):
    """What is read on the head as far as it can concern a type."""
    return [s for s in stamps if len(s) > 2] if f.id in UNCODED else stamps


def edge_floor(f, best):
    """The least a code can score, as the traced edge may not be the key's at all: another key's, a shadow, on a wrong scale.
    That is the likelier the worse even the best code scores (on the development photos 1 in 100 above -3, every other
    one below -10)."""
    return best + min(-0.56 * (best + 10), 3.0) - f.pins * math.log(len(f.codes))


def stamped_codes(f, stamps):
    """The digits read on the head that are a whole code of type f, tip first too, or one with a digit added. Depth 10 is
    stamped as 0."""
    known, n = {}, f.pins
    for c in f.codes:
        known.setdefault(str(int(c) % 10), []).append(int(c))
    whole = dict.fromkeys(v for s, *_ in stamps_for(f, stamps) if n <= len(s) <= n + 1 for v in ((s, s[::-1]) if len(s) == n else (s[:n], s[-n:])))
    return [c for s in whole for c in itertools.product(*(known.get(d, ()) for d in s))]


RULERS = ("height", "ruler")


def terms(raw, centres):
    """FEATURES of the measurements `raw`: the six misfits, then what each ruler says (depth steps, nan where it says
    nothing), of which `centres` are taken off."""
    d = raw[:, 6:] - centres
    out = np.isnan(d)
    return np.c_[raw[:, :6], np.where(out, 0.0, soft(np.where(out, 0.0, d), 0.4)), out[:, 0]]


def step_at(f, view, p):
    """Where the shoulder on the bitting side was traced, in the type's own frame, for blanks on which it can lie ahead."""
    x = view.step - p[1]
    return x / max(p[0] - p[2] * x, 0.1) if f.ahead else 0.0


def measurements(f, view, seen):
    """Codes, their alignments and their measurements (see terms) in one view of the edge, and what computes the profile's
    misfit of each, which takes longest. codes() fills that in, and the ruler's reading."""
    memo = {}

    def measure(p):
        if p not in memo:
            memo[p] = _measure(f, view, p)
        return memo[p]

    miss = seen[min(len(seen), SEEN) - 1][0]
    index = {int(c): i for i, c in enumerate(f.codes)}
    codes, where, rows, misfit = [], [], [], []
    for c, (p, e) in candidates(f, seen, lambda p: measure(p)[0]).items():
        sx, dx, k = p
        m, act, xt, st = measure(p)
        g = np.isfinite(m)
        if g.sum() < f.pins - 1:
            continue
        r = f.roots[[index[v] for v in c]].astype(float)
        # The uncut blade behind the shoulder: where even the first cut's side has run out.
        side = (r[:, None] + np.maximum(np.abs(xt[None] - st[:, None]) - f.flat / 2, 0) * f.slope).min(0)
        free = (side > 1.03) & (xt < st[0]) & (xt > max(step_at(f, view, p), 0.0) + 0.05)
        top = np.median(act[free]) if free.sum() >= 5 else np.nan
        x = (np.arange(f.pins) / (f.pins - 1) * 2 - 1)[g]
        m, r_ = m[g], r[g]
        height = np.median(m / top - r_) / f.increment if np.isfinite(top) else np.nan
        # Residuals after one scale (depth steps): a slope along the blade, a slope with depth, the rest.
        res = (m * np.dot(r_, r_) / np.dot(m, r_) - r_) / f.increment
        A = np.stack([x, (r_ - r_.mean()) / f.increment / 3], 1)
        s = np.linalg.solve(np.dot(A.T, A) + 0.3 * np.eye(2), np.dot(A.T, res))
        rest = np.sqrt(np.mean((res - np.dot(A, s)) ** 2))
        spread = min(3 * np.sqrt(np.mean(A[:, 1] ** 2)), 2.5)
        codes.append(c)
        where.append(p)
        misfit.append((f, r, st, act, xt))
        rows.append((min((rest / 0.12) ** 2 / 5, 20), min((miss if e is None else e) / 0.005, 20), min((k / 0.03) ** 2 / 5, 20),
                     0.0, soft((s[1] / 3 - CONTRAST) * spread, 0.09), 0.0, height, np.nan))
    return codes, where, np.array(rows, float).reshape(-1, 8), misfit


SHIFTS = np.arange(-0.12, 0.121, 0.01)  # how far the cuts may sit from where the ruler puts the shoulder


def ruler_depths(f, codes, X, Y):
    """Depth steps by which the edge lies above each code, by the ruler's key coordinates X, Y of the edge, and how much
    that differs between the cuts; None if the edge does not cover them."""
    st, w = f.first + np.arange(f.pins) * f.spacing, max(f.flat / 2, 0.03)
    M = np.full((len(SHIFTS), f.pins), np.nan)
    for a, d in enumerate(SHIFTS):
        for b, s in enumerate(st):
            q = np.abs(X - d - s) < w
            if q.any():
                M[a, b] = np.median(Y[q])
    ok = np.isfinite(M).all(1)
    if not ok.any():
        return None
    M, d = M[ok], SHIFTS[ok]
    index = {int(c): i for i, c in enumerate(f.codes)}
    R = f.roots[np.array([[index[int(v)] for v in c] for c in codes])]
    e = (M[None] - R[:, None]) / f.increment
    m = np.median(e, 2)
    spread = np.sqrt(np.mean((e - m[..., None]) ** 2, 2))
    at = np.arange(len(codes)), (spread + 3 * np.abs(d)[None]).argmin(1)
    return np.clip(m[at], -6, 6), spread[at]


def depths_beside(f, codes, views, at, heights):
    """The same for types whose cuts are placed from the tip, which the ruler does not place: from the height it gives the edge
    (decode.across) where each code's alignment has the cuts. nan where the edge does not show them all."""
    w, seen, out = max(f.flat / 2, 0.03), {}, np.full((2, len(codes)), np.nan)
    index = {int(c): i for i, c in enumerate(f.codes)}
    for n, (code, v, p) in enumerate(zip(codes, views, at)):
        if (id(v), p) not in seen:
            D._xsh = v.xsh
            y = [heights[(np.abs(D.XS - x) < w) & np.isfinite(heights)] for x in D._station_x(f, *p, v.xtip)]
            seen[id(v), p] = np.array([np.median(q) if len(q) else np.nan for q in y])
        e = (seen[id(v), p] - f.roots[[index[int(c)] for c in code]]) / f.increment
        if np.isfinite(e).all():
            m = np.median(e)
            out[:, n] = np.clip(m, -6, 6), np.sqrt(np.mean((e - m) ** 2))
    return out


def centres(maker, front, table=None):
    """What to take off the readings of RULERS for a type's maker (its first two letters) and side of the key."""
    height, *ruler = (CENTRES if table is None else table).get(maker, (0.0, 0.0, 0.0))
    return np.array([height, ruler[bool(front)]])


def codes(f, views, ruler=None, front=True, every=False, stamps=()):
    """The candidate codes of one type over all `views` [(view, seen)], best first: a list of dicts with code, score z,
    view, alignment, measurements, the evidence of a stamped code, and how far the edge alone puts it behind the best code.
    A code comes back once for every view it was seen in; its first entry counts. `ruler`: key coordinates (X, Y) of the
    traced edge, or decode.across() for types whose cuts are placed from the tip. `front`: the side of the key in the photo. `every`: also the codes that have no chance (fit_rank.py).
    `stamps`: digits read on the head (stamp_evidence); they are candidates themselves."""
    C, P, V, F, misfit = [], [], [], [], []
    stamps = stamps_for(f, stamps)

    def add(view, seen, only=None):
        D._xsh = view.xsh if view.usual else 0.0
        c, p, x, m = measurements(f, view, seen)
        if only is not None:
            i = [i for i, v in enumerate(c) if v == only]
            c, p, x, m = [c[j] for j in i], [p[j] for j in i], x[i], [m[j] for j in i]
        C.extend(c)
        P.extend(p)
        V.extend([view] * len(c))
        F.append(x)
        misfit.extend(m)
    for view, seen in views:
        add(view, seen)
    for c in stamped_codes(f, stamps):
        if c not in C and views:
            view, at, e = D.placed(f, views, c)
            add(view, [(e, list(c), at)], c)
    if not C:
        return []
    raw = np.concatenate(F)
    if ruler is not None:
        d = depths_beside(f, C, V, P, ruler) if f.stop == "tip" else ruler_depths(f, C, *ruler)
        if d is not None:
            raw[:, 7], raw[:, 5] = d[0], np.nan_to_num(soft(d[1], 0.2))
    z = np.dot(terms(raw, centres(f.id[:2], front)), WEIGHTS)  # without the profile's misfit, which can only lower it
    stamp = np.array([stamp_evidence(c, stamps) for c in C]) if stamps else np.zeros(len(C))
    best, out = -np.inf, []
    for i in np.argsort(-z, kind="stable"):
        if z[i] < best - NEGLIGIBLE and not every and not stamp[i]:
            continue
        raw[i, 3] = _profile(*misfit[i])
        z[i] += WEIGHTS[3] * raw[i, 3]
        best = max(best, z[i])
        out.append(i)
    behind = best - z
    if stamp.any():
        z = np.logaddexp(z, edge_floor(f, best)) + stamp
    out.sort(key=lambda i: -z[i])
    return [dict(code=C[i], z=float(z[i]), stamp=float(stamp[i]), behind=float(behind[i]), view=V[i], at=P[i], raw=raw[i]) for i in out]


def blank(k):
    """The type whose blank a type is cut on."""
    return SAME_BLANK.get(k, k)


def maker(k):
    """Whose head keys of a type have: its first letters."""
    return blank(k)[: 1 if k[0] == "Y" else 2]


def looks(f, p):
    """Log-probabilities of a type's maker by the looks of the key's head, and of its blank by those of the blade (p: keytype.py,
    both in the order of LOOKS), each relative to the likeliest one's."""
    if p is None:
        return 0.0, 0.0
    out = []
    for row, group in zip(p, (maker, blank)):
        q = {}
        for k, v in zip(LOOKS, row):
            q[group(k)] = q.get(group(k), 0.0) + float(v)
        out.append(math.log(max(q[group(f.id)], LOOKS_FLOOR) / max(*q.values(), LOOKS_FLOOR)))
    return tuple(out)


def one_side(f, best):
    """How deep the last cut is (tenths of a blade height) if the edge does not rise again beyond it, as it does after any
    real cut: then it is the slope of the tip."""
    v, (sx, dx, k) = best["view"], best["at"]
    D._xsh = v.xsh if v.usual else 0.0
    m = _measure(f, v, best["at"])[0]
    x = float(np.asarray(D._station_x(f, sx, dx, k, v.xtip))[-1])
    y = v.h[(D.XS > x + sx * f.flat / 2) & (D.XS < v.xtip - 0.02) & np.isfinite(v.h)]
    if len(y) < 12 or not np.isfinite(m).all():
        return 0.0
    r = f.roots[[int(np.argmin(np.abs(f.codes - c))) for c in best["code"]]]
    y = _smooth(y, np.ones(5) / 5) * np.dot(m, r) / np.dot(m, m)
    return 10 * max(0.0, 1.0 - float(r[-1])) * float(np.clip(1 - (y.max() - y[0]) / 0.03, 0, 1))


def type_features(f, best, seen=None):
    """TYPE_FEATURES of a type's best code. `seen`: how likely each type is by the looks of the head and of the blade (keytype.py)."""
    v, (sx, dx, k) = best["view"], best["at"]
    far = 0.0
    if f.stop != "tip" and np.isfinite(v.xtip):  # the blade's length as it is, not as perspective shows it
        tip = v.xtip - dx
        far = tip / max(sx - k * tip, 0.1) - (f.first + (f.pins - 1) * f.spacing + f.tail)
    return np.array([best["z"] - best["stamp"], soft(max(far, 0), 0.2), max(0, f.pins - 5), RARE.get(f.id, 2), *looks(f, seen),
                     0.0 if f.stop == "tip" else one_side(f, best)])
