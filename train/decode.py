"""Decode a measured blade profile against the spec catalog (1D render-and-compare)."""
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from common import CW, PX, X0

CATALOG = json.loads((Path(__file__).resolve().parent.parent / "engine" / "catalog.json").read_text())["families"]
XS = X0 + (np.arange(CW) + 0.5) / PX  # column centres in bh


@dataclass
class Fam:
    id: str
    name: str
    pins: int
    stop: str
    first: float     # bh
    spacing: float   # bh
    codes: np.ndarray
    roots: np.ndarray  # bh, per code
    macs: int
    slope: float
    flat: float      # bh
    status: str
    increment: float  # bh
    tail: float = float("nan")  # nominal last-cut-to-tip distance (bh), shoulder-stop families
    thick: float = 0.24  # blank thickness / blade height, for the tilt implied by the far-face offset
    ahead: float = 0.0  # how much nearer the tip the shoulder on the bitting side can lie than where the cuts are measured from (bh)


DEFAULT_THICKNESS = 0.080  # in; typical pin-tumbler blank
USUAL_TAIL = 0.20  # in; last cut to tip where the catalog has no blade length, as on most blanks it has one for


def load_families():
    out = []
    for f in CATALOG:
        H = f["blade_h"]
        lo, hi = f["depths"]
        codes = np.arange(lo, hi + 1, f.get("depth_step", 1))
        roots = (f["root0"] - (codes - lo) * f["increment"]) / H
        last = f["first_cut"] + (f["pins"] - 1) * f["spacing"]
        blade_len = f.get("blade_len") or (last + USUAL_TAIL)
        # Tip-stop cuts are placed from the notch below the tip; the outline's own end is the nose beyond it.
        first = f["first_cut"] + f.get("nose", 0.0)
        out.append(Fam(f["id"], f["name"], f["pins"], f["stop"], first / H, f["spacing"] / H, codes, roots,
                       f["macs"], 1.0 / math.tan(math.radians(f["angle"] / 2)), f["flat"] / H, f["status"],
                       f["increment"] / H, (blade_len - last) / H if f["stop"] == "shoulder" else float("nan"),
                       f.get("thickness", DEFAULT_THICKNESS) / H, f.get("shoulder_ahead", 0.0) / H))
    return out


FAMILIES = load_families()
BETA_PRIOR = 0.1      # penalty weight on the vertical datum offset beta
GAMMA_PRIOR = 0.1     # penalty weight on the depth scale gamma - 1
ANISO_PRIOR = 0.5     # penalty on (a - 1)^2 in tied mode; foreshortening from tilt allows a != 1
_aniso = ANISO_PRIOR


BETA_HIRES = 1.0  # beta prior at high resolution (scaled like the tie), where the back edge is precise
_beta_prior = BETA_PRIOR


def res_factor(px_per_bh):
    if px_per_bh is None or not np.isfinite(px_per_bh):
        return 1.0
    return float(np.clip((px_per_bh / 45.0) ** 2, 1.0, 16.0))


def aniso_for(px_per_bh):
    """Tie strength between depth and spacing scale. The blade-height reference gets more precise
    with resolution (variance ~ 1/px^2), so the tie tightens: 0.5 at KeyNet's ~45 px per blade
    height, the cap of 8 from about 180 px."""
    if px_per_bh is None or not np.isfinite(px_per_bh):
        return ANISO_PRIOR
    return float(np.clip(ANISO_PRIOR * (px_per_bh / 45.0) ** 2, ANISO_PRIOR, 8.0))


# Prior penalty (bh error units) reflecting how common each family is among house keys. Weiser's
# finer depth grid and wider cutter fit worn or blurred Kwikset keys better than Kwikset's own spec,
# and Kwikset keys are far more common: at 0.012 the development photos gained 4 Kwikset readings and
# lost none, for 6 of 118 Weiser development renders.
PRIOR = {"KW1": 0.0, "SC1": 0.0, "KW10": 0.001, "SC4": 0.001, "WR5": 0.012, "WR6": 0.012, "Y1": 0.003, "M1": 0.003}


def blade_frame(top, bot):
    """Heights above a robust straight back line normalised so the uncut blade just past the
    shoulder is 1, plus the shoulder x, back line (a, b) and raw uncut height H0 (bh)."""
    valid = ~np.isnan(top) & ~np.isnan(bot)
    sel = valid & (XS > 0.1) & (XS < 2.6)
    if sel.sum() < 50:
        return None
    x, y = XS[sel], bot[sel]
    a, b = np.polyfit(x, y, 1)
    for _ in range(3):  # trim outliers
        r = np.abs(y - (a * x + b))
        keep = r < max(np.percentile(r, 80) * 2, 0.01)
        a, b = np.polyfit(x[keep], y[keep], 1)
    h = top - (a * XS + b)
    h[~valid] = np.nan

    def med(x0, x1):
        seg = h[(XS > x0) & (XS < x1)]
        seg = seg[~np.isnan(seg)]
        return np.median(seg) if len(seg) >= 3 else np.nan

    body = h[(XS > 0.35) & (XS < 2.4)]
    body = body[~np.isnan(body)]
    if len(body) < 20:
        return None
    Hpk = np.percentile(body, 97)
    # Shoulder: the rightmost near-vertical step down in the top edge (steeper than any cutter flank).
    xsh = 0.0
    k = 4
    drop = top[:-k] - top[k:]
    cand = np.nonzero((drop > 0.06) & (XS[:-k] > -0.3) & (XS[:-k] < 0.9))[0]
    if len(cand):
        u = cand[-1]
        xsh = XS[min(u + k, len(XS) - 1)]
    seg = h[(XS > xsh + 0.02) & (XS < xsh + 0.08)]
    seg = seg[~np.isnan(seg)]
    H0 = np.percentile(seg, 80) if len(seg) >= 3 else np.nan
    # The uncut plateau must be at least as high as the highest peak between cuts; it can be far
    # higher (about 1.5x for keys whose cuts are all deep), so only implausible plateaus are
    # rejected, using the crop's nominal scale (uncut height ~1 bh) as the reference.
    if np.isnan(H0) or H0 < 0.9 * Hpk or H0 > 1.6 * Hpk or not (0.75 < H0 < 1.35):
        H0 = Hpk
    if np.isnan(H0) or H0 <= 0:
        return None
    return h / H0, xsh, (a, b), H0


HI_PAD = 0.03      # bh scored past the last cut's flat


def _hi(f, xs, sx):
    """Right end of the columns a fit is scored on."""
    return float(np.max(xs)) + sx * f.flat / 2 + HI_PAD


def tip_x(h):
    ok = np.nonzero(~np.isnan(h) & (h > 0.15) & (XS > 0.5))[0]
    return XS[ok[-1]] if len(ok) else np.nan


_xsh = 0.0  # detected shoulder of the profile being decoded (set by decode)


def _origin(f: Fam, dx):
    """Measured-frame origin of the true (key) frame. Shoulder-stop keys: dx (the fitted shoulder).
    Tip-stop keys: the detected shoulder, with dx - shoulder acting as a correction to the tip."""
    return _xsh if f.stop == "tip" else dx


def _station_true(f: Fam, sx, dx, k, xtip):
    """Station positions in the true frame (bh from the shoulder)."""
    i = np.arange(f.pins)
    if f.stop == "tip":
        xm_tip = xtip + (dx - _xsh) - _xsh
        L = xm_tip / (sx - k * xm_tip)
        return L - (f.first + (f.pins - 1 - i) * f.spacing)
    return f.first + i * f.spacing


def _station_x(f: Fam, sx, dx, k, xtip):
    """Measured-frame station positions under scale sx, shift dx and 1D perspective k. The true to
    measured map x -> origin + sx x / (1 + k x) is the inverse of the one in _ideal."""
    x = _station_true(f, sx, dx, k, xtip)
    return _origin(f, dx) + sx * x / (1 + k * x)


def _measure(h, xs, w):
    """25th percentile (linear interpolation) of h over columns with |XS - x| <= w, per station.
    Equivalent to np.percentile on the masked window; written out because it dominates decode time."""
    r = np.empty(len(xs))
    for j, x in enumerate(xs):
        u0 = max(int(math.ceil((x - w - X0) * PX - 0.5 - 1e-9)), 0)
        u1 = min(int(math.floor((x + w - X0) * PX - 0.5 + 1e-9)), CW - 1)
        if u1 < u0:
            r[j] = np.nan
            continue
        seg = h[u0:u1 + 1]
        seg = np.sort(seg[seg == seg])
        n = len(seg)
        if n == 0:
            r[j] = np.nan
            continue
        pos = 0.25 * (n - 1)
        lo = int(pos)
        r[j] = seg[lo] + (seg[min(lo + 1, n - 1)] - seg[lo]) * (pos - lo)
    return r


# Candidate uncut tops (blade-height units). Some real blanks are taller than the catalog
# height; with only the catalog top the fit explains a taller plateau by reading every cut one step
# deep. Each top above 1 costs TOP_PRIOR * (top - 1)^2, so renders built to the catalog keep top 1.
# Real Kwikset and American Lock blanks fit best 3 to 9% taller than the catalog. Tried in
# the fine search only (dpdecode.DP_TOPS_COARSE): 2 more of 34 held-out web photos, no loss on KeyNet
# or renders, at about 1.5 times the matching time.
TOPS = (1.0, 1.04, 1.08)
TOP_PRIOR = 1.0


def _ideal(f: Fam, xs_true, roots, sx, dx, k, top=1.0):
    """Ideal bitting edge in the measured frame."""
    xm = XS - _origin(f, dx)
    denom = sx - k * xm
    xt = np.where(denom > 0.1, xm / np.maximum(denom, 0.1), np.nan)
    d = np.abs(xt[None, :] - xs_true[:, None]) - f.flat / 2
    prof = roots[:, None] + np.maximum(d, 0) * f.slope
    return np.minimum(prof.min(0), top) / (1 + k * xt)


class Fitter:
    """Codes on the traced edge of one view at one alignment p = (sx, dx, k). The blade's datum (offset beta, depth scale
    gamma) is solved for on the cut edge alone, so shadows or ledges along the blade's back do not matter."""

    def __init__(self, f: Fam, view, p):
        self.f, self.at, self.xtip = f, p, view.xtip
        self.xs = _station_x(f, *p, view.xtip)
        self.xs_true = np.asarray(_station_true(f, *p, view.xtip))
        self.cols = (XS > 0.03) & (XS < _hi(f, self.xs, p[0])) & ~np.isnan(view.h)
        self.h = view.h[self.cols]

    @property
    def inside(self):
        """Whether every cut lies on the measured edge."""
        return min(self.xs) >= 0.02 and not max(self.xs) > self.xtip - 0.05

    def solve(self, roots):
        """(error, beta, gamma) of a code given by its cuts' heights."""
        sx, dx, k = self.at
        hc, reg, best = self.h, _aniso * len(self.h) * 0.02, None
        for top in TOPS:
            g = sx * _ideal(self.f, self.xs_true, roots, sx, dx, k, top)[self.cols]
            # Least squares for (beta, a) in h = beta + sx * a * ideal, with a ridge prior on a.
            A = np.array([[len(g), g.sum()], [g.sum(), (g * g).sum() + reg]])
            a = np.linalg.solve(A, np.array([hc.sum(), (g * hc).sum() + reg * _a_center]))[1]
            a = float(np.clip(a, _a_center - 0.15, _a_center + 0.15))
            beta = float(np.clip(np.mean(hc - a * g), -0.2, 0.2))
            e = float(np.mean(np.abs(hc - beta - a * g)) + GAMMA_PRIOR * (a - _a_center) ** 2 + _beta_prior * beta ** 2 + TOP_PRIOR * (top - 1.0) ** 2)
            if best is None or e < best[0]:
                best = (e, beta, sx * a)
        return best


def placed(f, views, code):
    """The view and alignment, among those the search tried, where a code fits best, and its error there."""
    global _xsh
    roots, best = f.roots[[int(np.argmin(np.abs(f.codes - c))) for c in code]], None
    for view, seen in views:
        _xsh = view.xsh if view.usual else 0.0
        for p in dict.fromkeys(tuple(v[2]) for v in seen):
            e = Fitter(f, view, p).solve(roots)[0]
            if best is None or e < best[2]:
                best = view, p, e
    return best


def describe(f: Fam, view, code, p):
    """What the interface shows of a reading: where the cuts sit in the view, their measured heights, and how much worse
    the edge fits with each cut one depth off."""
    fit = Fitter(f, view, p)
    roots = f.roots[[int(np.argmin(np.abs(f.codes - c))) for c in code]]
    e, beta, gamma = fit.solve(roots)
    margins = []
    for j in range(f.pins):
        others = []
        for r in f.roots:
            if r != roots[j]:
                t = roots.copy()
                t[j] = r
                others.append(fit.solve(t)[0] - e)
        margins.append(min(others))
    measured = (_measure(view.h, fit.xs, max(p[0] * f.flat / 2, 0.025)) - beta) / gamma
    return dict(sx=float(p[0]), dx=float(p[1]), k=float(p[2]), sy=1.0, stations=fit.xs.tolist(), measured=measured.tolist(), err=e, beta=beta, gamma=gamma,
                cut_margins=margins, xtip=float(view.xtip), view=(view.shift, view.scale), unit=view.H0 if view.usual else view.scale, chart=view.chart)


_a_center = 1.0  # expected depth/horizontal scale ratio (cos of the measured long-axis tilt)


NO_PLATEAU_DROP = 0.04  # bh fall of the top edge just behind the shoulder that marks a missing plateau
NO_PLATEAU_A = (0.92, 0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06, 1.08)
NO_PLATEAU_A_PRIOR = 0.1
NO_PLATEAU_ANISO = 0.05
DP_A_DEFAULT = (0.96, 0.98, 1.0, 1.02, 1.04)  # dpdecode.DP_A and DP_A_PRIOR otherwise
DP_A_PRIOR_DEFAULT = 1.0


def plateau_can_vanish(f):
    """The family's deepest cut at the first station is wide enough to reach the shoulder region
    that no_plateau inspects (Weiser, Yale), so a falling top edge there can be geometry, not wear."""
    half = f.flat / 2 + (1.0 - float(np.min(f.roots))) / f.slope
    return bool(f.first - half < 0.12)


def no_plateau(h, xsh):
    """True when the top edge falls steadily just behind the shoulder (no uncut blade there)."""
    seg = h[(XS > xsh + 0.02) & (XS < xsh + 0.12)]
    seg = seg[~np.isnan(seg)]
    return bool(len(seg) > 3 and seg[0] - seg[-1] > NO_PLATEAU_DROP)


def _set_a_center(c):
    global _a_center
    import dpdecode as _dp
    _a_center = 1.0 if c is None else float(c)
    _dp.DP_A_CENTER = _a_center


def cos_from_offset(far_offset, thick):
    """cos(long-axis tilt) from the far-face offset (bh) and the blank's thickness/blade-height ratio."""
    t = far_offset / thick
    return float(1.0 / np.sqrt(1.0 + t * t))


def reframe(arr, s, r):
    """Edge resampled so that crop x = s becomes x = 0 and lengths scale by r (crop -> blade units)."""
    ok = ~np.isnan(arr)
    if ok.sum() < 10:
        return np.full_like(arr, np.nan)
    src = XS / r + s
    out = np.interp(src, XS[ok], arr[ok] * r, left=np.nan, right=np.nan)
    out[np.interp(src, XS, (~ok).astype(float), left=1, right=1) > 0.5] = np.nan
    return out


def tilt_from_faces(near_top, near_bot, far_top, far_bot, thickness_bh=0.25):
    """cos(tilt about the key's long axis) from the near- and far-face outlines in the crop (bh units).

    Rolling the key by theta shifts the far face perpendicular to the blade by t*sin(theta) in the
    image while the blade height shrinks to H*cos(theta), so in crop units (blade height = 1) the
    shift is (t/H)*tan(theta). Measured as the median offset along the blade back and the uncut
    plateau, which are long and straight. Returns (cos_theta, offset_bh) or (None, None).
    """
    m = (XS > 0.1) & (XS < 2.5)
    d = np.concatenate([(far_bot - near_bot)[m], (far_top - near_top)[(XS > 0.02) & (XS < 0.12)]])
    d = d[~np.isnan(d)]
    if len(d) < 30:
        return None, None
    off = float(np.median(d))
    tan_t = abs(off) / thickness_bh
    return float(1.0 / np.sqrt(1.0 + tan_t ** 2)), off


@dataclass
class View:
    """The traced edge under one assumption about where the key sits: heights h above the blade's back over x from the
    shoulder. The usual view takes the shoulder step and the uncut blade beside it as they were traced (h = 1 there);
    views from the tip lay the type's nominal length back from the tip instead, for photos where the crop was placed
    wrongly or the shoulder is hidden, and are in blade heights of the type. The ruler's view has every point of the edge
    where the ruler (calib.py) puts it on the key, so that tilt, perspective and a shoulder found wrongly do not matter."""
    h: np.ndarray
    xtip: float
    xsh: float            # the shoulder as traced
    H0: float             # crop units per unit of h in the usual view, 1 from the tip
    usual: bool
    shift: float = 0.0    # crop x of the view's origin
    scale: float = 1.0    # crop units per unit of x
    step: float = 0.0     # the shoulder as traced on the bitting side, which on some blanks is not where xsh is
    chart: np.ndarray = None  # the ruler's view: where its points lie in the crop (on_chart)


TIP_SCALES = np.geomspace(0.58, 1.42, 23)  # sizes of the key, relative to the crop's, tried from the tip
TIP_VIEWS = 2      # of them read, those that fit best
# Key types read in full: those that fit best in a quick search, and always the most common ones.
SHORTLIST, COMMON = 4, ("KW1", "SC1", "AM5")
# Read only when asked for, or when a stamped code fits them: they look like a commoner type, or the networks do not know them.
CLONES = ("LSA5", "Y1B", "Y2B", "NA5")
UNSEEN = ("NA5",)  # of these, the ones no network knows: only a name on the head brings them up, not digits that could be their code
COARSE_LOOKS = 0.004  # weight of the log-probabilities by the looks of the key against the fit error (blade heights) in that choice


def _prepare(f, px_per_bh, far_offset, loose):
    """Set the search up for one key type: tilt, how precisely the blade height ties the depth scale."""
    global _aniso, _beta_prior
    import dpdecode as P
    _set_a_center(cos_from_offset(far_offset, f.thick) if far_offset is not None else 1.0)
    _beta_prior = BETA_PRIOR + (BETA_HIRES - BETA_PRIOR) * (res_factor(px_per_bh) - 1) / 15.0
    _aniso = NO_PLATEAU_ANISO if loose else aniso_for(px_per_bh)
    P.DP_A = NO_PLATEAU_A if loose else DP_A_DEFAULT
    P.DP_A_PRIOR = NO_PLATEAU_A_PRIOR if loose else DP_A_PRIOR_DEFAULT


def _usual_view(f, frame):
    global _xsh
    h, xsh, _, H0 = frame
    xtip = tip_x(h)
    if f.stop == "tip" and np.isnan(xtip):
        return None
    _xsh = xsh
    return View(h, xtip, xsh, float(H0), True, step=xsh)


def _tip_views(f, top, bot, frame):
    """The TIP_VIEWS best placements of the type's nominal length back from the tip, with their coarse searches."""
    global _xsh
    import dpdecode as P
    _, xsh, (a, b), H0 = frame
    y = top - (a * XS + b)
    y[np.isnan(top) | np.isnan(bot)] = np.nan
    ok = np.nonzero(np.isfinite(y) & (y > 0.15 * H0) & (XS > 0.5))[0]
    if f.stop == "tip" or not len(ok):
        return []
    _xsh = 0.0
    P.DP_A, P.DP_A_PRIOR = DP_A_DEFAULT, DP_A_PRIOR_DEFAULT
    xt, length, found = XS[ok[-1]], f.first + (f.pins - 1) * f.spacing + f.tail, []
    al = [(sx, dx, k) for k in (-0.03, 0.0, 0.03) for sx in (0.98, 1.0, 1.02) for dx in np.arange(-0.12, 0.121, 0.02)]
    for q in TIP_SCALES:
        shift = xt - q * length
        if shift < XS[0] - 0.55 * q or shift > 1.7:
            continue
        h, xtip = reframe(y, shift, 1 / q), (xt - shift) / q
        R = sorted(((v[0], *p, v[2], v[3], v[1], 0.0) for p, v in zip(al, P.dp_fits(f, h, xtip, al, *P.DP_COARSE_AB, coarse=True)) if v is not None),
                   key=lambda v: v[0])
        if R:
            found.append((R[0][0], q, View(h, xtip, (xsh - shift) / q, 1.0, False, float(shift), float(q), (xsh - shift) / q), R))
    found.sort(key=lambda v: v[0])
    out = []
    for v in found:
        if all(abs(np.log(v[1] / w[1])) > 0.07 for w in out):
            out.append(v)
        if len(out) == TIP_VIEWS:
            break
    return [(v[2], v[3]) for v in out]


RULER_AT = [(sx, dx, k) for k in (-0.02, 0.0, 0.02) for sx in (0.97, 1.0, 1.03) for dx in np.arange(-0.08, 0.081, 0.02)]  # alignments tried first in the ruler's view


def on_chart(x, h):
    """The terms in which a point of the ruler's view gives its place in the crop."""
    x, h = np.broadcast_arrays(np.asarray(x, float) - 1.4, np.asarray(h, float) - 0.8)
    return np.stack([np.ones_like(x), x, h, x * x, x * h], -1)


def in_crop(r, line, x, h):
    """Where a point of reading r (x along its view, height h there) lies in the crop, in blade heights. line: the blade's back."""
    if r["chart"] is not None:
        return on_chart(x, h) @ r["chart"]
    u = r["view"][0] + r["view"][1] * x
    return np.array([u, line[0] * u + line[1] + r["unit"] * h])


def across(top, ruler):
    """The height the ruler gives the traced edge in every column of the crop, or None."""
    at = np.isfinite(top)
    if ruler is None or at.sum() != len(ruler[1]):
        return None
    out = np.full(len(XS), np.nan)
    out[at] = ruler[1]
    return out


def _ruler_view(top, ruler, xsh):
    """The edge laid out by the ruler, or None if it shows too little. xsh: the shoulder as traced."""
    at = np.nonzero(np.isfinite(top))[0]
    if ruler is None or len(at) != len(ruler[0]):
        return None
    x, h = np.asarray(ruler[0], float), np.asarray(ruler[1], float)
    onward = np.r_[True, np.diff(np.maximum.accumulate(x)) > 0]
    x, h, at = x[onward], h[onward], at[onward]
    tip = np.nonzero((h > 0.15) & (x > 0.5))[0]
    if len(x) < 100 or x[-1] - x[0] < 1.0 or not len(tip):
        return None
    edge = np.interp(XS, x, h, left=np.nan, right=np.nan)
    for i in np.nonzero(np.diff(x) > 0.06)[0]:
        edge[(XS > x[i]) & (XS < x[i + 1])] = np.nan
    scale, shift = np.polyfit(x, XS[at], 1)
    chart = np.linalg.lstsq(on_chart(x, h), np.c_[XS[at], top[at]], rcond=None)[0]
    return View(edge, float(x[tip[-1]]), 0.0, 1.0, False, float(shift), float(scale), float(np.interp(xsh, XS[at], x)), chart)


def together(layouts):
    """[(probability, type, code, its entry, runner-up, its probability)] of every type, likeliest first, from what the type and
    its codes score in each layout of the edge ({type: (score, codes)}): the mean of the probabilities the layouts give."""
    chance, layouts = {}, [r for r in layouts if r]
    for found in layouts:
        u = np.array([v[0] for v in found.values()])
        u = np.exp(u - u.max())
        for (f, (_, codes)), share in zip(found.items(), u / u.sum()):
            z = np.array([c["z"] for c in codes])
            z = np.exp(z - z[0])
            for c, q in zip(codes, share * z / z.sum() / len(layouts)):
                had = chance.setdefault(f, {}).setdefault(c["code"], [0.0, 0.0, c, c["behind"]])
                had[0] += q
                if q > had[1]:  # drawn as the layout that speaks for it most has it
                    had[1:3] = q, c
                had[3] = min(had[3], c["behind"])
    out = []
    for f, codes in chance.items():
        (code, (p, _, entry, behind)), *rest = sorted(codes.items(), key=lambda v: -v[1][0])
        out.append((p, f, code, dict(entry, behind=behind), rest[0][0] if rest else None, rest[0][1][0] if rest else 0.0))
    return sorted(out, key=lambda v: -v[0])


def decode(top, bot, families=None, fixed=None, px_per_bh=None, far_offset=None, looks=None, tail=None, tail_ruler=None, ruler=None, front=True, blur=None,
           stamps=(), table=False):
    """Readings of a traced blade edge, best first: the best code of every key type worth considering, or only of the type
    `fixed`.

    The edge is read twice, in the same way and with the same weights: as it was traced, and laid out by the ruler. The two
    go wrong on different photos, so the mean of their probabilities is right more often than either.

    far_offset: how far the blade's far face shows beside the near one (tilt_from_faces), blade heights.
    looks: how likely each type is by the looks of the head and of the blade (keytype.py, both in the order of rank.LOOKS).
    tail: (top, bot) of a crop further along a blade too long for the first one, for types whose cuts are placed from
    the tip. ruler, tail_ruler: key coordinates (X, Y) of the edge traced in each crop, by calib.py. front: the key is seen from the front, with
    the tip to the right when the cuts are up. blur: how blurred the cuts are to the reader (keyprofile.blur), for
    certainty(). stamps: digits read on the head, [(digits, confidence)] (stamp_ocr.py), and names (rank.name_evidence).
    table: keep every candidate (fit_rank.py).
    """
    import dpdecode as P
    import rank
    edge = {stop: (t, b, blade_frame(t, b)) for stop, (t, b) in (("shoulder", (top, bot)), ("tip", tail or (top, bot)))}
    fams = [f for f in (families or FAMILIES) if fixed is None or f.id == fixed]
    ruled = None if edge["shoulder"][2] is None else _ruler_view(top, ruler, edge["shoulder"][2][1])
    beside = across(top, ruler) if tail is None else across(tail[0], tail_ruler)
    starts, readings, layouts = {}, {}, (False,) if ruled is None else (False, True)

    def start(f, by_ruler):
        """A type's view of the edge in one layout and its quick search there, or None."""
        global _xsh
        if (f.id, by_ruler) not in starts:
            found, frame = None, edge[f.stop][2]
            if by_ruler and f.stop == "tip":  # the ruler does not see the crop these are read on
                found = start(f, False)
            elif by_ruler:
                _prepare(f, px_per_bh, None, False)
                _xsh = 0.0
                fits = P.dp_fits(f, ruled.h, ruled.xtip, RULER_AT, *P.DP_COARSE_AB, coarse=True)
                found = ruled, False, sorted(((r[0], *p, r[2], r[3], r[1], 0.0) for p, r in zip(RULER_AT, fits) if r is not None), key=lambda r: r[0])
            elif frame is not None and (view := _usual_view(f, frame)) is not None:
                loose = no_plateau(view.h, view.xsh) and plateau_can_vanish(f)
                _prepare(f, px_per_bh, far_offset, loose)
                found = view, loose, P.dp_coarse(f, view.h, view.xtip, view.xsh)
                if f.ahead:  # or the step seen is the one that lies ahead, and the first cut may leave no uncut blade behind it
                    view, loose = replace(view, xsh=view.xsh - f.ahead), True
                    _prepare(f, px_per_bh, far_offset, loose)
                    _xsh = view.xsh
                    fits = P.dp_coarse(f, view.h, view.xtip, view.xsh)
                    if fits and (not found[2] or fits[0][0] < found[2][0][0]):
                        found = view, loose, fits
            starts[f.id, by_ruler] = found
        return starts[f.id, by_ruler]

    def prepare(f, view, loose):
        global _xsh
        _prepare(f, px_per_bh, None if view.chart is not None else far_offset, loose)
        _xsh = view.xsh if view.usual else 0.0  # a type read from the tail crop has another shoulder than the types before it

    def read(f, by_ruler):
        """(score against the other types, codes) of a type in one layout, or None; readings keeps every candidate too."""
        if by_ruler and f.stop == "tip":
            by_ruler = False
        if (f.id, by_ruler) not in readings:
            view, loose, coarse = start(f, by_ruler)
            prepare(f, view, loose)
            views = [(view, P.dp_search(f, view.h, view.xtip, _xsh, coarse, topn=2 if by_ruler else None))] if coarse else []
            if not by_ruler:
                t, b, frame = edge[f.stop]
                views += [(v, P.dp_search(f, v.h, v.xtip, 0.0, c, topn=2)) for v, c in _tip_views(f, t.copy(), b, frame)]
            every, codes = rank.codes(f, [v for v in views if v[1]], beside if f.stop == "tip" else ruler, front, every=table, stamps=stamps), {}
            for v in every:  # each code once, where it scores best
                codes.setdefault(v["code"], v)
            codes = list(codes.values())
            util = float(np.dot(rank.type_features(f, codes[0], looks), rank.TYPE_WEIGHTS)) + codes[0]["stamp"] + rank.name_evidence(f, stamps) if codes else 0.0
            readings[f.id, by_ruler] = (util, codes) if codes else None, every
        return readings[f.id, by_ruler][0]

    def shortlist(by_ruler):
        def rough(f):
            c = start(f, by_ruler)[2]
            return (c[0][0] if c else 9.0) + 0.5 * PRIOR.get(f.id, 0.006) - COARSE_LOOKS * sum(rank.looks(f, looks))
        ranked = sorted((f for f in fams if start(f, by_ruler) is not None and (fixed is not None or f.id not in CLONES)), key=rough)
        return ranked[:SHORTLIST] + [f for f in ranked[SHORTLIST:] if f.id in COMMON]

    def candidates(f, by_ruler):
        """Every code of a type considered in one layout: codes, measurements and type features, for fit_rank.py."""
        every = readings[f.id, by_ruler and f.stop != "tip"][1]
        return [v["code"] for v in every], np.array([v["raw"] for v in every]), np.array([rank.type_features(f, v, looks) for v in every])

    def digits_of(code):
        return "".join(str(v % 10) for v in code)

    found, spoken = [{f.id: r for f in shortlist(by) if (r := read(f, by))} for by in layouts], {s[0] for s in stamps}
    results = together(found)
    if stamps:
        # A name on the head can be that of a type that did not make a list, and the digits its code, or all but one digit of it if
        # no listed type fits them and its edge.
        cuts = {len(s) for s in spoken}
        fits = any(digits_of(code) in spoken and v["behind"] < rank.STAMP_AGREES for _, _, code, v, _, _ in results)
        for by, rows in zip(layouts, found):
            for f in fams:
                named = rank.name_evidence(f, stamps) > 0
                if f.id not in rows and (named or f.id not in UNSEEN and (f.pins in cuts or not fits and f.pins - 1 in cuts)) and start(f, by) is not None and (r := read(f, by)) and (named or r[1][0]["stamp"]):
                    rows[f.id] = r
        results = together(found)
    out = []
    for p, name, code, v, other, other_p in results:
        f, view = next(f for f in fams if f.id == name), v["view"]
        prepare(f, view, start(f, view.chart is not None)[1])
        scores, fits = zip(*((r[name][0], r[name][1][0]["z"] - r[name][1][0]["stamp"]) for r in found if name in r))
        r = dict(family=name, name=f.name, status=f.status, codes=list(code), p=float(p), alt_codes=list(other) if other else None, alt_p=float(other_p),
                 util=float(np.mean(scores)), fit=float(np.mean(fits)), stamp=v["stamp"], behind=v["behind"], stamped=digits_of(code) in spoken and v["behind"] < rank.STAMP_AGREES,
                 blur=blur, **describe(f, view, code, v["at"]))
        if table:
            r["tables"] = [candidates(f, by) if name in rows else None for by, rows in zip(layouts, found)]
        out.append(r)
    return out


def probability(results):
    """Probability of the first reading, its key type and its code."""
    return results[0]["p"] if results else 0.0


# A blurred edge is traced worse than the fit shows. How sure the first reading is follows from its probability and the blur
# by a logistic model: (constant, weight of the probability's log-odds, weight of the blur relative to BLUR, a log). Set by
# fit_rank.py on real photos from sources its weights had not seen, and so are the tiers. Mirrored in web/src/lib/decode.ts.
CERTAINTY, BLUR = (0.18, 1.20, -1.65), 0.019
CONF_HIGH = 0.88
CONF_MEDIUM = 0.53


def blurred(blur):
    """How much more blurred than usual the cuts are (a log)."""
    return np.log(np.maximum(blur or BLUR, 0.005) / BLUR)


def sureness(p, blur):
    """The two inputs of CERTAINTY."""
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p)), np.clip(blurred(blur), -1.0, 1.5)


def certainty(results):
    """How likely the first reading is right."""
    if not results:
        return 0.0
    a, b, c = CERTAINTY
    odds, soft = sureness(probability(results), results[0]["blur"])
    return float(1 / (1 + np.exp(-(a + b * odds + c * soft))))


def confidence(results):
    """Tier for the top decode: "high", "medium" or "low". Digits on the head that outweighed the edge make it "medium" at most."""
    import rank
    p = certainty(results)
    high = p >= CONF_HIGH and results[0]["behind"] < rank.STAMP_AGREES
    return "high" if high else "medium" if p >= CONF_MEDIUM else "low"
