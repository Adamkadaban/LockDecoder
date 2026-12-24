"""Decode a measured blade profile against the spec catalog (1D render-and-compare)."""
import json
import math
from dataclasses import dataclass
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


DEFAULT_THICKNESS = 0.080  # in; typical pin-tumbler blank


def load_families():
    out = []
    for f in CATALOG:
        H = f["blade_h"]
        lo, hi = f["depths"]
        codes = np.arange(lo, hi + 1, f.get("depth_step", 1))
        roots = (f["root0"] - (codes - lo) * f["increment"]) / H
        last = f["first_cut"] + (f["pins"] - 1) * f["spacing"]
        blade_len = f.get("blade_len") or (last + 0.17)
        out.append(Fam(f["id"], f["name"], f["pins"], f["stop"], f["first_cut"] / H, f["spacing"] / H, codes, roots,
                       f["macs"], 1.0 / math.tan(math.radians(f["angle"] / 2)), f["flat"] / H, f["status"],
                       f["increment"] / H, (blade_len - last) / H if f["stop"] == "shoulder" else float("nan"),
                       f.get("thickness", DEFAULT_THICKNESS) / H))
    return out


FAMILIES = load_families()
# Decoder knobs (compared with bench_decoder.py).
BETA_PRIOR = 0.1      # penalty weight on the vertical datum offset beta
GAMMA_PRIOR = 0.1     # penalty weight on the depth scale gamma - 1
FIX_DATUM = False     # if True, beta = 0 and gamma = 1 (datum from the uncut-blade normalisation)
BLUR_SIGMA = 0.0      # bh; Gaussian rounding of the ideal profile, modelling image blur
# Depth scale mode. The crop is isotropic, and both cut spacing and cut depths are measured in units
# of the traced blade height, so a mis-measured blade height scales both by the same factor:
# gamma should equal the fitted horizontal scale sx. "tied": gamma = sx * a with a near 1.
GAMMA_MODE = "tied"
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


SKIP_PLATEAU = False
TRIM = 1.0  # fraction of columns kept (smallest residuals) when scoring a fit; 1.0 = plain mean  # exclude the uncut stretch between shoulder and first cut from the code fit
# Prior penalty (bh error units) reflecting how common each family is among house keys. Weiser's
# finer depth grid and wider cutter fit worn or blurred Kwikset keys better than Kwikset's own spec,
# and Kwikset keys are far more common: at 0.012 the development photos gained 4 Kwikset readings and
# lost none, for 6 of 118 Weiser development renders.
PRIOR = {"KW1": 0.0, "SC1": 0.0, "KW10": 0.001, "SC4": 0.001, "WR5": 0.012, "WR6": 0.012, "Y1": 0.003, "M1": 0.003}


def blade_heights(top, bot):
    r = blade_frame(top, bot)
    return (None, None) if r is None else (r[0], r[1])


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


# A dip past the last station that never rises again was penalised as a missed cut, but the tip taper
# of real keys looks the same (a handheld SC1 read as Yale). Off: identical exact accuracy on KeyNet,
# real web photos and 366 balanced renders, 3 more type errors on already-wrong tilted renders.
DIP_CHECK = False
RAMP_WINDOW = False  # score fits up to the start of the tip ramp, so uncut-looking cuts count
_xramp = np.nan


def ramp_start(h, xtip, slope=0.25, skip=0.2):
    """x where the final steep descent to the tip begins (bh). Flat columns at the tip end face
    (up to `skip` bh) are passed over before following the descent."""
    if np.isnan(xtip):
        return np.nan
    ok = ~np.isnan(h)
    u = int(np.nonzero(ok & (XS <= xtip))[0][-1])
    step = 6  # columns; slope measured over ~0.033 bh

    def steep(u):
        return (u - step >= 0 and not np.isnan(h[u - step]) and
                (h[u - step] - h[u]) / (XS[u] - XS[u - step]) >= slope)

    u0 = u
    while not steep(u) and XS[u0] - XS[u] < skip and u - step >= 0:
        u -= step
    if not steep(u):
        return float(XS[u0])
    while steep(u):
        u -= step
    return float(XS[u])


_dip_thr = 0.05


def _unexplained_dip(h, x0, x1, thr=None, min_len=0.08):
    """True if, between x0 and the tip-ramp start x1, the edge falls more than thr below its running
    peak for at least min_len (bh): an extra cut the family's stations do not explain."""
    thr = _dip_thr if thr is None else thr
    if np.isnan(x1) or x1 <= x0:
        return False
    m = (XS > x0) & (XS < x1) & ~np.isnan(h)
    if m.sum() < 4:
        return False
    xs_, hs_ = XS[m], h[m]
    peak = np.maximum.accumulate(hs_)
    low = hs_ < peak - thr
    run, start = 0.0, None
    for x, l in zip(xs_, low):
        if l:
            start = x if start is None else start
            if x - start >= min_len:
                return True
        else:
            start = None
    return False


HI_PAD = 0.03      # bh scored past the last cut's flat
HI_FLAT = 1.0      # fraction of the last cut's half flat inside the scored window
RAMP_CLIP = False  # stop scoring where the tip ramp starts, if that is before the end of the window


def _hi(f, xs, sx):
    base = float(np.max(xs)) + HI_FLAT * sx * f.flat / 2 + HI_PAD
    if RAMP_WINDOW and f.stop == "shoulder" and not np.isnan(_xramp):
        return max(base, _xramp - 0.02)
    if RAMP_CLIP and not np.isnan(_xramp) and _xramp > float(np.max(xs)):
        return min(base, _xramp)
    return base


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


# Uncut blade top. 0: the spec's blade top (root depths and blade height from the catalog, so the
# plateau past the shoulder and the peaks between shallow cuts tie the codes to the catalog blade
# height). > 0: the top is the measured uncut height (the profile is normalised so the plateau past
# the shoulder is 1), and codes are tied only to the blade back and the spacing scale. Real blanks
# differ in height from the catalog value; the spec's root depths are measured from the blade back.
MCAP = 0.0
# With MCAP > 0: True caps at the higher of the spec top and the measured top (a blank taller than the
# catalog value reads right; a worn top lower than the spec keeps the spec datum); False: measured only.
MCAP_MAX = False
# Candidate uncut tops (blade-height units) for MCAP <= 0. Some real blanks are taller than the catalog
# height; with only the catalog top the fit explains a taller plateau by reading every cut one step
# deep. Each top above 1 costs TOP_PRIOR * (top - 1)^2, so renders built to the catalog keep top 1.
# Real Kwikset and American Lock blanks fit best 3 to 9% taller than the catalog. Tried in
# the fine search only (dpdecode.DP_TOPS_COARSE): 2 more of 34 held-out web photos, no loss on KeyNet
# or renders, at about 1.5 times the matching time.
TOPS = (1.0, 1.04, 1.08)
TOP_PRIOR = 1.0


def _ideal(f: Fam, xs_true, roots, sx, dx, k, cap=True, top=1.0):
    """Ideal bitting edge in the measured frame (uncapped root profile if cap is False)."""
    xm = XS - _origin(f, dx)
    denom = sx - k * xm
    xt = np.where(denom > 0.1, xm / np.maximum(denom, 0.1), np.nan)
    d = np.abs(xt[None, :] - xs_true[:, None]) - f.flat / 2
    prof = roots[:, None] + np.maximum(d, 0) * f.slope
    true_top = np.minimum(prof.min(0), top) if cap else prof.min(0)
    return true_top / (1 + k * xt)


def _persp(f: Fam, sx, dx, k):
    xm = XS - _origin(f, dx)
    denom = sx - k * xm
    xt = np.where(denom > 0.1, xm / np.maximum(denom, 0.1), np.nan)
    return 1 + k * xt


def _extra_cut(h, x0, x1, thr=0.06):
    seg = h[(XS > x0) & (XS < x1)]
    seg = seg[~np.isnan(seg)]
    if len(seg) < 4:
        return False
    peak, valley = -1e9, None
    for v in seg:
        if valley is None:
            if v > peak:
                peak = v
            elif peak - v > thr:
                valley = v
        else:
            valley = min(valley, v)
            if v - valley > thr:
                return True
    return False


TAIL_PEN = 0.03   # tip too close to or too far from the last cut for this family
EXTRA_PEN = 0.03  # an unexplained cut (a dip and a rise) beyond the last station
EXTRA_CUT_CHECK = True
DIP_PEN = 0.03    # only a dip past the last station that does not rise again (it can be the tip taper)


def _tail_penalty(f: Fam, h, xs, sx, xtip):
    """Penalty for a fit whose blade past the last cut does not look like this family's."""
    if np.isnan(xtip):
        return 0.0
    penalty = 0.0
    sp = sx * f.spacing
    if f.stop == "shoulder":
        tail = (xtip - xs[-1]) / sx
        if tail < 0.25 or tail > 0.85:
            penalty += TAIL_PEN
    if EXTRA_CUT_CHECK and _extra_cut(h, xs[-1] + 0.5 * sp, xtip - 0.03):
        penalty += EXTRA_PEN
    elif DIP_CHECK and f.stop == "shoulder" and _unexplained_dip(h, xs[-1] + 0.5 * sp, _xramp):
        penalty += DIP_PEN
    return penalty


def fit_family(f: Fam, h, xtip, sxs, dxs, ks, sys_, topk=1):
    best = None
    cands = []
    i = np.arange(f.pins)
    for k in ks:
        for sx in sxs:
            for dx in dxs:
                xs = _station_x(f, sx, dx, k, xtip)
                if xs.min() < 0.02 or (not np.isnan(xtip) and xs.max() > xtip - 0.05):
                    continue
                xs_true = _station_true(f, sx, dx, k, xtip)
                r = _measure(h, xs, max(sx * f.flat / 2, 0.025))
                if np.any(np.isnan(r)):
                    continue
                penalty = _tail_penalty(f, h, xs, sx, xtip)
                lo = 0.03
                hi = _hi(f, xs, sx)
                cols = (XS > lo) & (XS < hi) & ~np.isnan(h)
                persp = 1 + k * np.asarray(xs_true)
                for sy in sys_:
                    target = r * sy * persp
                    idx = np.abs(target[:, None] - f.roots[None, :]).argmin(1)
                    roots = f.roots[idx]
                    ideal = _ideal(f, np.asarray(xs_true), roots, sx, dx, k)
                    err = np.nanmean(np.abs(h[cols] * sy - ideal[cols])) + penalty
                    codes = f.codes[idx]
                    if np.any(np.abs(np.diff(codes)) > f.macs):
                        err += 0.02
                    if topk > 1 or best is None or err < best["err"]:
                        resid = target - roots
                        cand = dict(err=float(err), penalty=float(penalty), sx=float(sx), dx=float(dx), k=float(k), sy=float(sy),
                                    codes=codes.tolist(), stations=xs.tolist(), measured=target.tolist(),
                                    margin=float(np.max(np.abs(resid)) / f.increment))
                        if best is None or err < best["err"]:
                            best = cand
                        if topk > 1:
                            cands.append(cand)
    if topk > 1:
        cands.sort(key=lambda c: c["err"])
        picked = []
        for c in cands:  # distinct alignments
            if all(abs(c["dx"] - p["dx"]) > 0.025 or abs(c["sx"] - p["sx"]) > 0.03 for p in picked):
                picked.append(c)
            if len(picked) == topk:
                break
        return picked
    return best


def _blur_profile(prof, sigma_bh):
    """Round an ideal top-edge profile as a blurred image would: the 0.5 contour of a blurred
    notch rises at narrow roots. Approximated by a 1D Gaussian smoothing of the edge height."""
    s = sigma_bh * PX
    r = int(np.ceil(3 * s))
    if r < 1:
        return prof
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    p = np.where(np.isnan(prof), 1.0, prof)
    out = np.convolve(np.pad(p, r, mode="edge"), k, mode="valid")
    out[np.isnan(prof)] = np.nan
    return out


def refine_codes(f: Fam, h, best, xtip, passes=3, margins=True):
    """Coordinate descent over depth codes using only the cut edge.

    For each candidate bitting the blade datum is re-solved: h ~ beta + gamma * ideal(x), with
    (beta, gamma) by least squares. This removes dependence on the predicted blade bottom
    (shadows, ledges) and the uncut-height normalisation; the uncut shoulder region and the known
    cutter flank slope keep codes identifiable.
    """
    sx, dx, k = best["sx"], best["dx"], best["k"]
    i = np.arange(f.pins)
    xs = _station_x(f, sx, dx, k, xtip)
    xs_true = _station_true(f, sx, dx, k, xtip)
    sp = sx * f.spacing
    x_lo = (xs.min() - 0.6 * sp) if SKIP_PLATEAU else 0.03
    cols = (XS > max(x_lo, 0.03)) & (XS < _hi(f, xs, sx)) & ~np.isnan(h)
    hc = h[cols]
    persp = _persp(f, sx, dx, k)
    code_idx = np.array([int(np.argmin(np.abs(f.codes - c))) for c in best["codes"]])
    cache = {}

    def solve(idx):
        key = idx.tobytes()
        if key in cache:
            return cache[key]
        best_t = None
        for t_top in (TOPS if MCAP <= 0 else (1.0,)):
            full = _ideal(f, np.asarray(xs_true), f.roots[idx], sx, dx, k, cap=MCAP <= 0, top=t_top)
            if BLUR_SIGMA > 0:
                full = _blur_profile(full, BLUR_SIGMA)
            ideal = full[cols]
            top = MCAP / persp[cols] if MCAP > 0 else None
            # With a measured top, the datum is fitted on the columns below it (the cut region).
            fitc = np.ones(len(ideal), bool) if top is None else ideal < 0.995 / persp[cols]
            if fitc.sum() < 8:
                fitc = np.ones(len(ideal), bool)
            if FIX_DATUM:
                beta, gamma = 0.0, 1.0
            elif GAMMA_MODE == "tied":
                # Least squares for (beta, a) in h = beta + sx * a * ideal, with a ridge prior on a - 1.
                g = sx * ideal[fitc]
                A = np.c_[np.ones_like(g), g]
                n = len(g)
                reg = _aniso * n * 0.02
                AtA = A.T @ A + np.diag([0.0, reg])
                Atb = A.T @ hc[fitc] + np.array([0.0, reg * _a_center])
                beta, a = np.linalg.solve(AtA, Atb)
                a = float(np.clip(a, _a_center - 0.15, _a_center + 0.15))
                gamma = sx * a
                beta = float(np.clip(np.mean(hc[fitc] - gamma * ideal[fitc]), -0.2, 0.2))
            else:
                A = np.c_[np.ones_like(ideal[fitc]), ideal[fitc]]
                (beta, gamma), *_ = np.linalg.lstsq(A, hc[fitc], rcond=None)
                gamma = float(np.clip(gamma, 0.85, 1.15))
                beta = float(np.clip(np.mean(hc[fitc] - gamma * ideal[fitc]), -0.2, 0.2))
            dev = (gamma / sx - _a_center) if GAMMA_MODE == "tied" else (gamma - 1)
            model = beta + gamma * ideal
            if top is not None:
                model = np.minimum(model, np.maximum(top, beta + gamma / persp[cols]) if MCAP_MAX else top)
            ar = np.abs(hc - model)
            if TRIM < 1.0:
                ar = np.partition(ar, int(len(ar) * TRIM) - 1)[: int(len(ar) * TRIM)]
            e = np.mean(ar) + GAMMA_PRIOR * dev ** 2 + _beta_prior * beta ** 2
            if np.any(np.abs(np.diff(f.codes[idx])) > f.macs):
                e += 0.02
            e += TOP_PRIOR * (t_top - 1.0) ** 2
            if best_t is None or e < best_t[0]:
                best_t = (e, beta, gamma)
        e, beta, gamma = best_t
        cache[key] = (e, beta, gamma)
        return cache[key]

    def descend(idx, e):
        for _ in range(passes):
            changed = False
            for j in range(f.pins):
                for c in range(len(f.codes)):
                    if c == idx[j]:
                        continue
                    trial = idx.copy()
                    trial[j] = c
                    et = solve(trial)[0]
                    if et < e - 1e-6:
                        e, idx, changed = et, trial, True
            if not changed:
                break
        return idx, e

    idx, e = descend(code_idx.copy(), solve(code_idx)[0])
    if passes and SHIFT_MOVES:
        # Shifting every code together trades against the datum (beta, gamma) and is unreachable by
        # single-cut moves; try it explicitly, then descend again from the shifted bitting.
        for sh in SHIFT_MOVES:
            trial = np.clip(idx + sh, 0, len(f.codes) - 1)
            if np.array_equal(trial, idx):
                continue
            ti, te = descend(trial, solve(trial)[0])
            if te < e - 1e-6:
                idx, e = ti, te
    e, beta, gamma = solve(idx)
    margin_list = []
    for j in (range(f.pins) if margins else []):
        alts = []
        for c in range(len(f.codes)):
            if c != idx[j]:
                t = idx.copy()
                t[j] = c
                alts.append(solve(t)[0] - e)
        margin_list.append(float(min(alts)) if alts else 1.0)
    best = dict(best)
    roots = f.roots[idx]
    best.update(err=float(e) + best.get("penalty", 0.0), beta=beta, gamma=gamma, codes=f.codes[idx].tolist(),
                cut_margins=margin_list or best.get("cut_margins", []), measured=((np.asarray(_measure(h, xs, max(sx * f.flat / 2, 0.025))) - beta) / gamma).tolist())
    return best


SHIFT_MOVES = (-2, -1, 1, 2)
JOINT = True   # alternate alignment and code refinement from several starting alignments
JOINT_STARTS = 4
COARSE_STEP = (0.025, 0.02)  # sx, dx steps of the coarse alignment grid
FULL_FAMILIES = 6  # refine fully only this many families (lowest coarse error); 0 = all. Same accuracy on dev, ~1.6x faster
REST_TOPN = 1
DP_ONLY = True  # with USE_DP, skip the local joint search entirely
USE_DP = True  # exact code search (dpdecode.py) for the shortlisted families
JOINT_FAMILIES = 12  # families given the joint (exact) search; 12 = all


def _aligned(f, h, xtip, c, sx, dx, k):
    xs = _station_x(f, sx, dx, k, xtip)
    if xs.min() < 0.02 or (not np.isnan(xtip) and xs.max() > xtip - 0.05):
        return None
    penalty = _tail_penalty(f, h, xs, sx, xtip)
    r = _measure(h, xs, max(sx * f.flat / 2, 0.025))
    if np.any(np.isnan(r)):
        return None
    return dict(c, sx=float(sx), dx=float(dx), k=float(k), stations=xs.tolist(), measured=r.tolist(),
                penalty=penalty, sy=1.0)


JOINT_STEP = (0.01, 0.01, 0.02)  # sx, dx, k step of the local alignment search


def joint_fit(f, h, xtip, start, rounds=4):
    """Alternate: codes at fixed alignment, then a local alignment search at fixed codes."""
    cur = refine_codes(f, h, start, xtip, margins=False)
    ssx, sdx, sk = JOINT_STEP
    for _ in range(rounds):
        best = cur
        for k in (cur["k"] - sk, cur["k"], cur["k"] + sk):
            for sx in cur["sx"] + ssx * np.arange(-2, 3):
                for dx in cur["dx"] + sdx * np.arange(-2, 3):
                    a = _aligned(f, h, xtip, cur, sx, dx, k)
                    if a is None:
                        continue
                    e = refine_codes(f, h, a, xtip, passes=0, margins=False)
                    if e["err"] < best["err"] - 1e-7:
                        best = e
        moved = best is not cur
        cur = refine_codes(f, h, best, xtip, margins=False) if moved else best
        if not moved:
            break
    return refine_codes(f, h, cur, xtip, passes=0)  # final pass computes per-cut margins


# Geometric plausibility of a fit, used only to rank families. On sharp photos the rectified frame
# is accurate, so a family that needs an unusual horizontal scale, shoulder offset or tip distance
# to fit is less likely than one that fits at nominal geometry. Weighted by resolution (0 at
# KeyNet's ~45 px per blade height, full from ~180).
GEO_W = dict(tail=0.05, sx=0.3, dx=0.1)
GEO_TOL = dict(tail=0.15, sx=0.02, dx=0.04)
DX_CENTER = -0.02
GEO_XMID = 1.5  # bh from the shoulder where the local scale is evaluated
PRIOR_SCALE = 0.5
_geo_s = 0.0
_a_center = 1.0  # expected depth/horizontal scale ratio (cos of the measured long-axis tilt)


RANK = True         # choose codes and key types with rank.py instead of the lowest fit error
KEEP_TABLE = False  # leave every candidate's features in the results (fit_rank.py)


def _order(r):
    return -r["util"] if RANK and "util" in r else r["score"]


def _ranked(f, r, h, H0, xtip):
    """The result r of one key type with the code rank.py prefers, its score `util`, the log-sum `lse`
    of every candidate's score, and the runner-up."""
    import rank
    codes, where, F = rank.table(f, h, H0, xtip, r, _a_center)
    if KEEP_TABLE:
        r["table"] = (codes, F)
    if not RANK:
        return r
    z = F @ rank.WEIGHTS[:-1]
    top = np.argsort(-z, kind="stable")[:2]
    best = codes[top[0]]
    if where[top[0]] is not None and best != tuple(r["codes"]):
        a = _aligned(f, h, xtip, dict(codes=list(best)), *where[top[0]])
        r = {**r, **refine_codes(f, h, a, xtip, passes=0)} if a else {**r, "codes": list(best)}
    r.update(util=float(z[top[0]]), lse=float(z.max() + np.log(np.exp(z - z.max()).sum())))
    r.pop("alt_margin", None)
    r["alt_codes"] = list(codes[top[1]]) if len(top) > 1 else None
    r["alt_util"] = float(z[top[1]]) if len(top) > 1 else None
    return r


def probability(results):
    """Probability of the first result's code among every candidate of every key type."""
    if not results or "util" not in results[0]:
        return 0.0
    m = max(r["lse"] for r in results)
    return float(np.exp(results[0]["util"] - m) / sum(np.exp(r["lse"] - m) for r in results))


def _family_score(f, r, xsh):
    s = r["err"] + PRIOR_SCALE * (PRIOR.get(f.id, 0.004) + (0.002 if f.status != "verified" else 0.0))
    if _geo_s > 0:
        # sx and k trade off against each other; the local scale mid-blade is what the fit pins down.
        s_mid = r["sx"] / (1 + r["k"] * GEO_XMID) ** 2
        g = GEO_W["sx"] * max(0.0, abs(s_mid * _a_center - 1) - GEO_TOL["sx"])
        g += GEO_W["dx"] * max(0.0, abs(r["dx"] - xsh - DX_CENTER) - GEO_TOL["dx"])
        if np.isfinite(f.tail) and np.isfinite(r.get("xtip", np.nan)):
            tail = (r["xtip"] - r["stations"][-1]) / r["sx"]
            g += GEO_W["tail"] * max(0.0, abs(tail - f.tail) - GEO_TOL["tail"])
        s += _geo_s * g
    return s


def _grid_fit(f, h, xtip, xsh):
    coarse = fit_family(f, h, xtip, np.arange(0.9, 1.101, COARSE_STEP[0]), np.arange(xsh - 0.06, xsh + 0.061, COARSE_STEP[1]),
                        np.arange(-0.04, 0.041, 0.04), [1.0])
    if coarse is None:
        return None
    sx0, dx0, k0 = coarse["sx"], coarse["dx"], coarse["k"]
    fine = fit_family(f, h, xtip, np.arange(sx0 - 0.0125, sx0 + 0.013, 0.00625),
                      np.arange(dx0 - 0.01, dx0 + 0.011, 0.005), np.arange(k0 - 0.03, k0 + 0.031, 0.01),
                      np.arange(0.97, 1.031, 0.015))
    return refine_codes(f, h, fine, xtip)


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


# American Lock keys have a neck taller than the blade between the bow and the shoulder the cuts are
# measured from. When the locator anchors the crop at the bow, the crop's height unit is the neck and
# the shoulder step sits past where blade_frame looks for it. For NECK_FAMS a sharp step at
# x in NECK_X is taken as the shoulder: the edge is re-anchored there and rescaled by NECK_R (neck
# height / blade height), decoded again, and kept if it fits better.
NECK_FAMS = ("AM", "AM5")
NECK_X = (0.3, 1.7)
NECK_R = (1.2, 1.3)


def neck_step(top):
    """x of the rightmost near-vertical drop in the top edge within NECK_X, or None."""
    k = 4
    drop = top[:-k] - top[k:]
    cand = np.nonzero((drop > 0.05) & (XS[:-k] > NECK_X[0]) & (XS[:-k] < NECK_X[1]))[0]
    return float(XS[min(cand[-1] + k, len(XS) - 1)]) if len(cand) else None


def reframe(arr, s, r):
    """Edge resampled so that crop x = s becomes x = 0 and lengths scale by r (crop -> blade units)."""
    ok = ~np.isnan(arr)
    if ok.sum() < 10:
        return np.full_like(arr, np.nan)
    src = XS / r + s
    out = np.interp(src, XS[ok], arr[ok] * r, left=np.nan, right=np.nan)
    out[np.interp(src, XS, (~ok).astype(float), left=1, right=1) > 0.5] = np.nan
    return out


def decode(top, bot, families=None, fixed=None, joint=None, px_per_bh=None, a_center=None, far_offset=None, head=None):
    """decode_frame, plus the neck alternative for NECK_FAMS (see NECK_FAMS). head: probabilities of the
    key's head (head.py), which weigh in when key types are compared."""
    results = _decode(top, bot, families, fixed, joint, px_per_bh, a_center, far_offset)
    if head is None or not RANK or not results or "util" not in results[0]:
        return results
    import rank
    return rank.with_head(results, head)


def _decode(top, bot, families, fixed, joint, px_per_bh, a_center, far_offset):
    results = decode_frame(top, bot, families, fixed, joint, px_per_bh, a_center, far_offset)
    fams = [f for f in (families or FAMILIES) if f.id in NECK_FAMS and (fixed is None or f.id == fixed)]
    s = neck_step(top) if fams else None
    if s is None:
        return results
    for f in fams:
        alts = [r for rr in NECK_R
                for r in decode_frame(reframe(top, s, rr), reframe(bot, s, rr), [f], f.id, joint, px_per_bh,
                                      a_center, far_offset)[:1]
                if (r.update(neck=(s, rr)) or True)]
        if not alts:
            continue
        if KEEP_TABLE:
            results += alts
            continue
        alt = min(alts, key=_order)
        cur = next((i for i, r in enumerate(results) if r["family"] == f.id), None)
        if cur is None or _order(alt) < _order(results[cur]):
            if cur is not None:
                results.pop(cur)
            results.append(alt)
    return sorted(results, key=_order)


def decode_frame(top, bot, families=None, fixed=None, joint=None, px_per_bh=None, a_center=None, far_offset=None):
    """Return candidate decodes sorted by score. `fixed` restricts to one family id.
    `joint` overrides the JOINT setting (False gives the fast single-pass decode).
    a_center: expected depth-to-horizontal scale ratio, cos(tilt about the key's long axis);
    None means no measurement (1.0). far_offset: measured far-face offset in bh (tilt_from_faces);
    when given, the tilt is derived per family from its thickness and overrides a_center."""
    joint = JOINT if joint is None else joint
    global _aniso, _beta_prior, _xramp, _dip_thr, _geo_s, _xsh

    def center(f):
        return cos_from_offset(far_offset, f.thick) if far_offset is not None else a_center

    _set_a_center(a_center if far_offset is None else cos_from_offset(far_offset, 0.24))
    _dip_thr = max(0.05, 3.0 / px_per_bh) if px_per_bh else 0.07  # at least ~3 source pixels
    _aniso = aniso_for(px_per_bh)
    rf = res_factor(px_per_bh)
    _beta_prior = BETA_PRIOR + (BETA_HIRES - BETA_PRIOR) * (rf - 1) / 15.0
    _geo_s = (rf - 1) / 15.0
    frame = blade_frame(top, bot)
    if frame is None:
        return []
    h, xsh, _, H0 = frame
    _xsh = xsh
    # A deep first cut can remove the uncut blade behind the shoulder (Weiser, Yale): the height
    # normalisation then rests on a cutter flank, so the depth scale is not tied to the spacing.
    # Applied per family, only to types whose deepest first cut can reach the shoulder.
    observed = no_plateau(h, xsh)
    aniso0 = _aniso

    def family_setup(f):
        global _aniso
        import dpdecode as _dp
        loose = observed and plateau_can_vanish(f)
        _set_a_center(center(f))
        _dp.DP_A = NO_PLATEAU_A if loose else DP_A_DEFAULT
        _dp.DP_A_PRIOR = NO_PLATEAU_A_PRIOR if loose else DP_A_PRIOR_DEFAULT
        _aniso = NO_PLATEAU_ANISO if loose else aniso0

    xtip = tip_x(h)
    _xramp = ramp_start(h, xtip)
    # Tip-stop stations are placed from the tip; without one they are undefined.
    fams = [f for f in (families or FAMILIES)
            if (fixed is None or f.id == fixed) and not (f.stop == "tip" and np.isnan(xtip))]
    results = []
    if joint and USE_DP and DP_ONLY:
        # Exact search per family (as in web/src/lib/decode.ts); the grid fit is only a fallback.
        from dpdecode import dp_coarse, dp_decode
        # Coarse grid for every family; full refinement (DP_TOPN starts) for the FULL_FAMILIES with
        # the lowest coarse error, a short one (one start) for the rest. A user-fixed family is
        # always refined fully.
        coarse = {}
        for f in fams:
            family_setup(f)
            coarse[f.id] = dp_coarse(f, h, xtip, xsh)
        order = sorted((c[0][0] if c else 9.0, fid) for fid, c in coarse.items())
        full = {fid for _, fid in order[:FULL_FAMILIES]} if FULL_FAMILIES else set(coarse)
        for f in fams:
            family_setup(f)
            r = dp_decode(f, h, xtip, xsh, coarse=coarse[f.id] or None,
                          topn=None if f.id in full else REST_TOPN) if coarse[f.id] else None
            if r is None:
                r = _grid_fit(f, h, xtip, xsh)
                if r is None:
                    continue
            r.update(family=f.id, name=f.name, status=f.status, xtip=float(xtip), refined=f.id in full,
                     a_center=_a_center)
            r["score"] = _family_score(f, r, xsh)
            results.append(_ranked(f, r, h, float(H0), xtip) if RANK or KEEP_TABLE else r)
        return sorted(results, key=_order)
    for f in fams:
        coarse = fit_family(f, h, xtip, np.arange(0.9, 1.101, COARSE_STEP[0]), np.arange(xsh - 0.06, xsh + 0.061, COARSE_STEP[1]),
                            np.arange(-0.04, 0.041, 0.04), [1.0])
        if coarse is None:
            continue
        sx0, dx0, k0 = coarse["sx"], coarse["dx"], coarse["k"]
        fine = fit_family(f, h, xtip, np.arange(sx0 - 0.0125, sx0 + 0.013, 0.00625),
                          np.arange(dx0 - 0.01, dx0 + 0.011, 0.005), np.arange(k0 - 0.03, k0 + 0.031, 0.01),
                          np.arange(0.97, 1.031, 0.015))
        fine = refine_codes(f, h, fine, xtip)
        fine.update(family=f.id, name=f.name, status=f.status, xtip=float(xtip))
        fine["score"] = _family_score(f, fine, xsh)
        results.append(fine)
    results.sort(key=lambda r: r["score"])
    if joint and results:
        upgraded = []
        for r in results[:JOINT_FAMILIES]:
            f = next(ff for ff in fams if ff.id == r["family"])
            starts = [] if (USE_DP and DP_ONLY) else (fit_family(
                f, h, xtip, np.arange(0.9, 1.101, COARSE_STEP[0]), np.arange(xsh - 0.08, xsh + 0.081, COARSE_STEP[1]),
                np.arange(-0.04, 0.041, 0.04), [1.0], topk=JOINT_STARTS) or [])
            starts = starts + [r]
            j = None if (USE_DP and DP_ONLY) else min((joint_fit(f, h, xtip, s0) for s0 in starts), key=lambda c: c["err"])
            if USE_DP and DP_ONLY:
                from dpdecode import dp_decode
                j = dp_decode(f, h, xtip, xsh) or r
            elif USE_DP:
                from dpdecode import dp_decode
                d = dp_decode(f, h, xtip, xsh)
                # The exact search optimises the pure fit; compare without the plausibility penalties,
                # which only rank families.
                if d is not None and d["err"] - d.get("penalty", 0) <= j["err"] - j.get("penalty", 0) + 1e-9:
                    j = d
            if (USE_DP and DP_ONLY) or j["err"] < r["err"] or (USE_DP and j["err"] - j.get("penalty", 0) <= r["err"] - r.get("penalty", 0)):
                j.update(family=f.id, name=f.name, status=f.status, xtip=float(xtip))
                j["score"] = _family_score(f, j, xsh)
                upgraded.append(j)
            else:
                upgraded.append(r)
        results = sorted(upgraded + results[JOINT_FAMILIES:], key=lambda r: r["score"])
    return results


# Tiers on the probability of the first result, set by fit_rank.py on real photos from sources its weights
# had not seen: at or above CONF_HIGH, readings were exact four times in five; from CONF_MEDIUM, three in
# five; below it, one in five. Mirrored in web/src/lib/decode.ts.
CONF_HIGH = 0.61
CONF_MEDIUM = 0.37


def confidence(results):
    """Tier for the top decode: "high", "medium" or "low"."""
    p = probability(results)
    return "high" if p >= CONF_HIGH else "medium" if p >= CONF_MEDIUM else "low"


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
