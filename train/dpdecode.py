"""Exact code search by dynamic programming over cuts.

For a fixed alignment (sx, dx, k) and datum (beta, gamma), the ideal bitting edge between two
adjacent stations depends only on those two cuts (for bittings that respect MACS, a cut's flank
never undercuts its neighbour's neighbour). The L1 fit error is a sum over columns, so it splits
into pairwise terms and the best code vector is found exactly with a Viterbi pass. The alignment
is searched on a grid, coarse to fine.
"""
import numpy as np

import decode as D
from decode import XS

DP_SX = (0.90, 1.10, 0.01)
DP_DX = (-0.08, 0.08, 0.01)
DP_DX_FAM = {}  # per key type override of DP_DX, e.g. {"AM5": (-0.24, 0.24, 0.01)}
DP_K = (-0.04, 0.04, 0.01)
DP_K_TIP = (-0.04, 0.04, 0.005)  # tip-stop: k and sx are strongly coupled through the tip anchor
DP_A = (0.96, 0.98, 1.0, 1.02, 1.04)  # relative to DP_A_CENTER; depth-to-spacing scale ratio; tilt up to 15 deg foreshortens one axis by up to 3.5%
DP_BETA = tuple(np.round(np.arange(-0.07, 0.0701, 0.01), 3))
DP_SHEAR = None  # e.g. (-0.06, 0.06, 0.02): crop-frame shear grid (x shift per unit height); None disables
DP_TOPN = 4            # coarse minima refined on the fine grid (8 until December 2: same accuracy, slower)
DP_TOPS_COARSE = False  # True: the coarse grid also tries decode.TOPS (same results, slower)
DP_COARSE_DATUM = True  # coarse grid over a reduced datum set (DP_COARSE_AB); full datum grid when refining
DP_COARSE_AB = ((1.0,), (-0.06, -0.03, 0.0, 0.03, 0.06))
DP_PATTERN = (0.01, 0.01, 0.01)  # initial sx, dx, k steps of the pattern search
DP_PATTERN_ITERS = 12
DP_COL_STRIDE = 2  # fit every n-th crop column (a depth step spans 7 to 12 columns); 2: about half the time, no real photo changed
DP_TWO_STAGE = False  # True: faster, but lost a hard case on dev; the blind-tested configuration is False
DP_PATTERN2 = (0.005, 0.005, 0.005)
DP_BETA_PRIOR = 0.3   # soft penalty on the datum offset (err units per bh^2)
DP_A_CENTER = 1.0  # set per photo by decode(a_center=...) from the measured tilt
DP_GAMMA_CENTER = False  # True: prior on depth scale gamma = sx*a around 1 (tilt-consistent); False: on a around 1
DP_A_PRIOR = 1.0  # soft penalty on (a - 1)^2: real worn keys exploit free anisotropy
DP_POLISH_PASSES = 0  # coordinate-descent passes of decode.refine_codes after the exact search (0: keep its codes)


def _cuts(f, xs_true, sx, dx, k, cols):
    """V-profiles of every cut for every code at the given columns: (pins, D, ncols), plus the
    perspective divisor (ncols,)."""
    xm = XS[cols] - D._origin(f, dx)
    denom = sx - k * xm
    xt = np.where(denom > 0.1, xm / np.maximum(denom, 0.1), np.nan)
    d = np.maximum(np.abs(xt[None, :] - xs_true[:, None]) - f.flat / 2, 0) * f.slope  # (pins, n)
    V = f.roots[None, :, None] + d[:, None, :]
    return V, 1 + k * xt


try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]


@njit(cache=True)
def _dp_core(hc, xt, persp, s_idx, xt_st, roots, codes, macs, flat, slope, sx, A, B, T, pen, over, wcol, mcap, mcap_max):
    """Exact Viterbi over codes. Columns are sorted by x; s_idx[j] is the first column at or after
    station j. In the segment between stations j and j+1 the left cut's capped V-profile is
    non-decreasing and the right cut's non-increasing, so the ideal edge follows the left cut up to
    their crossover and the right cut after it; with per-cut prefix sums each code pair costs one
    binary search (datum-independent) and two lookups per datum."""
    n = hc.shape[0]
    P = xt_st.shape[0]
    D = roots.shape[0]
    G = A.shape[0]
    hf = flat / 2.0
    INF = 1e18
    wsum = 0.0
    for col in range(n):
        wsum += wcol[col]

    def V(i, c, col):
        d = abs(xt[col] - xt_st[i]) - hf
        if d < 0.0:
            d = 0.0
        return roots[c] + d * slope  # uncapped: the top cap depends on the datum (T[g]) and is applied in E

    def E(g, col, v):
        if mcap <= 0.0 and v > T[g]:
            v = T[g]
        m = B[g] + sx * A[g] * v / persp[col]
        if mcap > 0.0:
            top = mcap / persp[col]
            if mcap_max:
                spec_top = B[g] + sx * A[g] / persp[col]
                if spec_top > top:
                    top = spec_top
            if m > top:
                m = top
        return wcol[col] * abs(hc[col] - m)

    unary = np.zeros((G, P, D))
    # prefix columns: cut 0; suffix: last cut
    for c in range(D):
        for col in range(0, s_idx[0]):
            v = V(0, c, col)
            for g in range(G):
                unary[g, 0, c] += E(g, col, v)
        for col in range(s_idx[P - 1], n):
            v = V(P - 1, c, col)
            for g in range(G):
                unary[g, P - 1, c] += E(g, col, v)
    cost = np.empty((G, D))
    for g in range(G):
        for c in range(D):
            cost[g, c] = unary[g, 0, c]
    back = np.zeros((G, P, D), np.int64)
    for j in range(P - 1):
        c0, c1 = s_idx[j], s_idx[j + 1]
        m = c1 - c0
        PA = np.zeros((G, D, m + 1))
        PB = np.zeros((G, D, m + 1))
        for c in range(D):
            for t in range(m):
                col = c0 + t
                va = V(j, c, col)
                vb = V(j + 1, c, col)
                for g in range(G):
                    PA[g, c, t + 1] = PA[g, c, t] + E(g, col, va)
                    PB[g, c, t + 1] = PB[g, c, t] + E(g, col, vb)
        cross = np.empty((D, D), np.int64)
        for a in range(D):
            for b in range(D):
                lo, hi = 0, m  # first t with Va >= Vb (m if none)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if V(j, a, c0 + mid) >= V(j + 1, b, c0 + mid):
                        hi = mid
                    else:
                        lo = mid + 1
                cross[a, b] = lo
        new = np.full((G, D), INF)
        for g in range(G):
            for b in range(D):
                best, arg = INF, 0
                for a in range(D):
                    ex = abs(codes[a] - codes[b]) - macs
                    if ex > 0 and over < 0:
                        continue
                    t = cross[a, b]
                    e = cost[g, a] + PA[g, a, t] + (PB[g, b, m] - PB[g, b, t])
                    if ex > 0:
                        e += over * n * ex
                    if e < best:
                        best, arg = e, a
                new[g, b] = best + unary[g, j + 1, b]
                back[g, j + 1, b] = arg
        cost = new
    bg, bc, be = 0, 0, INF
    for g in range(G):
        for c in range(D):
            v = cost[g, c] / wsum + pen[g]
            if v < be:
                be, bg, bc = v, g, c
    idx = np.empty(P, np.int64)
    idx[P - 1] = bc
    for j in range(P - 1, 0, -1):
        idx[j - 1] = back[bg, j, idx[j]]
    return be, idx, bg


def _load_native():
    """dpcore.c compiled for this machine (cached by source and CPU), or None without a C compiler."""
    import ctypes, hashlib, os, platform, subprocess, tempfile
    from pathlib import Path
    if os.environ.get("LD_NATIVE") == "0":
        return None
    src = Path(__file__).with_name("dpcore.c")
    try:
        key = hashlib.md5(src.read_bytes() + (platform.node() + platform.machine()).encode()).hexdigest()[:12]
        lib = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "lockdecoder" / f"dpcore-{key}.so"
        if not lib.exists():
            lib.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=lib.parent)
            os.close(fd)
            subprocess.run([os.environ.get("CC", "cc"), "-O3", "-march=native", "-mprefer-vector-width=512", "-ffp-contract=off",
                            "-fno-math-errno", "-fno-trapping-math", "-shared", "-fPIC", str(src), "-o", tmp, "-lm"],
                           check=True, capture_output=True)
            os.replace(tmp, lib)
        so = ctypes.CDLL(str(lib))
        fn = so.dp_core
    except (OSError, subprocess.CalledProcessError):
        return None
    i, d, p = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    fn.argtypes = [i, i, i, i, p, p, p, p, p, p, p, i, d, d, d, p, p, p, p, d, p]
    fn.restype = d
    fn.batch = so.dp_batch
    fn.batch.argtypes = [i, p, p, p, i, p, p, d, d, i, i, d, d, i, p, p, i, d, d, d, d, i, d, i, i, p, p, p, p, d, p, p]
    fn.batch.restype = None
    return fn


_native = _load_native()


def _dp_native(hc, xt, persp, s_idx, xt_st, roots, codes, macs, flat, slope, sx, A, B, T, pen):
    P = len(xt_st)
    out = np.empty(P + 1, np.int64)
    a = [np.ascontiguousarray(v) for v in (hc, xt, persp, s_idx, xt_st, roots, codes, A, B, T, pen)]
    q = [v.ctypes.data for v in a]
    e = _native(len(hc), P, len(roots), len(A), *q[:7], macs, flat, slope, sx, *q[7:], DP_OVER, out.ctypes.data)
    return e, out[:P], int(out[P])


DP_OVER = 0.003  # fit penalty per depth step beyond the maker's adjacent-cut limit (MACS), which some real keys
# break; negative: never read such codes
DP_W_ROOT = 0.0   # extra weight on columns over a cut's root flat (wear rounds peaks and flanks, not roots)
DP_W_PEAK = 1.0   # weight of columns far from every root (peaks between cuts)


def _weights(f, xt, xs_true):
    if DP_W_ROOT == 0.0 and DP_W_PEAK == 1.0:
        return np.ones(len(xt))
    d = np.min(np.abs(xt[:, None] - xs_true[None, :]), axis=1) - f.flat / 2
    w = np.where(d < 0.02, 1.0 + DP_W_ROOT, 1.0)
    return np.where(d > 0.25 * f.spacing, DP_W_PEAK, w)


def dp_fit(f, h, xtip, sx, dx, k, a=(1.0,), beta=(0.0,), coarse=False):
    """Best codes at one alignment, over every (a, beta) datum pair at once.
    Returns (err, code_idx, a, beta) or None."""
    xs = D._station_x(f, sx, dx, k, xtip)
    if xs.min() < 0.02 or (not np.isnan(xtip) and xs.max() > xtip - 0.05):
        return None
    xs_true = D._station_true(f, sx, dx, k, xtip)
    hi = D._hi(f, xs, sx)
    cols = np.nonzero((XS > 0.03) & (XS < hi) & ~np.isnan(h))[0]
    if len(cols) < 20:
        return None
    if DP_COL_STRIDE > 1:
        cols = cols[cols % DP_COL_STRIDE == 0]
    xm = XS[cols] - D._origin(f, dx)
    denom = sx - k * xm
    ok = denom > 0.1
    cols, xm, denom = cols[ok], xm[ok], denom[ok]
    xt = xm / denom
    persp = 1 + k * xt
    xc = XS[cols]
    s_idx = np.searchsorted(xc, xs, side="left").astype(np.int64)
    A, B, T = np.meshgrid(np.asarray(a, float) * DP_A_CENTER, np.asarray(beta, float),
                          np.asarray(D.TOPS if D.MCAP <= 0 and (DP_TOPS_COARSE or not coarse) else (1.0,), float), indexing="ij")
    A, B, T = A.ravel().copy(), B.ravel().copy(), T.ravel().copy()
    pen = (D.TOP_PRIOR * (T - 1.0) ** 2 + DP_BETA_PRIOR * B ** 2
           + DP_A_PRIOR * ((sx * A if DP_GAMMA_CENTER else A) - (1.0 if DP_GAMMA_CENTER else DP_A_CENTER)) ** 2)
    args = (h[cols].astype(np.float64), xt, persp, s_idx, np.asarray(xs_true, np.float64), f.roots.astype(np.float64),
            f.codes.astype(np.int64), int(f.macs), float(f.flat), float(f.slope), float(sx), A, B, T, pen)
    if _native is not None and D.MCAP <= 0 and DP_W_ROOT == 0.0 and DP_W_PEAK == 1.0:
        e, idx, g = _dp_native(*args)
    else:
        e, idx, g = _dp_core(*args, DP_OVER, _weights(f, xt, np.asarray(xs_true, np.float64)), float(D.MCAP), bool(D.MCAP_MAX))
    return float(e), idx, float(A[g]), float(B[g])


def dp_fits(f, h, xtip, al, a=(1.0,), beta=(0.0,), coarse=False):
    """dp_fit at each alignment (sx, dx, k) of al; the native core takes them in one call."""
    if (_native is None or D.MCAP > 0 or DP_W_ROOT != 0.0 or DP_W_PEAK != 1.0 or DP_GAMMA_CENTER):
        return [dp_fit(f, h, xtip, *p, a, beta, coarse=coarse) for p in al]
    A, B, T = np.meshgrid(np.asarray(a, float) * DP_A_CENTER, np.asarray(beta, float),
                          np.asarray(D.TOPS if DP_TOPS_COARSE or not coarse else (1.0,), float), indexing="ij")
    A, B, T = A.ravel().copy(), B.ravel().copy(), T.ravel().copy()
    pen = D.TOP_PRIOR * (T - 1.0) ** 2 + DP_BETA_PRIOR * B ** 2 + DP_A_PRIOR * (A - DP_A_CENTER) ** 2
    p = np.array(al, float).reshape(-1, 3).T.copy()
    ramp = float(D._xramp)
    mode = 0 if np.isnan(ramp) else 1 if D.RAMP_WINDOW and f.stop == "shoulder" else 2 if D.RAMP_CLIP else 0
    err, out = np.empty(p.shape[1]), np.zeros((p.shape[1], f.pins + 1), np.int64)
    v = [np.ascontiguousarray(x, np.float64) for x in (XS, h, f.roots)] + [np.ascontiguousarray(f.codes, np.int64)]
    q = [x.ctypes.data for x in v]
    _native.batch(p.shape[1], p[0].ctypes.data, p[1].ctypes.data, p[2].ctypes.data, len(XS), q[0], q[1], float(xtip),
                  float(D._xsh), f.stop == "tip", f.pins, float(f.first), float(f.spacing), len(f.roots), q[2], q[3], int(f.macs),
                  float(f.flat), float(f.slope), float(D.HI_FLAT), float(D.HI_PAD), mode, ramp, DP_COL_STRIDE, len(A),
                  A.ctypes.data, B.ctypes.data, T.ctypes.data, pen.ctypes.data, DP_OVER, err.ctypes.data, out.ctypes.data)
    return [None if e != e else (e, o[:-1], float(A[o[-1]]), float(B[o[-1]])) for e, o in zip(err.tolist(), out)]


def deshear(h, s):
    """Remove a horizontal shear x_c = x + s * y from a measured profile (resampled to XS)."""
    if s == 0.0:
        return h
    ok = ~np.isnan(h)
    if ok.sum() < 2:
        return h
    xp = np.maximum.accumulate(XS[ok] - s * h[ok])
    out = np.interp(XS, xp, h[ok])
    out[(XS < xp[0]) | (XS > xp[-1])] = np.nan
    return out


def dp_coarse(f, h, xtip, xsh):
    """Coarse alignment grid only: sorted candidate list (err, sx, dx, k, a, beta, idx, shear)."""
    def grid(lo, hi, st):
        return np.arange(lo, hi + st / 2, st)
    dxg = DP_DX_FAM.get(f.id, DP_DX)
    al = [(sx, dx, k) for k in grid(*(DP_K_TIP if f.stop == "tip" else DP_K)).tolist()
          for sx in grid(DP_SX[0] / DP_A_CENTER, DP_SX[1] / DP_A_CENTER, DP_SX[2]).tolist()
          for dx in grid(xsh + dxg[0], xsh + dxg[1], dxg[2]).tolist()]
    fits = dp_fits(f, h, xtip, al, *(DP_COARSE_AB if DP_COARSE_DATUM else (DP_A, DP_BETA)), coarse=True)
    cands = [(r[0], *p, r[2], r[3], r[1], 0.0) for p, r in zip(al, fits) if r is not None]
    cands.sort(key=lambda c: c[0])
    return cands


def dp_decode(f, h0, xtip0, xsh, coarse=None, topn=None):
    """Grid search over shear and alignment with exact codes at each grid point; returns a result
    dict in the decode.refine_codes format (codes polished with the datum least squares)."""
    def grid(lo, hi, st):
        return np.arange(lo, hi + st / 2, st)

    profiles = {}
    cands = []
    dxg = DP_DX_FAM.get(f.id, DP_DX)
    if coarse is not None and not DP_SHEAR:
        profiles[0.0] = (h0, xtip0)
        cands = list(coarse)
    for sh in ([] if cands else (grid(*DP_SHEAR) if DP_SHEAR else [0.0])):
        sh = round(float(sh), 6)
        h = deshear(h0, sh)
        xtip = D.tip_x(h) if sh else xtip0
        profiles[sh] = (h, xtip)
        for k in grid(*(DP_K_TIP if f.stop == "tip" else DP_K)):
            for sx in grid(DP_SX[0] / DP_A_CENTER, DP_SX[1] / DP_A_CENTER, DP_SX[2]):
                for dx in grid(xsh + dxg[0], xsh + dxg[1], dxg[2]):
                    r = dp_fit(f, h, xtip, sx, dx, k, *(DP_COARSE_AB if DP_COARSE_DATUM else (DP_A, DP_BETA)), coarse=True)
                    if r is not None:
                        cands.append((r[0], sx, dx, k, r[2], r[3], r[1], sh))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    picked = []
    for c in cands:
        if all(abs(c[1] - p[1]) > 0.015 or abs(c[2] - p[2]) > 0.015 or abs(c[3] - p[3]) > 0.015 or c[7] != p[7]
               for p in picked):
            picked.append(c)
        if len(picked) == (topn or DP_TOPN):
            break
    seen = {}  # full-datum fits: best error per distinct code vector (for the alternative margin)

    def note(r, p):
        key = r[1].tobytes()
        if r[0] < seen.get(key, (np.inf,))[0]:
            seen[key] = (r[0], r[1].copy(), p)

    def pattern(cur, h, xtip, sh, step, iters, ab):
        """Move to the best neighbour on a (sx, dx, k) stencil, halving the step when the centre is best."""
        st = list(step)
        for _ in range(iters):
            nb = cur
            al = [(cur[1] + dsx, cur[2] + ddx, cur[3] + dk) for dk in (-st[2], 0.0, st[2]) for dsx in (-st[0], 0.0, st[0])
                  for ddx in (-st[1], 0.0, st[1]) if not dk == dsx == ddx == 0.0]
            for p, r in zip(al, dp_fits(f, h, xtip, al, *ab)):
                if r is not None and ab is not DP_COARSE_AB:
                    note(r, p)
                if r is not None and r[0] < nb[0] - 1e-9:
                    nb = (r[0], *p, r[2], r[3], r[1], sh)
            if nb is cur:
                if st[0] <= step[0] / 4:
                    break
                st = [x / 2 for x in st]
            cur = nb
        return cur

    # Stage 1: pattern search from each coarse minimum over the reduced datum set. Stage 2: from the
    # best point, a short pattern search over the full datum grid.
    ab1 = DP_COARSE_AB if DP_TWO_STAGE else (DP_A, DP_BETA)
    best = None
    for c in picked:
        sx, dx, k, sh = c[1], c[2], c[3], c[7]
        h, xtip = profiles[sh]
        r = dp_fit(f, h, xtip, sx, dx, k, *ab1)
        if r is None:
            continue
        if ab1 is not DP_COARSE_AB:
            note(r, (sx, dx, k))
        cur = pattern((r[0], sx, dx, k, r[2], r[3], r[1], sh), h, xtip, sh, DP_PATTERN, DP_PATTERN_ITERS, ab1)
        if best is None or cur[0] < best[0]:
            best = cur
    if best is not None and DP_TWO_STAGE:
        _, sx, dx, k, _, _, _, sh = best
        h, xtip = profiles[sh]
        r = dp_fit(f, h, xtip, sx, dx, k, DP_A, DP_BETA)
        if r is not None:
            best = pattern((r[0], sx, dx, k, r[2], r[3], r[1], sh), h, xtip, sh, DP_PATTERN2, DP_PATTERN_ITERS, (DP_A, DP_BETA))
    if best is None:
        return None
    e, sx, dx, k, a, beta, idx, sh = best
    h, xtip = profiles[sh]
    start = D._aligned(f, h, xtip, dict(codes=f.codes[idx].tolist()), sx, dx, k)
    if start is None:  # stations fall outside the measured edge: caller falls back (as in dp.ts)
        return None
    out = D.refine_codes(f, h, start, xtip, passes=DP_POLISH_PASSES)
    out["dp_err"] = e
    # How much worse the best different bitting fits at any alignment the search visited: a worn
    # key between two bittings that need slightly different alignments shows a small value here
    # while every single-cut margin at the chosen alignment looks safe.
    alts = [v for k_, v in seen.items() if k_ != idx.tobytes()]
    alt = min(alts, key=lambda v: v[0]) if alts else None
    out["alt_margin"] = float(alt[0] - e) if alt else 1.0
    out["alt_codes"] = f.codes[alt[1]].tolist() if alt else None
    out["shear"] = sh
    # The best codes the search saw and where (rank.py).
    out["seen"] = [(float(v[0]), f.codes[v[1]].tolist(), v[2]) for v in sorted(seen.values(), key=lambda v: v[0])[:24]]
    return out
