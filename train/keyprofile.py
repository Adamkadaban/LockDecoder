"""Profile extraction and spec decoding from the reader's canonical outline mask."""
import numpy as np

from common import CH, CW, PX, X0, Y1


def col_x(u):
    return X0 + (np.asarray(u) + 0.5) / PX


def x_col(x):
    return (np.asarray(x) - X0) * PX - 0.5


def edges(prob, thr=0.5):
    """Per-column top and bottom edge heights (bh) of the blade from a (CH, CW) probability map.

    Returns (top, bottom) arrays with NaN where no blade is present.
    """
    p = np.asarray(prob, np.float32)
    above = p >= thr
    has = above.any(0)
    top = np.full(CW, np.nan, np.float32)
    bot = np.full(CW, np.nan, np.float32)
    first = above.argmax(0)
    last = CH - 1 - above[::-1].argmax(0)
    cols = np.nonzero(has)[0]
    for u in cols:
        v = first[u]
        if v > 0:  # interpolate the crossing between v-1 and v
            a, b = p[v - 1, u], p[v, u]
            v = v - (b - thr) / max(b - a, 1e-6)
        top[u] = Y1 - (v + 0.5) / PX
        w = last[u]
        if w < CH - 1:
            a, b = p[w, u], p[w + 1, u]
            w = w + (a - thr) / max(a - b, 1e-6)
        bot[u] = Y1 - (w + 0.5) / PX
    return top, bot


def blur(prob):
    """How blurred the cuts are to the reader: the height (bh) over which the outline fades from .85 to .15, on average."""
    p = np.asarray(prob, np.float32)
    above = p >= 0.5
    first, rows, x = above.argmax(0), np.arange(CH)[:, None], col_x(np.arange(CW))
    fade = ((p > 0.15) & (p < 0.85) & (rows >= first - 60) & (rows < first + 40)).sum(0)
    cuts = above.any(0) & (x > 0.35) & (x < 2.4)
    return float(fade[cuts].mean() / PX) if cuts.any() else np.nan


def root_heights(top, bot, stations, flat_bh, use_bottom=True):
    """Measured root height (bh, relative to the blade back) at each station x (bh)."""
    out = []
    for s in stations:
        u0 = int(np.floor(x_col(s - max(flat_bh / 2, 0.02))))
        u1 = int(np.ceil(x_col(s + max(flat_bh / 2, 0.02)))) + 1
        u0, u1 = max(u0, 0), min(u1, CW)
        seg = top[u0:u1]
        if u1 <= u0 or np.all(np.isnan(seg)):
            out.append(np.nan)
            continue
        base = np.nanmedian(bot[u0:u1]) if use_bottom else 0.0
        out.append(float(np.nanmedian(seg) - base))
    return np.array(out)
