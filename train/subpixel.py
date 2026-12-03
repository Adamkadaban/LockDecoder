"""Classical sub-pixel refinement of the bitting edge, guided by the learned outline.

For each crop column near the learned top edge, fit a blurred step
    I(v) = a + b * Phi((v - v0) / s)
to the image intensity profile across the edge, and replace the learned edge with v0 where the fit
is confident. Used as a measurement refinement before spec decoding.
"""
import numpy as np
from scipy.special import erf

from common import CH, CW, PX, Y1


def _channel(crop_bgr, mode="blue"):
    c = crop_bgr.astype(np.float32)
    if mode == "blue":
        return c[..., 0]
    if mode == "gray":
        return c.mean(-1)
    if mode == "sat":  # max - min: brass is saturated, paper and grey shadow are not
        return c.max(-1) - c.min(-1)
    raise ValueError(mode)


def refine_top(crop_bgr, top_bh, half=14, mode="blue", min_contrast=12.0, max_shift=6.0, sigma_max=6.0):
    """Return a refined top edge (bh) and a per-column confidence mask."""
    I = _channel(crop_bgr, mode)
    if mode == "blue" or mode == "gray":
        I = -I  # make the key bright and the background dark: step rises downward into the key
    out = np.array(top_bh, dtype=np.float64)
    ok = np.zeros(CW, bool)
    vv = np.arange(-half, half + 1, dtype=np.float64)
    for u in range(CW):
        t = top_bh[u]
        if np.isnan(t):
            continue
        v_ml = (Y1 - t) * PX - 0.5
        vc = int(round(v_ml))
        lo, hi = vc - half, vc + half + 1
        if lo < 0 or hi > CH:
            continue
        col = I[lo:hi, max(u - 1, 0):u + 2].mean(1)  # 3-column average for noise
        a0, b0 = np.median(col[:4]), np.median(col[-4:])
        contrast = b0 - a0
        if contrast < min_contrast:
            continue
        # Midpoint crossing as the initial guess, then Gauss-Newton on (v0, s, a, b).
        mid = (a0 + b0) / 2
        cross = np.nonzero((col[:-1] < mid) & (col[1:] >= mid))[0]
        if not len(cross):
            continue
        j = cross[np.argmin(np.abs(cross - half))]
        v0 = vv[j] + (mid - col[j]) / max(col[j + 1] - col[j], 1e-6)
        p = np.array([v0, 1.5, a0, contrast])
        for _ in range(8):
            z = (vv - p[0]) / p[1]
            ph = 0.5 * (1 + erf(z / np.sqrt(2)))
            g = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
            pred = p[2] + p[3] * ph
            r = col - pred
            J = np.stack([-p[3] * g / p[1], -p[3] * g * z / p[1], np.ones_like(z), ph], 1)
            try:
                step = np.linalg.lstsq(J, r, rcond=None)[0]
            except np.linalg.LinAlgError:
                break
            p += step
            p[1] = np.clip(p[1], 0.3, sigma_max)
        if not (abs(p[0] - v_ml + vc) <= max_shift and 0.3 < p[1] < sigma_max and p[3] > min_contrast):
            continue
        rms = np.sqrt(np.mean(r ** 2))
        if rms > 0.25 * p[3]:
            continue
        v_edge = vc + p[0]
        out[u] = Y1 - (v_edge + 0.5) / PX
        ok[u] = True
    return out, ok
