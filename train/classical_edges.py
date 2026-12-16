"""Classical (non-learned) blade edges in the pipeline's straightened crop, for comparison with the
reader. The crop transform (from the learned locator and the reader's straightening) is taken from an
existing cache; only the edge tracing is replaced. Writes caches in the same format, so
bench_decoder.py decodes them unchanged.

usage: python classical_edges.py METHOD SRC_CACHE OUT_CACHE [--truth RENDER_DIR]
METHOD: grad (strongest vertical gradient, smoothed by dynamic programming), canny (first Canny edge
from above), grabcut (colour segmentation seeded with the expected blade box).
With --truth, also prints the mean top-edge error against the render's true outline for both the
classical edge and the cached reader edge.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from common import CH, CW, PX, X0, Y1, outline_mask, warp_crop  # noqa: E402
from keyprofile import edges  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
XS = X0 + (np.arange(CW) + 0.5) / PX


def row(y):
    return (Y1 - y) * PX - 0.5


def to_bh(v):
    return Y1 - (v + 0.5) / PX


def load_image(set_name, stem):
    if set_name == "keynet":
        return cv2.imread(str(ROOT / f"data/keynet/png/{stem}.png"))
    if set_name in ("realdev", "realtest"):
        d = ROOT / "data/real_web" / ("dev_links" if set_name == "realdev" else "test_links")
        f = next(p for p in d.iterdir() if p.stem == stem)
        return cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(f)).convert("RGB")), cv2.COLOR_RGB2BGR)
    if set_name == "bsides":
        src = sorted((ROOT / "data/photos").glob("bsides_*.jpg"))[0]  # personal photo, not in the repository
        full = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(src)).convert("RGB")), cv2.COLOR_RGB2BGR)
        sz = int(stem.split("_")[1])
        return full if sz == 8160 else cv2.resize(full, None, fx=sz / 8160, fy=sz / 8160, interpolation=cv2.INTER_AREA)
    d = {"devtilt": "dev_tilt", "dev18": "dev18", "devhand": "dev_hand"}[set_name]
    return cv2.imread(str(ROOT / f"data/synth/{d}/{stem}.jpg"))


def seam(cost, lam):
    """Minimum-cost path through cost (rows x cols), one row per column, moving at most one row per column
    with a penalty lam per row moved."""
    R, C = cost.shape
    acc = cost[:, 0].copy()
    back = np.zeros((R, C), np.int32)
    idx = np.arange(R)
    for c in range(1, C):
        cand = np.stack([acc, np.r_[np.inf, acc[:-1]] + lam, np.r_[acc[1:], np.inf] + lam])
        k = cand.argmin(0)
        back[:, c] = idx - np.array([0, 1, -1])[k]
        acc = cand[k, idx] + cost[:, c]
    path = np.zeros(C, np.int32)
    path[-1] = int(acc.argmin())
    for c in range(C - 1, 0, -1):
        path[c - 1] = back[path[c], c]
    return path


def blade_columns(strength):
    """Columns from the shoulder to the tip: where the edge strength stays above a fraction of its
    level along the blade's first half."""
    u0 = int(round((0 - X0) * PX))
    ref = np.median(strength[u0:u0 + int(1.5 * PX)])
    good = strength > 0.3 * ref
    end = u0
    run = 0
    for u in range(u0, CW):
        if good[u]:
            end, run = u, 0
        else:
            run += 1
            if run > 12:
                break
    return u0, end


def grad_edges(crop, canny=False):
    g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    t0, t1 = int(row(1.25)), int(row(0.25))   # band for the bitting edge
    b0, b1 = int(row(0.2)), int(row(-0.2))     # band for the blade back
    top = np.full(CW, np.nan, np.float32)
    bot = np.full(CW, np.nan, np.float32)
    if canny:
        e = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 40, 120) > 0
        band = e[t0:t1]
        has = band.any(0)
        tv = band.argmax(0) + t0
        bb = e[b0:b1]
        bv = b1 - 1 - bb[::-1].argmax(0)
        strength = has.astype(np.float32) * (bb.any(0))
    else:
        tv = seam(-gy[t0:t1] / (gy[t0:t1].max() + 1e-6), 0.05) + t0
        bv = seam(-gy[b0:b1] / (gy[b0:b1].max() + 1e-6), 0.05) + b0
        strength = np.minimum(gy[tv, np.arange(CW)], gy[bv, np.arange(CW)])
    u0, u1 = blade_columns(strength)
    cols = np.arange(u0, u1 + 1)
    top[cols] = to_bh(tv[cols].astype(np.float32))
    bot[cols] = to_bh(bv[cols].astype(np.float32))
    return top, bot


def grabcut_edges(crop):
    mask = np.full((CH, CW), cv2.GC_BGD, np.uint8)
    u0 = int(round((0 - X0) * PX))
    v_top, v_bot = int(row(1.15)), int(row(-0.1))
    mask[v_top:v_bot, u0:] = cv2.GC_PR_FGD
    mask[int(row(0.85)):int(row(0.15)), u0 + 5:u0 + int(1.2 * PX)] = cv2.GC_FGD  # uncut blade near the shoulder
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(crop, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.float32)
    fg[:, :u0] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return edges(fg)


def refine_to_gradient(crop, top, bot, win=4):
    """Move each traced edge to the strongest vertical gradient within win rows, with a parabolic
    sub-pixel peak."""
    g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    out = []
    for e in (top, bot):
        e = e.copy()
        for u in np.nonzero(np.isfinite(e))[0]:
            v0 = int(round(row(e[u])))
            lo, hi = max(v0 - win, 1), min(v0 + win, CH - 2)
            if hi <= lo:
                continue
            v = lo + int(np.argmax(gy[lo:hi + 1, u]))
            a_, b_, c_ = gy[v - 1, u], gy[v, u], gy[v + 1, u]
            den = a_ - 2 * b_ + c_
            dv = 0.5 * (a_ - c_) / den if den < 0 else 0.0
            e[u] = to_bh(v + dv)
        out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["grad", "canny", "grabcut", "grabcut_snap"])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--truth", default="", help="render directory with labels, for top-edge error")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_name = src.name
    errs = {"classical": [], "reader": []}
    for f in sorted(src.glob("*.npz")):
        d = dict(np.load(f, allow_pickle=True))
        img = load_image(set_name, f.stem)
        if img is None or not np.isfinite(d["top"]).any():  # not located: nothing to trace
            np.savez_compressed(out / f.name, **d)
            continue
        target = float(d["target"]) if float(d["target"]) else None
        crop = warp_crop(img, d["M"], target=target)
        if a.method.startswith("grabcut"):
            top, bot = grabcut_edges(crop)
            if a.method == "grabcut_snap":
                top, bot = refine_to_gradient(crop, top, bot)
        else:
            top, bot = grad_edges(crop, canny=a.method == "canny")
        if a.truth:
            lab = json.loads((Path(a.truth) / f"{f.stem}.json").read_text())
            tt, _ = edges(outline_mask(lab["outline"], lab["H_vis"], d["M"]))
            m = (XS > 0.05) & np.isfinite(tt)
            tip = XS[m].max() if m.any() else 0
            m &= XS < tip - 0.15
            for k, t in (("classical", top), ("reader", d["top"])):
                ok = np.isfinite(t[m])
                errs[k].append((float(np.median(np.abs(t[m][ok] - tt[m][ok])) * PX) if ok.any() else np.nan, 1 - ok.mean()))
        d["top"], d["bot"] = top, bot
        d["far_offset"] = np.nan  # no far-face outline without the reader
        np.savez_compressed(out / f.name, **d)
    if a.truth:
        for k, v in errs.items():
            v = np.array(v)
            e, miss = v[:, 0], v[:, 1]
            print(f"{k:9s} top edge: per-photo median error {np.nanmedian(e):.2f} crop px (photos under 1 px "
                  f"{np.mean(e < 1):.0%}, under 3 px {np.mean(e < 3):.0%}); blade columns missed {miss.mean():.1%}")


if __name__ == "__main__":
    main()
