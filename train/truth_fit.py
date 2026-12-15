"""Why does a labelled real photo fail? Re-runs the pipeline and, with the key type given, compares
the true bitting's best fit against the decoded one on the traced edge.

- truth fits better than the decode: a search or scoring problem in the decoder;
- truth fits worse: the traced edge is wrong (reader or crop), or the spec does not match the key.

usage: python truth_fit.py PHOTO_DIR OUT_DIR   (photos named FAMILY_BITTING_x.jpg, as eval_photos.py)
Writes OUT_DIR/<photo>.png (crop, traced edge, both fits) and prints one line per photo.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
from common import PX, X0, Y1  # noqa: E402
from eval_photos import parse  # noqa: E402
from pipeline import Pipeline  # noqa: E402


def fit_codes(f, h, xtip, codes, sxs, dxs, ks):
    """Lowest refine_codes error for a fixed bitting over an alignment grid, then a local search."""
    best = None
    for k in ks:
        for sx in sxs:
            for dx in dxs:
                start = D._aligned(f, h, xtip, dict(codes=list(codes)), sx, dx, k)
                if start is None:
                    continue
                r = D.refine_codes(f, h, start, xtip, passes=0, margins=False)
                if best is None or r["err"] < best["err"]:
                    best = r
    if best is None:
        return None
    step = [0.005, 0.005, 0.005]
    for _ in range(20):
        moved = False
        for dsx, ddx, dk in [(s, 0, 0) for s in (-step[0], step[0])] + [(0, s, 0) for s in (-step[1], step[1])] + \
                [(0, 0, s) for s in (-step[2], step[2])]:
            start = D._aligned(f, h, xtip, dict(codes=list(codes)), best["sx"] + dsx, best["dx"] + ddx, best["k"] + dk)
            if start is None:
                continue
            r = D.refine_codes(f, h, start, xtip, passes=0, margins=False)
            if r["err"] < best["err"] - 1e-7:
                best, moved = r, True
        if not moved:
            step = [s / 2 for s in step]
            if step[0] < 0.001:
                break
    return best


def ideal_of(f, r):
    idx = np.array([int(np.argmin(np.abs(f.codes - c))) for c in r["codes"]])
    xs_true = D._station_true(f, r["sx"], r["dx"], r["k"], r["xtip"] if "xtip" in r else np.nan)
    return r["beta"] + r["gamma"] * D._ideal(f, np.asarray(xs_true), f.roots[idx], r["sx"], r["dx"], r["k"])


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    P = Pipeline()
    for p in sorted(src.iterdir()):
        lab = parse(p.name)
        if lab is None or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        fam, truth = lab
        f = next(x for x in D.FAMILIES if x.id == fam)
        img = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGB")), cv2.COLOR_RGB2BGR)
        o = P.run(img)
        if not o["results"]:
            print(f"{p.stem:42s} not located")
            continue
        ppb, off = o.get("px_per_bh"), o.get("far_offset")
        auto = o["results"][0]
        given = D.decode(o["top"], o["bot"], fixed=fam, px_per_bh=ppb, far_offset=off)
        if not given:
            print(f"{p.stem:42s} no fit for {fam}")
            continue
        given = given[0]
        h, xsh = D.blade_heights(o["top"], o["bot"])
        xtip = D.tip_x(h)
        tf = fit_codes(f, h, xtip, truth, np.arange(0.88, 1.125, 0.01), np.arange(xsh - 0.08, xsh + 0.085, 0.02),
                       np.arange(-0.04, 0.045, 0.02) if f.stop == "shoulder" else np.arange(-0.04, 0.045, 0.01))
        pf = fit_codes(f, h, xtip, given["codes"], [given["sx"]], [given["dx"]], [given["k"]])
        verdict = ("OK" if given["codes"] == truth else
                   "no truth fit" if tf is None else
                   "SEARCH (truth fits better)" if tf["err"] < pf["err"] - 1e-4 else "TRACE/SPEC (truth fits worse)")
        print(f"{p.stem:42s} {fam:5s} auto {auto['family']:5s} given {''.join(map(str, given['codes'])):8s} truth "
              f"{''.join(map(str, truth)):8s} err pred {pf['err']:.4f} truth {tf['err'] if tf else np.nan:.4f} "
              f"sx {given['sx']:.3f}/{tf['sx'] if tf else np.nan:.3f} ppb {ppb:.0f} tilt {np.nan if off is None else off:.3f}  {verdict}",
              flush=True)
        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 3])
        ax_img, ax_crop, ax_prof = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        # The photo with the four landmarks (shoulder at the cut edge, shoulder at the back, back at the
        # tip, tip): a misplaced landmark gives a wrong crop before any decoding.
        ax_img.imshow(img[..., ::-1])
        for pt, c, name in zip(o["landmarks"], ("red", "lime", "blue", "yellow"), ("sh cut", "sh back", "back tip", "tip")):
            ax_img.plot(pt[0], pt[1], "o", color=c, ms=5, mec="k", label=name)
        ax_img.legend(loc="lower left", fontsize=7)
        ax_img.axis("off")
        # The crop as the cut gauge shows it, with the decoded and the labelled bitting drawn at their
        # spec over the photo, mapped back from blade heights through the fitted back line.
        crop = o["crop"][..., ::-1].copy()
        ax_crop.imshow(crop)
        ax_crop.contour(o["prob"], [0.5], colors="lime", linewidths=0.6)
        (a_, b_), H0 = D.blade_frame(o["top"], o["bot"])[2:4]
        row = lambda hn: (Y1 - (a_ * D.XS + b_ + hn * H0)) * PX - 0.5
        ax_prof.plot(D.XS, h, "k", lw=1, label="traced edge")
        for r, c, name in ((pf, "r", "decoded"), (tf, "b", "label")):
            if r is None:
                continue
            r = dict(r, xtip=xtip)
            ideal = ideal_of(f, r)
            ax_crop.plot(np.arange(len(D.XS)), row(ideal), c, lw=1.2, ls="-" if c == "r" else "--")
            ax_prof.plot(D.XS, ideal, c, lw=1, ls="-" if c == "r" else "--",
                         label=f"{name} {r['codes']} err {r['err']:.4f} sx {r['sx']:.3f}")
            for x in r["stations"]:
                ax_prof.axvline(x, color=c, lw=0.4, alpha=0.6)
                ax_crop.axvline((x - X0) * PX, color=c, lw=0.4, alpha=0.5)
        ax_crop.set_title(f"{p.stem}: auto {auto['family']} {auto['codes']}  given {given['codes']}  label {truth}  ({verdict})",
                          fontsize=9)
        ax_crop.axis("off")
        ax_prof.set_xlim(-0.3, 3.9)
        ax_prof.set_ylim(0.0, 1.4)
        ax_prof.legend(loc="lower left", fontsize=8)
        ax_prof.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"{p.stem}.png", dpi=65)
        plt.close(fig)


if __name__ == "__main__":
    main()
