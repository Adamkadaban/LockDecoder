"""Debug plot for one labelled photo: rectified crop with traced edge, and measured height profile
against the ideal profile of the truth and of the prediction (family given).
usage: python debug_one.py IMAGE.jpg [OUT.png]  (label next to the image)"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa
from pipeline import Pipeline  # noqa

ROOT = Path(__file__).resolve().parent.parent
P = Pipeline()


def truth_profile(fam, codes, fit):
    f = next(x for x in D.FAMILIES if x.id == fam)
    idx = np.array([int(np.argmin(np.abs(f.codes - c))) for c in codes])
    i = np.arange(f.pins)
    xs = D._station_x(f, fit["sx"], fit["dx"], fit["k"], fit["xtip"])
    xs_true = (xs - fit["dx"]) / fit["sx"] if f.stop == "tip" else f.first + i * f.spacing
    return D._ideal(f, np.asarray(xs_true), f.roots[idx], fit["sx"], fit["dx"], fit["k"])


def main(img_path, out_path):
    lab = json.loads(Path(img_path).with_suffix(".json").read_text())
    img = cv2.imread(str(img_path))
    o = P.run(img, family=lab["family"])
    r = o["results"][0]
    h, _ = D.blade_heights(o["top"], o["bot"])
    fig, ax = plt.subplots(2, 1, figsize=(14, 9))
    crop = o["crop"][..., ::-1].copy()
    ax[0].imshow(crop)
    ax[0].contour(o["prob"], [0.5], colors="lime", linewidths=0.6)
    ax[0].set_title(f"{lab['family']} truth {lab['bitting']} pred {r['codes']} tilt {lab['view_tilt']:.1f} ppb {o['px_per_bh']:.0f}")
    ax[1].plot(D.XS, h, "k", lw=1, label="measured h")
    ax[1].plot(D.XS, r["beta"] + r["gamma"] * truth_profile(lab["family"], r["codes"], r), "r", lw=1, label=f"pred fit b={r['beta']:.3f} g={r['gamma']:.3f}")
    tp = truth_profile(lab["family"], lab["bitting"], r)
    ax[1].plot(D.XS, tp, "b--", lw=1, label="truth (b=0,g=1)")
    for x in r["stations"]:
        ax[1].axvline(x, color="gray", lw=0.5)
    ax[1].set_xlim(-0.3, 3.6)
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=80)
    print(r["family"], r["codes"], "err", round(r["err"], 4), "beta", round(r["beta"], 3), "gamma", round(r["gamma"], 3),
          "sx", round(r["sx"], 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "debug.png")
