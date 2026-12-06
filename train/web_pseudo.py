"""Self-training labels from unlabelled real photos, kept only where a stamped code agrees with the edge.

Stamped codes read on the head and accepted by the same rule as the browser (the code fits the traced
edge within STAMP_TOL of that type's best decode, and the type fits within STAMP_FAMILY_GAP of the best
type) were right 145 of 146 times on KeyNet, so they serve as labels for photos nobody labelled.

usage (from train/):
  python web_pseudo.py cache PHOTO_DIR WORK          # shipped pipeline: WORK/edges/*.npz, WORK/heads/*.png
  ../runs/ocr_env/.venv/bin/python stamp_ocr.py WORK/heads WORK/ocr.json
  python web_pseudo.py select WORK                   # WORK/labels.json: stamp-verified type and bitting
  python web_pseudo.py labels PHOTO_DIR WORK LOC_OUT READER_OUT [--first-id N]
    LOC_OUT: locator labels (image + JSON, as pseudo_locator.py); READER_OUT: reader crops and masks
    (as pseudo_keynet.py), for photos the pipeline decodes exactly with the stamp's type given.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
import pipeline as PL  # noqa: E402
from common import CH, CW, LANDMARKS, PX, Y1  # noqa: E402
from equivalence import physically_equivalent  # noqa: E402
from keyprofile import edges  # noqa: E402
from stamp_check import stamp_choice  # noqa: E402
from stamp_data import head_crop  # noqa: E402

STAMP_TOL = 0.003         # web/src/lib/decode.ts STAMP_TOL
STAMP_FAMILY_GAP = 0.01   # web/src/lib/client.ts
STAMP_WINDOW = 0.02
MIN_CONF = 0.8
EXTS = (".jpg", ".jpeg", ".png", ".webp")


def load(path):
    return cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB")), cv2.COLOR_RGB2BGR)


def photos(d):
    return sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in EXTS)


def cache(a):
    PL.CACHE_ONLY = True
    P = PL.Pipeline()
    (a.work / "edges").mkdir(parents=True, exist_ok=True)
    (a.work / "heads").mkdir(parents=True, exist_ok=True)
    n = 0
    for p in photos(a.photo_dir):
        stem = p.relative_to(a.photo_dir).with_suffix("").as_posix().replace("/", "__")
        if (a.work / "edges" / f"{stem}.npz").exists():
            continue
        try:
            img = load(p)
        except Exception:
            continue
        o = P.run(img)
        if not np.isfinite(o["top"]).any():
            continue
        np.savez_compressed(a.work / "edges" / f"{stem}.npz", top=o["top"], bot=o["bot"], M=o["M"],
                            px_per_bh=o.get("px_per_bh") or 0,
                            far_offset=np.nan if o.get("far_offset") is None else o["far_offset"],
                            landmarks=np.asarray(o["landmarks"]))
        cv2.imwrite(str(a.work / "heads" / f"{stem}.png"), head_crop(img, o["M"]))
        n += 1
    print("cached", n)


def select(a):
    ocr = json.loads((a.work / "ocr.json").read_text())
    pins = {f.id: f.pins for f in D.FAMILIES}
    fams = {f.id: f for f in D.FAMILIES}
    out = {}
    for npz in sorted((a.work / "edges").glob("*.npz")):
        cands = [(s, c) for s, c in ocr.get(npz.stem, []) if c >= MIN_CONF]
        if not cands:
            continue
        d = np.load(npz)
        top, bot = d["top"].astype(float), d["bot"].astype(float)
        ppb = float(d["px_per_bh"]) or None
        off = float(d["far_offset"])
        off = off if np.isfinite(off) else None
        rows = D.decode(top, bot, None, px_per_bh=ppb, far_offset=off)
        if not rows:
            continue
        lens = {len(s) for s, _ in cands}
        check = [rows[0]] + [r for r in rows[1:] if r["score"] <= rows[0]["score"] + STAMP_WINDOW
                             and pins[r["family"]] in lens][:8]
        h, _ = D.blade_heights(top, bot)
        fits = []
        for r in check:
            best = D.decode(top, bot, fixed=r["family"], px_per_bh=ppb, far_offset=off)
            if not best:
                continue
            best = best[0]
            codes = stamp_choice(fams[r["family"]], h, D.tip_x(h), best, cands, STAMP_TOL)
            if codes is not None and best["score"] <= rows[0]["score"] + STAMP_FAMILY_GAP:
                fits.append((r["family"], codes))
        # A training label needs the type as well as the code: a stamp that fits several types is kept
        # only when they all cut the same physical key (LW4 and SC1), not when they differ (SC1, AM5).
        if fits and all(physically_equivalent(fits[0][0], fits[0][1], fm, c) for fm, c in fits[1:]):
            out[npz.stem] = dict(family=fits[0][0], bitting=fits[0][1], best_family=rows[0]["family"],
                                 stamp=[s for s, _ in cands])
    (a.work / "labels.json").write_text(json.dumps(out, indent=1))
    print(f"stamp-verified {len(out)} of {len(list((a.work / 'edges').glob('*.npz')))} photos")


def fit(f, top, bitting):
    """pseudo_keynet.fit for any shoulder-stop type: the exact spec outline of the known bitting."""
    idx = np.array([list(f.codes).index(c) for c in bitting])
    roots = f.roots[idx]
    xs_true = f.first + np.arange(f.pins) * f.spacing
    best = None
    valid = ~np.isnan(top)
    for k in np.arange(-0.04, 0.041, 0.02):
        for sx in np.arange(0.88, 1.121, 0.01):
            for dx in np.arange(-0.15, 0.151, 0.01):
                ideal = D._ideal(f, xs_true, roots, sx, dx, k)
                last = sx * xs_true[-1] / (1 + k * xs_true[-1]) + dx
                cols = valid & (D.XS > dx + 0.08) & (D.XS < last + 0.3 * sx * f.spacing) & ~np.isnan(ideal)
                if cols.sum() < 200:
                    continue
                A = np.c_[D.XS[cols], np.ones(cols.sum()), ideal[cols]]
                sol, *_ = np.linalg.lstsq(A, top[cols], rcond=None)
                resid = np.abs(A @ sol - top[cols])
                err = np.median(resid)
                if best is None or err < best[0]:
                    best = (err, sx, dx, k, sol, np.percentile(resid, 95))
    return best


def labels(a):
    PL.CACHE_ONLY = True
    P = PL.Pipeline()
    lab = json.loads((a.work / "labels.json").read_text())
    fams = {f.id: f for f in D.FAMILIES}
    by_stem = {p.relative_to(a.photo_dir).with_suffix("").as_posix().replace("/", "__"): p for p in photos(a.photo_dir)}
    a.loc_out.mkdir(parents=True, exist_ok=True)
    a.reader_out.mkdir(parents=True, exist_ok=True)
    n_loc = n_rd = 0
    for i, (stem, l) in enumerate(sorted(lab.items())):
        f = fams[l["family"]]
        img = load(by_stem[stem])
        o = P.run(img)
        given = D.decode(o["top"], o["bot"], fixed=f.id, px_per_bh=o.get("px_per_bh"), far_offset=o.get("far_offset"))
        if not given or given[0]["codes"] != l["bitting"]:
            continue  # the landmarks and crop are only trusted when they read the stamped code
        idx = a.first_id + i
        cv2.imwrite(str(a.loc_out / f"{idx}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lm = {k: [float(v) for v in p] for k, p in zip(LANDMARKS, np.asarray(o["landmarks"])[:4])}
        (a.loc_out / f"{idx}.json").write_text(json.dumps(dict(landmarks=lm, H_vis=np.eye(3).tolist(), family=f.id,
                                                              bitting=l["bitting"], source=f"web {stem}")))
        n_loc += 1
        if f.stop != "shoulder":
            continue
        top, _ = edges(o["prob"])
        b = fit(f, top, l["bitting"])
        if b is None:
            continue
        err, sx, dx, k, (sa, sb, H0), p95 = b
        if err > 0.012 or p95 > 0.05 or not (0.85 < H0 < 1.15):
            continue
        cidx = np.array([list(f.codes).index(c) for c in l["bitting"]])
        xs_true = f.first + np.arange(f.pins) * f.spacing
        ideal = D._ideal(f, xs_true, f.roots[cidx], sx, dx, k)
        ytop, ybot = sa * D.XS + sb + H0 * ideal, sa * D.XS + sb
        vtop, vbot = (Y1 - ytop) * PX - 0.5, (Y1 - ybot) * PX - 0.5
        vv = np.arange(CH)[:, None]
        mask = np.clip(np.minimum(vv - vtop[None, :] + 0.5, vbot[None, :] - vv + 0.5), 0, 1).astype(np.float32)
        weight = np.zeros_like(mask)
        last = sx * xs_true[-1] / (1 + k * xs_true[-1]) + dx
        tip_true = xs_true[-1] + f.tail
        tip_x = sx * tip_true / (1 + k * tip_true) + dx
        colmask = (D.XS > dx + 0.05) & (D.XS < last + 0.3 * sx * f.spacing)
        bgmask = D.XS > tip_x + 0.08
        mask[:, bgmask] = 0.0
        weight[:, colmask | bgmask] = 1.0
        cv2.imwrite(str(a.reader_out / f"web_{idx}_crop.png"), o["crop"])
        np.savez_compressed(a.reader_out / f"web_{idx}.npz", mask=mask, weight=weight)
        n_rd += 1
    print(f"locator labels {n_loc}, reader labels {n_rd} of {len(lab)} stamp-verified photos")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache"); c.add_argument("photo_dir", type=Path); c.add_argument("work", type=Path)
    s = sub.add_parser("select"); s.add_argument("work", type=Path)
    lb = sub.add_parser("labels"); lb.add_argument("photo_dir", type=Path); lb.add_argument("work", type=Path)
    lb.add_argument("loc_out", type=Path); lb.add_argument("reader_out", type=Path)
    lb.add_argument("--first-id", type=int, default=12100000)
    a = ap.parse_args()
    dict(cache=cache, select=select, labels=labels)[a.cmd](a)


if __name__ == "__main__":
    main()
