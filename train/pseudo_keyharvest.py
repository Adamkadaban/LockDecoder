"""Pseudo-label the keyharvest real photos (manifest.jsonl) for reader and locator fine-tuning.

For each photo the pipeline gives a rectified crop and the traced top edge. The key type's spec is
fitted to the traced edge with the published bitting fixed (a, b, H0, sx, dx, k over a grid, as in
pseudo_keynet.py). Photos whose bitting does not fit their own traced edge are rejected. This is a
check that the model's trace agrees with the label, not a verification of the label; the label
review is recorded in the manifest (`review`, `use`; data/keyharvest/README.md). Kept photos give

- reader: canonical crop + outline mask + per-pixel weight (RealPseudoDataset format),
- locator: the photo with landmarks projected from the fit (render label format).

Only records with `use` "train" get training labels; "exclude" records are skipped. The split keeps
together every record that shares a source (video or post), key ID, stated key (type and bitting)
or photo hash, so no source spans two splits. Locator labels are written for the train and val
splits only, with file numbers that `common.list_samples` assigns to the same split. usage:

    python pseudo_keyharvest.py MANIFEST IMAGE_DIR OUT_DIR [--only train,val] [--eval-dirs]
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as PL  # noqa: E402

PL.CACHE_ONLY = True  # crop and traced edge only; decoding is not needed
from pipeline import Pipeline  # noqa: E402
import decode as D  # noqa: E402
from common import CH, CW, PX, X0, Y1  # noqa: E402
from keyprofile import edges  # noqa: E402

FAM = {f.id: f for f in D.FAMILIES}
XS = D.XS
MAX_ERR = 0.012   # median residual of the best fit, bh
MAX_P95 = 0.05    # 95th percentile residual, bh
FIRST_ID = 20000000  # locator file numbers, clear of renders (13m) and KeyNet (12m)


def is_val(idx):
    """common.list_samples' split rule."""
    return (idx * 2654435761 % 1000) < 30


def split_groups(rows):
    """Assign each row to train, val or test. Rows sharing a source, key ID, stated key or photo
    hash stay together."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    def key(r):
        return "k:" + r["family"] + ":" + "".join(map(str, r["bitting"]))

    for r in rows:
        union(key(r), "p:" + r["phash"])
        union(key(r), "id:" + r["key_id"])
        if r.get("source"):
            union(key(r), "s:" + r["source"])
    for r in rows:
        h = int(hashlib.sha1(find(key(r)).encode()).hexdigest(), 16) % 10
        r["split"] = "train" if h < 6 else "val" if h < 8 else "test"
    return rows


def fit_profile(f, top, truth, xtip):
    """Lowest-residual spec fit with the bitting fixed: top(x) = a*x + b + H0*ideal(x)."""
    idx = np.array([int(np.argmin(np.abs(f.codes - c))) for c in truth])
    roots = f.roots[idx]
    xs_true = f.first + np.arange(f.pins) * f.spacing
    valid = ~np.isnan(top)
    best = None
    for k in np.arange(-0.04, 0.041, 0.02):
        for sx in np.arange(0.88, 1.121, 0.01):
            for dx in np.arange(-0.15, 0.151, 0.01):
                ideal = D._ideal(f, xs_true, roots, sx, dx, k)
                last = sx * xs_true[-1] / (1 + k * xs_true[-1]) + dx
                cols = valid & (XS > dx + 0.08) & (XS < last + 0.3 * sx * f.spacing) & np.isfinite(ideal)
                if cols.sum() < 200:
                    continue
                A = np.c_[XS[cols], np.ones(cols.sum()), ideal[cols]]
                sol, *_ = np.linalg.lstsq(A, top[cols], rcond=None)
                resid = np.abs(A @ sol - top[cols])
                err = float(np.median(resid))
                if best is None or err < best["err"]:
                    resid_cols = np.full(CW, np.nan)
                    resid_cols[cols] = resid
                    best = dict(err=err, p95=float(np.percentile(resid, 95)), sx=float(sx), dx=float(dx),
                                k=float(k), a=float(sol[0]), b=float(sol[1]), H0=float(sol[2]), xs_true=xs_true,
                                roots=roots, resid_cols=resid_cols, n_cols=int(cols.sum()))
    return best


def tip_position(f, fit, xtip):
    """Tip x in the crop frame: the traced tip when present, else the fitted nominal tip."""
    if np.isfinite(xtip):
        return float(xtip)
    tip_true = fit["xs_true"][-1] + f.tail
    return fit["sx"] * tip_true / (1 + fit["k"] * tip_true) + fit["dx"]


def bh_to_image(M, x, y):
    """Crop blade-frame coordinates (bh) to image pixels (M maps crop pixels to the image)."""
    u = np.atleast_1d((np.asarray(x) - X0) * PX - 0.5)
    v = np.atleast_1d((Y1 - np.asarray(y)) * PX - 0.5)
    return M[:, :2] @ np.stack([u, v]) + M[:, 2:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("images", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", default="", help="comma-separated splits to label (default: all)")
    ap.add_argument("--col-tol", type=float, default=0.0,
                    help="if > 0: allow a localized trace defect (occlusion): accept when this fraction of "
                         "cut columns fits within the tolerance and weight only those columns")
    ap.add_argument("--locator", default=None)
    ap.add_argument("--reader", default=None)
    ap.add_argument("--eval-dirs", action="store_true",
                    help="also write eval_train/, eval_val/ and eval_test/: links to every non-excluded photo "
                         "of each split, for eval_photos.py")
    a = ap.parse_args()
    rows = split_groups([json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()])
    print("split", dict(Counter(r["split"] for r in rows)), flush=True)
    if a.eval_dirs:
        for s in ("train", "val", "test"):
            d = a.out / f"eval_{s}"
            d.mkdir(parents=True, exist_ok=True)
            for r in rows:
                link = d / Path(r["image"]).name
                if r["split"] == s and r.get("use") != "exclude" and not link.exists():
                    link.symlink_to((a.images / Path(r["image"]).name).resolve())
    want = set(a.only.split(",")) if a.only else {"train", "val", "test"}
    for d in ("reader_train", "reader_val", "reader_test"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    (a.out / "loc").mkdir(parents=True, exist_ok=True)
    P = Pipeline(a.locator, a.reader)
    log = open(a.out / "rows.jsonl", "a")
    nid = FIRST_ID
    kept = Counter()
    for r in rows:
        split = r["split"]
        if split not in want:
            continue
        if r.get("use", "train") != "train":  # excluded or evaluation-only records get no training labels
            log.write(json.dumps(dict(image=r["image"], split=split, status="skip-use-" + r["use"])) + "\n")
            continue
        f = FAM.get(r["family"])
        stem = Path(r["image"]).stem
        if f is None or f.stop == "tip":  # the pseudo fit anchors stations at the shoulder
            log.write(json.dumps(dict(image=r["image"], split=split, status="skip-family")) + "\n")
            continue
        img = cv2.imread(str(a.images / Path(r["image"]).name), cv2.IMREAD_COLOR)
        if img is None:
            log.write(json.dumps(dict(image=r["image"], split=split, status="missing")) + "\n")
            continue
        o = P.run(img)
        top, bot = o["top"], o["bot"]
        if np.isfinite(top).sum() < 300:
            log.write(json.dumps(dict(image=r["image"], split=split, status="no-trace")) + "\n")
            continue
        h, _ = D.blade_heights(top, bot)
        xtip = D.tip_x(h)
        fit = fit_profile(f, top, r["bitting"], xtip)
        row = dict(image=r["image"], split=split, status="reject")
        if fit is not None:
            row.update({k: round(v, 4) for k, v in fit.items() if k in ("err", "p95", "sx", "dx", "k", "a", "b", "H0")})
        h0lo, h0hi = (0.8, 1.2) if a.col_tol > 0 else (0.85, 1.15)
        ok = fit is not None and fit["err"] <= MAX_ERR and 0.0 < fit["H0"] and h0lo < fit["H0"] < h0hi
        good_cols = None
        if ok and a.col_tol > 0:
            rc = fit["resid_cols"]
            cut_cols = (XS > fit["dx"] + 0.08) & (XS < fit["sx"] * fit["xs_true"][-1] / (1 + fit["k"] * fit["xs_true"][-1]) + fit["dx"] + 0.3 * fit["sx"] * f.spacing)
            measured = cut_cols & np.isfinite(rc)
            good_cols = ~(rc >= a.col_tol)
            frac = float((good_cols & measured).sum() / max(measured.sum(), 1))
            ok = frac >= 0.7 and (measured & ~good_cols).sum() < 0.5 * measured.sum()
            row["good_frac"] = round(frac, 3)
        elif ok:
            ok = fit["p95"] <= MAX_P95
        xt = tip_position(f, fit, xtip) if fit is not None else np.nan
        if ok:
            last = fit["sx"] * fit["xs_true"][-1] / (1 + fit["k"] * fit["xs_true"][-1]) + fit["dx"]
            tip_x = fit["sx"] * (fit["xs_true"][-1] + f.tail) / (1 + fit["k"] * (fit["xs_true"][-1] + f.tail)) + fit["dx"]
            ok = last > fit["dx"] + 0.8 and np.isfinite(xt) and xt > fit["dx"] + 1.2
            if not ok:
                row["status"] = "reject-short-blade"
        if not ok:
            log.write(json.dumps(row) + "\n")
            continue
        ideal = D._ideal(f, fit["xs_true"], fit["roots"], fit["sx"], fit["dx"], fit["k"])
        ytop = fit["a"] * XS + fit["b"] + fit["H0"] * ideal
        ybot = fit["a"] * XS + fit["b"]
        vtop = (Y1 - ytop) * PX - 0.5
        vbot = (Y1 - ybot) * PX - 0.5
        vv = np.arange(CH)[:, None]
        mask = np.clip(np.minimum(vv - vtop[None, :] + 0.5, vbot[None, :] - vv + 0.5), 0, 1)
        bad = ~np.isfinite(vtop) | ~np.isfinite(vbot)
        mask[:, bad] = 0
        mask = mask.astype(np.float32)
        weight = np.zeros_like(mask)
        colmask = (XS > fit["dx"] + 0.05) & (XS < last + 0.3 * fit["sx"] * f.spacing)
        if good_cols is not None:  # supervise only the columns that fit the label
            colmask &= good_cols
        bgmask = XS > tip_x + 0.08
        mask[:, bgmask] = 0.0
        weight[:, colmask | bgmask] = 1.0
        if (weight > 0).sum() < 1000:
            row["status"] = "reject-weight"
            log.write(json.dumps(row) + "\n")
            continue
        # Locator label: landmarks projected from the fit; the crop affine maps them back to the image.
        M = o["M"]
        ysh = fit["a"] * fit["dx"] + fit["b"]
        ideal_tip = float(D._ideal(f, np.array([xt]), np.array([f.roots[-1]]), fit["sx"], fit["dx"], fit["k"])[0])
        pts = np.array([
            bh_to_image(M, fit["dx"], ysh + fit["H0"]),   # shoulder_bit
            bh_to_image(M, fit["dx"], ysh),               # shoulder_back
            bh_to_image(M, xt, fit["a"] * xt + fit["b"]),  # back_tip
            bh_to_image(M, xt, fit["a"] * xt + fit["b"] + fit["H0"] * max(ideal_tip, 0.3)),  # tip
        ]).reshape(4, 2)
        hgt, wid = img.shape[:2]
        if not ((pts[:, 0] > -5) & (pts[:, 0] < wid + 5) & (pts[:, 1] > -5) & (pts[:, 1] < hgt + 5)).all():
            row["status"] = "reject-landmarks"
            log.write(json.dumps(row) + "\n")
            continue
        out = a.out / f"reader_{split}"
        cv2.imwrite(str(out / f"{stem}_crop.png"), o["crop"])
        np.savez_compressed(out / f"{stem}.npz", mask=mask, weight=weight)
        if split == "test":  # locator labels are only for training and validation
            row["status"] = "kept-reader-only"
            log.write(json.dumps(row) + "\n")
            continue
        # The saved file number decides the locator's split (common.list_samples), so it must be the
        # number that was checked.
        while is_val(nid) != (split == "val"):
            nid += 1
        cv2.imwrite(str(a.out / "loc" / f"{nid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
        lm = {k: [float(v) for v in p] for k, p in zip(("shoulder_bit", "shoulder_back", "back_tip", "tip"), pts)}
        (a.out / "loc" / f"{nid}.json").write_text(json.dumps(dict(
            landmarks=lm, H_vis=np.eye(3).tolist(), family=r["family"], bitting=r["bitting"],
            source=r["image"], split=split)))
        nid += 1
        row["status"] = "kept"
        kept[split] += 1
        log.write(json.dumps(row) + "\n")
        log.flush()
    print("kept", dict(kept), flush=True)


if __name__ == "__main__":
    main()
