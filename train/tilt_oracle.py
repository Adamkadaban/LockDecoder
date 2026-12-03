"""Concept test for tilt-aware decoding on labelled renders: decode with (a) no tilt measurement,
(b) tilt measured from the true near/far face outlines, for both true outlines and the reader's trace.
usage: python tilt_oracle.py CACHE_DIR SRC_DIR [N]"""
import json, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa
from common import outline_mask  # noqa
from keyprofile import edges  # noqa


def one(args):
    cache, src, name = args
    d = np.load(f"{cache}/{name}.npz", allow_pickle=True)
    lab = json.loads(Path(f"{src}/{name}.json").read_text())
    fam, truth, ppb = lab["family"], lab["bitting"], float(d["px_per_bh"])
    if ppb <= 0:
        return None
    nt, nb = edges(outline_mask(lab["outline"], lab["H_vis"], d["M"]))
    ft, fb = edges(outline_mask(lab["outline"], lab["H_hid"], d["M"]))
    th = lab["spec"]["thickness"] / lab["spec"]["blade_h"]
    cos_t, off = D.tilt_from_faces(nt, nb, ft, fb, th)
    out = dict(name=name, family=fam, tilt=lab["view_tilt"], cos_est=cos_t)
    for edge_name, (t, b) in (("oracle", (nt, nb)), ("reader", (d["top"].astype(float), d["bot"].astype(float)))):
        for mode, ac in (("notilt", None), ("tilt", cos_t)):
            res = D.decode(t.astype(float), b.astype(float), px_per_bh=ppb, a_center=ac)
            g = [r for r in res if r["family"] == fam and r.get("refined")]
            if not g:
                g = D.decode(t.astype(float), b.astype(float), fixed=fam, px_per_bh=ppb, a_center=ac)
            out[f"{edge_name}_{mode}_given"] = bool(g and g[0]["codes"] == truth)
            out[f"{edge_name}_{mode}_auto"] = bool(res and res[0]["family"] == fam and res[0]["codes"] == truth)
    return out


if __name__ == "__main__":
    cache, src = sys.argv[1], sys.argv[2]
    names = sorted(p.stem for p in Path(cache).glob("*.npz"))[: int(sys.argv[3]) if len(sys.argv) > 3 else None]
    with Pool(14) as pool:
        rows = [r for r in pool.map(one, [(cache, src, n) for n in names]) if r]
    Path(f"{cache}.tilt_oracle.json").write_text(json.dumps(rows))
    keys = [k for k in rows[0] if k.endswith(("_given", "_auto"))]
    bins = [(0, 10), (10, 20), (20, 28), (28, 40)]
    print(f"{'':22s}" + "".join(f"{f'tilt {a}-{b}':>12s}" for a, b in bins) + f"{'all':>10s}")
    for k in keys:
        cells = []
        for a, b in bins:
            sel = [r for r in rows if a <= r["tilt"] < b]
            cells.append(f"{sum(r[k] for r in sel):>5d}/{len(sel):<6d}")
        print(f"{k:22s}" + "".join(f"{c:>12s}" for c in cells) + f"{sum(r[k] for r in rows):>6d}/{len(rows)}")
    est = np.array([[r["tilt"], np.degrees(np.arccos(r["cos_est"]))] for r in rows if r["cos_est"]])
    print("tilt estimate from true faces vs camera tilt: median abs diff %.1f deg" % np.median(abs(est[:, 0] - est[:, 1])))
