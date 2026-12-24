"""Export cached profiles and Python decodes for the browser parity check (web/scripts/parity.ts).
usage: python export_parity.py CACHE_DIR N OUT.json [SRC_DIR]
The far-face offset (tilt) comes from the cache, or with SRC_DIR from the render labels' true faces."""
import json, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa


def one(p):
    D.USE_DP = True
    D.JOINT_FAMILIES = 12
    d = np.load(p, allow_pickle=True)
    top, bot = d["top"].astype(float), d["bot"].astype(float)
    fam = str(d["family"]) if "family" in d else "SC1"  # KeyNet caches are all SC1
    if "px_per_bh" in d and float(d["px_per_bh"]) > 0:
        ppb = float(d["px_per_bh"])
    else:  # real-photo caches: from the crop transform, as in family_report.py
        M = d["M"]
        ppb = 180 * min(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), float(d["target"]) or 1.0)
    off = float(d["far_offset"]) if "far_offset" in d else float("nan")
    if SRC:
        from common import outline_mask
        from keyprofile import edges
        lab = json.loads((Path(SRC) / f"{Path(p).stem}.json").read_text())
        nt, nb = edges(outline_mask(lab["outline"], lab["H_vis"], d["M"]))
        ft, fb = edges(outline_mask(lab["outline"], lab["H_hid"], d["M"]))
        off = D.tilt_from_faces(nt, nb, ft, fb)[1]
        off = float("nan") if off is None else off
    off = off if np.isfinite(off) else None
    # Head probabilities (head.py) from the cache; otherwise made-up ones for every other photo, to exercise them.
    seed = zlib.crc32(Path(p).stem.encode())
    head = d["head"].tolist() if "head" in d and d["head"].ndim else np.random.default_rng(seed).dirichlet([0.5] * 4).tolist() if seed % 2 else None
    auto = D.decode(top, bot, px_per_bh=ppb, far_offset=off, head=head)
    given = D.decode(top, bot, fixed=fam, px_per_bh=ppb, far_offset=off)
    nan = lambda a: [None if np.isnan(v) else float(v) for v in a]
    return dict(name=Path(p).stem, family=fam, truth=d["truth"].tolist(), ppb=ppb, far_offset=off, head=head, top=nan(top), bot=nan(bot),
                py_auto=[[r["family"], r["codes"], round(r["score"], 5)] for r in auto[:3]],
                py_given=given[0]["codes"] if given else None, py_p=D.probability(auto), py_tier=D.confidence(auto))


SRC = sys.argv[4] if len(sys.argv) > 4 else None

if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    n = int(sys.argv[2])
    files = files[:: max(1, len(files) // n)][:n]
    with Pool(14) as pool:
        rows = pool.map(one, files)
    Path(sys.argv[3]).write_text(json.dumps(rows))
