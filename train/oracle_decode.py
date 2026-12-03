"""Decode ground-truth edges (the label outline drawn into the pipeline's own crop) instead of the
reader's: isolates decoder/model errors from reader errors.
usage: python oracle_decode.py CACHE_DIR SRC_DIR [--variants JSON]"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa
from common import outline_mask  # noqa
from keyprofile import edges  # noqa
VAR = {}


def one(args):
    cache, src, name = args
    for k, v in VAR.items():
        mod, _, attr = k.rpartition(".")
        if mod == "P":
            import dpdecode
            setattr(dpdecode, attr, v)
        else:
            setattr(D, attr, v)
    d = np.load(f"{cache}/{name}.npz", allow_pickle=True)
    lab = json.loads(Path(f"{src}/{name}.json").read_text())
    gt = outline_mask(lab["outline"], lab["H_vis"], d["M"])
    top, bot = edges(gt)
    r = D.decode(top.astype(float), bot.astype(float), fixed=lab["family"], px_per_bh=float(d["px_per_bh"]))
    codes = r[0]["codes"] if r else None
    return name, lab["family"], codes == lab["bitting"], lab["bitting"], codes


if __name__ == "__main__":
    cache, src = sys.argv[1], sys.argv[2]
    variants = json.loads(sys.argv[sys.argv.index("--variants") + 1]) if "--variants" in sys.argv else [["base", {}]]
    names = sorted(p[:-4] for p in os.listdir(cache) if p.endswith(".npz"))
    for vn, v in variants:
        with Pool(14, initializer=globals().update, initargs=({"VAR": v},)) as p:
            rows = p.map(one, [(cache, src, n) for n in names])
        ok = sum(r[2] for r in rows)
        print(f"== {vn}: oracle exact {ok}/{len(rows)}")
        for r in rows:
            if not r[2]:
                print("  ", *r)
