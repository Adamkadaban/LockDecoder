"""What codes read on the head (stamp_ocr.py) change: the decoder with them and without, the key type given.

usage: python stamp_check.py CACHE_DIR OCR.json [--procs 6]
CACHE_DIR: OUT/given of evaluate.py; OCR.json maps the same photo names to [[digits, confidence], ...].
How the digits count against the traced edge is in rank.py (stamp_evidence, edge_floor).
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
from pipeline import cached  # noqa: E402


def one(a):
    path, stamps = a
    z = np.load(path, allow_pickle=True)
    truth, out = z["truth"].tolist(), {}
    for name, s in (("edge", ()), ("both", stamps)):
        r = D.decode(**cached(z), fixed=str(z["family"]), stamps=s)
        out[name], out["stamped"] = bool(r) and r[0]["codes"] == truth, bool(r) and r[0]["stamped"]
    return dict(out, name=path.stem)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path)
    ap.add_argument("ocr", type=Path)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    ocr = json.loads(a.ocr.read_text())
    with Pool(a.procs) as pool:
        rows = pool.map(one, [(p, [tuple(s) for s in ocr.get(p.stem, [])]) for p in sorted(a.cache.glob("*.npz"))])
    print(f"{len(rows)} photos: exact by the edge alone {np.mean([r['edge'] for r in rows]):.1%}, with the digits {np.mean([r['both'] for r in rows]):.1%} "
          f"(gained {[r['name'] for r in rows if r['both'] and not r['edge']]}, lost {[r['name'] for r in rows if r['edge'] and not r['both']]}); "
          f"the reading is a code read on the head {sum(r['stamped'] for r in rows)} times, wrong {sum(r['stamped'] and not r['both'] for r in rows)} times")


if __name__ == "__main__":
    main()
