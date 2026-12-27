"""Check stamped codes read on the head (stamp_ocr.py) against the traced edge.

A stamped code is used only if it is among the codes the edge allows for the key type (rank.py) and scores at most
--slack below the best of them, as some 25 codes do. A key that reads one step off throughout costs about 4; misreading a digit moves one cut
by several steps, which costs 10 and more. Mirrors decodeType in web/src/lib/decode.ts.

usage: python stamp_check.py CACHE_DIR OCR.json [--slack 8] [--procs 6]
CACHE_DIR: OUT/given of evaluate.py; OCR.json maps the same photo names to [[digits, confidence], ...].
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
import rank  # noqa: E402
from pipeline import cached  # noqa: E402


def one(a):
    path, stamps, slack = a
    z = np.load(path, allow_pickle=True)
    family, truth, seen = str(z["family"]), tuple(z["truth"].tolist()), cached(z)
    r = D.decode(**seen, fixed=family, table=True)
    if not r:
        return dict(name=path.stem, edge=False, both=False, stamp=None)
    codes, raw = r[0]["table"][:2]
    score = {}
    for c, v in zip(codes, np.dot(rank.terms(raw, rank.centres(family[:2], seen["front"])), rank.WEIGHTS)):
        score[c] = max(score.get(c, -np.inf), v)
    edge = max(score, key=score.get)
    digits = {s for s, _ in stamps}
    stamp = max((c for c in score if "".join(map(str, c)) in digits and score[c] > score[edge] - slack), key=score.get, default=None)
    return dict(name=path.stem, edge=edge == truth, both=(stamp or edge) == truth, stamp=stamp, right=stamp == truth)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path)
    ap.add_argument("ocr", type=Path)
    ap.add_argument("--slack", type=float, default=8)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    ocr = json.loads(a.ocr.read_text())
    with Pool(a.procs) as pool:
        rows = pool.map(one, [(p, ocr.get(p.stem, []), a.slack) for p in sorted(a.cache.glob("*.npz"))])
    used = [r for r in rows if r["stamp"]]
    print(f"{len(rows)} photos: the edge alone exact {np.mean([r['edge'] for r in rows]):.1%}, with stamps {np.mean([r['both'] for r in rows]):.1%}; "
          f"{len(used)} stamps used, {sum(not r['right'] for r in used)} wrong")


if __name__ == "__main__":
    main()
