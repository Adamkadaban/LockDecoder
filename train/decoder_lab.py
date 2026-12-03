"""Evaluate decoder variants offline on cached KeyNet outputs (multiprocessing).

usage: python decoder_lab.py CACHE_DIR [variant ...]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa

VARIANT = {}


def run_one(path):
    d = np.load(path)
    for k, v in VARIANT.items():
        setattr(D, k, v)
    M = d["M"]
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    target = float(d["target"]) or 1.0
    res = D.decode(d["top"].astype(np.float64), d["bot"].astype(np.float64), px_per_bh=180 * min(scale, target))
    truth = d["truth"].tolist()
    sc1 = [r for r in res if r["family"] == "SC1"]
    pred = sc1[0]["codes"] if sc1 else None
    return dict(name=Path(path).stem, truth=truth, pred=pred,
                ok=pred == truth, auto_ok=bool(res and res[0]["family"] == "SC1" and res[0]["codes"] == truth),
                err=sc1[0]["err"] if sc1 else None)


def evaluate(cache, variant=None, procs=14):
    global VARIANT
    VARIANT = variant or {}
    files = sorted(Path(cache).glob("*.npz"))
    with Pool(procs) as p:
        rows = p.map(run_one, files)
    ok = np.mean([r["ok"] for r in rows])
    auto = np.mean([r["auto_ok"] for r in rows])
    d = np.array([np.array(r["pred"]) - np.array(r["truth"]) for r in rows if r["pred"]])
    obv = np.mean([r["ok"] for r in rows if r["name"].endswith("obverse")])
    rev = np.mean([r["ok"] for r in rows if r["name"].endswith("reverse")])
    return rows, dict(exact=round(ok, 4), auto=round(auto, 4), obverse=round(obv, 3), reverse=round(rev, 3),
                      bias=d.mean().round(3), per_pos=(d == 0).mean(0).round(2).tolist())


if __name__ == "__main__":
    rows, s = evaluate(sys.argv[1])
    print(s)
