"""Offline decoder evaluation on cached pipeline outputs (any family), with confidence tiers.
usage: python lab2.py CACHE_DIR [CACHE_DIR ...] --variants JSON"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa

VAR = {}
HIGH = dict(err=0.006, mm=0.0015)


def one(path):
    for k, v in VAR.items():
        setattr(D, k, v)
    d = np.load(path, allow_pickle=True)
    fam = str(d["family"]) if "family" in d else "SC1"
    M = d["M"]
    ppb = float(d["px_per_bh"]) if "px_per_bh" in d and float(d["px_per_bh"]) > 0 else \
        180 * min(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), float(d["target"]) or 1.0)
    res = D.decode(d["top"].astype(float), d["bot"].astype(float), px_per_bh=ppb)
    truth = d["truth"].tolist()
    if not res:
        return dict(name=Path(path).stem, ok=False, high=False, pred=None)
    r = res[0]
    ok = r["family"] == fam and r["codes"] == truth
    mm = min(r["cut_margins"]) if r.get("cut_margins") else 0
    return dict(name=Path(path).stem, ok=ok, high=bool(r["err"] <= HIGH["err"] and mm >= HIGH["mm"]),
                pred="".join(map(str, r["codes"])), fam=r["family"], err=r["err"], mm=mm)


def summarize(rows):
    ok = np.array([r["ok"] for r in rows]); hi = np.array([r["high"] for r in rows])
    return dict(n=len(rows), exact=round(ok.mean(), 3), high_cover=round(hi.mean(), 3),
                high_acc=round(ok[hi].mean(), 3) if hi.any() else None)


if __name__ == "__main__":
    caches = [a for a in sys.argv[1:] if not a.startswith("--") and not a.startswith("[")]
    variants = json.loads(sys.argv[sys.argv.index("--variants") + 1]) if "--variants" in sys.argv else [["base", {}]]
    for name, v in variants:
        VAR = v
        line = []
        for c in caches:
            with Pool(14, initializer=globals().update, initargs=({"VAR": v},)) as p:
                rows = p.map(one, sorted(Path(c).glob("*.npz")))
            s = summarize(rows)
            tag = Path(c).name
            extra = " ".join(r["pred"] or "-" for r in rows) if "pxl" in tag else ""
            line.append(f"{tag}: {s} {extra}")
        print(f"{name:24s}", " || ".join(line), flush=True)
