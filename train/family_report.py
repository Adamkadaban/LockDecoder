"""Per-family report on cached pipeline outputs (npz from cache_keynet.py / cache_bench.py / cache_real.py).

For every catalog family: n, fully automatic exact (family and every cut), exact when the family is
given (user picked or confirmed the key type), cut accuracy, and where automatic family errors went.
Also prints a one-sided 95% Clopper-Pearson lower bound on each exact rate.

usage: python family_report.py CACHE_DIR [--variants JSON]
"""
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa
from equivalence import physically_equivalent  # noqa

VAR = {}
USE_TILT = os.environ.get("LD_TILT", "1") == "1"  # pass the cached far-face offset (tilt) to the decoder


def lower95(k, n):
    return 0.0 if k == 0 else float(beta.ppf(0.05, k, n - k + 1))


def one(path):
    try:
        return _one(path)
    except Exception as e:  # one bad input must not stop a long report; it counts as a failure
        d = np.load(path, allow_pickle=True)
        return dict(name=Path(path).stem, family=str(d["family"]) if "family" in d else "SC1", truth=d["truth"].tolist(),
                    auto_ok=False, auto_fam=None, given_ok=False, cuts_ok=0, pred=None, error=repr(e))


def _one(path):
    import dpdecode as _P
    for k, v in VAR.items():
        if k.startswith("P."):
            setattr(_P, k[2:], v)
    for k, v in VAR.items():
        if not k.startswith("P."):
            setattr(D, k, v)
    d = np.load(path, allow_pickle=True)
    fam = str(d["family"]) if "family" in d else "SC1"  # KeyNet caches are all SC1
    truth = d["truth"].tolist()
    if "px_per_bh" in d and float(d["px_per_bh"]) > 0:
        ppb = float(d["px_per_bh"])
    else:
        M = d["M"]
        ppb = 180 * min(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), float(d["target"]) or 1.0)
    top, bot = d["top"].astype(float), d["bot"].astype(float)
    off = float(d["far_offset"]) if "far_offset" in d and USE_TILT else float("nan")
    off = off if np.isfinite(off) else None
    res = D.decode(top, bot, px_per_bh=ppb, far_offset=off)
    if D.USE_DP and D.DP_ONLY and any(r["family"] == fam and r.get("refined") for r in res):
        # Families are fitted independently: a fully refined given-family fit is already in res.
        given = [r for r in res if r["family"] == fam]
    else:
        given = D.decode(top, bot, fixed=fam, px_per_bh=ppb, far_offset=off)
    g = given[0]["codes"] if given else None
    a = res[0] if res else None
    feat = None
    if a:
        # Evidence available to the confidence tier (decode.confidence), for calibration (eval_report.py).
        mm = min(list(a.get("cut_margins") or [0.0]) + ([a["alt_margin"]] if "alt_margin" in a else []))
        feat = dict(err=float(a["err"]), score=float(a["score"]), mm=float(mm),
                    gap=float(res[1]["score"] - a["score"]) if len(res) > 1 else 1.0, ppb=float(ppb),
                    sx=float(a["sx"]), beta=float(a.get("beta", 0.0)), gamma=float(a.get("gamma", 1.0)),
                    penalty=float(a.get("penalty", 0.0)), neck=bool(a.get("neck")),
                    scores=[float(s) for s in d["scores"]] if "scores" in d else None)
    return dict(name=Path(path).stem, family=fam, truth=truth,
                auto_ok=bool(a and a["family"] == fam and a["codes"] == truth),
                auto_fam=a["family"] if a else None, auto_codes=a["codes"] if a else None,
                auto_phys=bool(a and physically_equivalent(fam, truth, a["family"], a["codes"])),
                given_ok=g == truth,
                cuts_ok=sum(int(x == y) for x, y in zip(g or [], truth)), pred=g,
                tier=D.confidence(res, ppb) if res else "low", feat=feat)


def valid_key(r):
    """False for bittings the current catalog forbids (rendered before a MACS correction)."""
    f = next((x for x in D.FAMILIES if x.id == r["family"]), None)
    t = r["truth"]
    return f is None or all(abs(a - b) <= f.macs for a, b in zip(t, t[1:]))


def report(rows):
    bad = [r for r in rows if not valid_key(r)]
    if bad:
        print(f"excluded {len(bad)} renders whose bitting violates the current MACS "
              f"({', '.join(sorted({r['family'] for r in bad}))})")
    rows = [r for r in rows if valid_key(r)]
    if "--exclude" in sys.argv:
        skip = set(json.loads(Path(sys.argv[sys.argv.index("--exclude") + 1]).read_text()))
        n0 = len(rows)
        rows = [r for r in rows if r["name"] not in skip]
        print(f"excluded {n0 - len(rows)} renders listed in the --exclude file")
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r)
    # phys: automatic decode cuts the same physical key (another type with the same geometry counts);
    # rows cached before this column existed fall back to auto.
    phys = lambda r: r.get("auto_phys", r["auto_ok"])
    print(f"{'family':6s} {'n':>4s} {'auto':>6s} {'lb95':>6s} {'phys':>6s} {'given':>6s} {'lb95':>6s} {'cut':>6s}  auto family errors")
    worst = 1.0
    for f in [x.id for x in D.FAMILIES]:
        rs = by.get(f, [])
        if not rs:
            continue
        n = len(rs)
        ka = sum(r["auto_ok"] for r in rs)
        kp = sum(phys(r) for r in rs)
        kg = sum(r["given_ok"] for r in rs)
        cut = sum(r["cuts_ok"] for r in rs) / sum(len(r["truth"]) for r in rs)
        conf = Counter(r["auto_fam"] for r in rs if r["auto_fam"] != f)
        worst = min(worst, kg / n)
        print(f"{f:6s} {n:4d} {ka / n:6.3f} {lower95(ka, n):6.3f} {kp / n:6.3f} {kg / n:6.3f} {lower95(kg, n):6.3f} {cut:6.3f}  "
              + " ".join(f"{k}:{v}" for k, v in conf.most_common()))
    n = len(rows)
    ka = sum(r["auto_ok"] for r in rows)
    kp = sum(phys(r) for r in rows)
    kg = sum(r["given_ok"] for r in rows)
    print(f"{'ALL':6s} {n:4d} {ka / n:6.3f} {lower95(ka, n):6.3f} {kp / n:6.3f} {kg / n:6.3f} {lower95(kg, n):6.3f}   worst given {worst:.3f}")


if __name__ == "__main__":
    cache = sys.argv[1]
    variants = json.loads(sys.argv[sys.argv.index("--variants") + 1]) if "--variants" in sys.argv else [["base", {}]]
    for name, v in variants:
        files = sorted(Path(cache).glob("*.npz"))
        done = {}
        rc = None
        if "--rowcache" in sys.argv and not v:
            # Decoded rows keyed by the decoder source and catalog, so only new files are decoded.
            import hashlib
            root = Path(__file__).resolve().parent
            hsh = hashlib.md5(b"".join((root / f).read_bytes() for f in ("decode.py", "dpdecode.py", "../engine/catalog.json"))).hexdigest()[:10]
            rc = Path(cache).with_name(Path(cache).name + f".rows.{hsh}{'' if USE_TILT else '.notilt'}.jsonl")
            if rc.exists():
                for line in rc.read_text().splitlines():
                    r = json.loads(line)
                    done[r["name"]] = r
        todo = [f for f in files if f.stem not in done]
        import os
        new_rows = []
        with Pool(int(os.environ.get("LD_PROCS", 14)), initializer=globals().update, initargs=({"VAR": v},)) as p:
            # Rows are appended to the row cache as they finish, so an interrupted run keeps its work.
            fh = rc.open("a") if rc is not None else None
            for r in p.imap_unordered(one, todo, chunksize=2):
                new_rows.append(r)
                if fh:
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
            if fh:
                fh.close()
        rows = [done[f.stem] for f in files if f.stem in done] + new_rows
        print(f"== {name}")
        report(rows)
        if "--dump" in sys.argv:
            Path(sys.argv[sys.argv.index("--dump") + 1]).write_text(json.dumps(rows))
