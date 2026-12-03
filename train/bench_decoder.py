"""Compare decoder variants on cached pipeline outputs (no GPU; edges come from the caches).

usage: python bench_decoder.py CACHE_DIR [CACHE_DIR ...] [--variants JSON] [--procs N] [--per-family N]

JSON is a list of [name, {setting: value}] pairs, as for family_report.py --variants: plain keys set
decode.py globals, "P."-prefixed keys set dpdecode.py globals. The first variant is the reference;
later ones also report how many photos they gain and lose against it. --per-family N scores the
first N photos of each key type (sorted by name) of each set, for quick render comparisons.
Any decode that raises is reported and makes the run exit non-zero.
"""
import argparse
import time
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import family_report as FR  # noqa: E402


DEFAULTS = {}


def init(keys):
    """Remember every setting any variant changes, so each task starts from the shipped values."""
    import decode as D
    import dpdecode as P
    for k in keys:
        mod, attr = (P, k[2:]) if k.startswith("P.") else (D, k)
        DEFAULTS[k] = (mod, attr, getattr(mod, attr))


def task(args):
    path, name, variant = args
    for mod, attr, value in DEFAULTS.values():
        setattr(mod, attr, value)
    FR.VAR = variant
    t0 = time.perf_counter()
    r = FR.one(path)
    r["sec"] = time.perf_counter() - t0
    return name, str(Path(path).parent), r


def pick(files, per_family):
    if not per_family:
        return files
    by = defaultdict(list)
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            by[str(d["family"]) if "family" in d else "SC1"].append(f)
    return sorted(f for fs in by.values() for f in fs[:per_family])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("caches", nargs="+", type=Path)
    ap.add_argument("--variants", default='[["base", {}]]')
    ap.add_argument("--procs", type=int, default=int(os.environ.get("LD_PROCS", 8)))
    ap.add_argument("--per-family", type=int, default=0)
    ap.add_argument("--rows", type=Path, help="write each set's per-photo rows to DIR/SET.VARIANT.jsonl")
    a = ap.parse_args()
    variants = json.loads(Path(a.variants).read_text() if a.variants.endswith(".json") else a.variants)
    sets = {c: pick(sorted(c.glob("*.npz")), a.per_family) for c in a.caches}
    jobs = [(f, name, v) for c, files in sets.items() for name, v in variants for f in files]
    out = defaultdict(dict)  # variant -> {(cache, photo): row}; caches may share photo names
    errors = 0
    keys = sorted({k for _, v in variants for k in v})
    with Pool(a.procs, initializer=init, initargs=(keys,)) as pool:
        for name, cdir, r in pool.imap_unordered(task, jobs, chunksize=1):
            if "error" in r:
                errors += 1
                print("ERROR", name, r["name"], r["error"], flush=True)
            out[name][(cdir, r["name"])] = r
    totals = defaultdict(lambda: [0, 0, 0, 0])
    for c, files in sets.items():
        names = {f.stem for f in files}
        ref = None
        for vname, _ in variants:
            rows = [r for (cd, k), r in out[vname].items() if cd == str(c) and k in names and FR.valid_key(r)]
            if a.rows:
                a.rows.mkdir(parents=True, exist_ok=True)
                (a.rows / f"{c.parent.name}_{c.name}.{vname}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["name"])))
            n = len(rows)
            by = defaultdict(list)
            for r in rows:
                by[r["family"]].append(r)
            worst = min((sum(x["given_ok"] for x in rs) / len(rs), f) for f, rs in by.items())
            au, gi, fa = (sum(r["auto_ok"] for r in rows), sum(r["given_ok"] for r in rows),
                          sum(r["auto_fam"] == r["family"] for r in rows))
            hi = [r for r in rows if r.get("tier") == "high"]
            line = (f"{c.name:12s} {vname:24s} n {n:4d}  auto {au / n:6.1%}  given {gi / n:6.1%}  family {fa / n:6.1%}"
                    f"  worst given {worst[1]} {worst[0]:.1%}  high {len(hi)} ({len(hi) / n:.0%}), wrong {sum(not r['auto_ok'] for r in hi)}"
                    f"  {np.mean([r.get('sec', 0) for r in rows]):.1f}s/photo")
            if ref is None:
                ref = {r["name"]: r for r in rows}
            else:
                ga = sum(r["auto_ok"] and not ref[r["name"]]["auto_ok"] for r in rows)
                la = sum(ref[r["name"]]["auto_ok"] and not r["auto_ok"] for r in rows)
                gg = sum(r["given_ok"] and not ref[r["name"]]["given_ok"] for r in rows)
                lg = sum(ref[r["name"]]["given_ok"] and not r["given_ok"] for r in rows)
                line += f"  auto +{ga} -{la}  given +{gg} -{lg}"
            print(line, flush=True)
            t = totals[vname]
            t[0] += n; t[1] += au; t[2] += gi; t[3] += fa
    print("\nall sets (photo-weighted):")
    for vname, (n, au, gi, fa) in totals.items():
        print(f"  {vname:24s} n {n:5d}  auto {au / n:6.1%}  given {gi / n:6.1%}  family {fa / n:6.1%}")
    if errors:
        print(f"\n{errors} decodes raised errors; the results above are not valid")
        sys.exit(1)


if __name__ == "__main__":
    main()
