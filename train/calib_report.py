"""Report confidence versus exact whole-photo correctness on cached pipeline outputs."""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Photo:
    name: str
    correct: bool = False
    tier: str | None = None
    score: float = float("inf")
    prediction: tuple[str, tuple[int, ...]] | None = None


def one(path):
    with np.load(path) as d:
        top, bot = d["top"].astype(float), d["bot"].astype(float)
        if not np.any(np.isfinite(top) & np.isfinite(bot)):
            return Photo(path.stem)
        import decode as D
        fam = str(d["family"]) if "family" in d else "SC1"  # legacy KeyNet caches
        if "px_per_bh" in d and float(d["px_per_bh"]) > 0:
            ppb = float(d["px_per_bh"])
        else:
            ppb = 180 * min(float(np.sqrt(abs(np.linalg.det(d["M"][:, :2])))), float(d["target"]) or 1.0)
        offset = float(d["far_offset"]) if "far_offset" in d else np.nan
        res = D.decode(top, bot, px_per_bh=ppb, far_offset=offset if np.isfinite(offset) else None)
        if not res:
            return Photo(path.stem)
        prediction = res[0]["family"], tuple(res[0]["codes"])
        return Photo(path.stem, prediction == (fam, tuple(d["truth"])), D.confidence(res, ppb),
                     res[0]["score"], prediction)


def rate(k, n):
    return f"{k}/{n} ({k/n:.1%})" if n else "n/a (0 observations)"


def report(rows, key_ids=None):
    n = len(rows)
    if key_ids is not None:
        repeats = Counter(key_ids[r.name] for r in rows)
        print(f"   {n} photos of {len(repeats)} physical keys")
        def weight(r):
            return 1 / repeats[key_ids[r.name]]

        print(f"   equal weight per key, exact: {sum(weight(r) for r in rows if r.correct)/len(repeats):.1%}")
    print(f"   exact (all photos): {rate(sum(r.correct for r in rows), n)}")
    print(f"   no estimate: {rate(sum(r.prediction is None for r in rows), n)}")
    accepted = []
    for tier in ("high", "medium", "low"):
        sel = [r for r in rows if r.tier == tier]
        accepted.extend(sel)
        print(f"   {tier:6s} exact: {rate(sum(r.correct for r in sel), len(sel))}")
        print(f"      accepting {tier} or higher: coverage {rate(len(accepted), n)}, "
              f"error among accepted {rate(sum(not r.correct for r in accepted), len(accepted))}")
        if key_ids is not None:
            accepted_weight = sum(map(weight, accepted))
            risk = (f"{sum(weight(r) for r in accepted if not r.correct)/accepted_weight:.1%}"
                    if accepted_weight else "n/a (0 observations)")
            print(f"      equal weight per key: coverage {accepted_weight/len(repeats):.1%}, "
                  f"error among accepted {risk}")

    keys = defaultdict(dict)
    for r in rows:
        key, _, side = r.name.rpartition("_")
        if side in ("obverse", "reverse"):
            keys[key][side] = r
    if keys:
        both = [(v["obverse"], v["reverse"]) for v in keys.values() if len(v) == 2]
        # The app keeps the first photo on a tie; here obverse is the first photo.
        best = [min(pair, key=lambda r: r.score) for pair in both]
        agree = [a for a, b in both if a.prediction is not None and a.prediction == b.prediction]
        print(f"   complete pairs: {len(both)}/{len(keys)} physical keys")
        print(f"   better-fitting side exact: {rate(sum(r.correct for r in best), len(best))}")
        print(f"   matching original estimates: {rate(len(agree), len(both))}, "
              f"exact among matches: {rate(sum(r.correct for r in agree), len(agree))}")
        for i, side in enumerate(("obverse", "reverse")):
            print(f"   {side} exact in complete pairs: {rate(sum(pair[i].correct for pair in both), len(both))}")


def key_index(index_path, files):
    entries = json.loads(index_path.read_text())
    by_name = {}
    splits = {}
    for row in entries:
        stem = Path(row["file"]).stem
        kid, split = row["kid"], row["split"]
        if not kid or stem in by_name:
            raise ValueError(f"{index_path}: missing physical key ID or duplicate file stem: {stem}")
        if splits.setdefault(kid, split) != split:
            raise ValueError(f"{index_path}: a physical key appears in more than one split")
        by_name[stem] = kid
    names = {p.stem for p in files}
    missing = names - by_name.keys()
    if missing:
        raise ValueError(f"{len(missing)} cache file(s) have no match in {index_path}")
    if len({splits[by_name[name]] for name in names}) != 1:
        raise ValueError("one cache directory mixes development and test photos")
    return by_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("caches", nargs="+", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="parallel cache readers (default: 1)")
    parser.add_argument("--key-index", type=Path, help="real_web index.json for physical-key-weighted metrics")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for cache in args.caches:
        files = sorted(cache.glob("*.npz"))
        if not files:
            parser.error(f"no .npz cache files in {cache}")
        ids = key_index(args.key_index, files) if args.key_index else None
        if args.jobs == 1:
            rows = list(map(one, files))
        else:
            with Pool(min(args.jobs, len(files))) as pool:
                rows = pool.map(one, files)
        print(f"== {cache.name}")
        report(rows, ids)


if __name__ == "__main__":
    main()
