"""Export kept photos (evaluate.py --out) and Python's readings of them for the browser parity check (web/scripts/parity.ts).

usage: python export_parity.py CACHE_DIR N OUT.json"""
import json
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
from pipeline import cached  # noqa: E402
from rank import LOOKS  # noqa: E402


def plain(a):
    return [None if np.isnan(v) else float(v) for v in a]


def digits(code, rng):
    """Made-up digits on the head for two photos in three: the key's code, whole or with one digit wrong or missing, or another number."""
    s = "".join(str(v % 10) for v in code)
    i = int(rng.integers(len(s)))
    kinds = [s, s[:i] + str(rng.integers(10)) + s[i + 1:], s[1:], s[:-1], "".join(map(str, rng.integers(0, 10, len(s))))]
    return [(kinds[int(rng.integers(5))], float(rng.uniform(0.5, 1)))] if len(s) > 4 and rng.random() < 0.67 else []


def one(p):
    z = np.load(p, allow_pickle=True)
    kw, family = cached(z), str(z["family"])
    # Caches without the types' probabilities get made-up ones for every other photo, to exercise them.
    rng = np.random.default_rng(zlib.crc32(Path(p).stem.encode()))
    if "looks" not in kw and rng.random() < 0.5:
        kw["looks"] = rng.dirichlet([0.2] * len(LOOKS), 2)
    kw["stamps"] = digits(z["truth"].tolist(), rng)
    if rng.random() < 0.3:  # and a maker's name on some, not always the key's
        f = D.FAMILIES[int(rng.integers(len(D.FAMILIES)))].id if rng.random() < 0.5 else family
        kw["stamps"].append(("", float(rng.uniform(2.6, 5)), [v.id for v in D.FAMILIES if v.id[:2] == f[:2]]))
    auto, given = D.decode(**kw), D.decode(**kw, fixed=family)
    return dict(name=Path(p).stem, family=family, truth=z["truth"].tolist(), px_per_bh=kw["px_per_bh"], far_offset=kw.get("far_offset"),
                top=plain(kw["top"]), bot=plain(kw["bot"]), tail=[plain(v) for v in kw["tail"]] if "tail" in kw else None,
                **{k: [v.tolist() for v in kw[k]] if k in kw else None for k in ("ruler", "tail_ruler")}, front=kw["front"], blur=kw.get("blur"),
                looks=np.asarray(kw["looks"], float).tolist() if "looks" in kw else None,
                stamps=[dict(zip(("digits", "conf", "types"), s)) for s in kw["stamps"]],
                py_auto=[[r["family"], r["codes"], r["util"], r["fit"]] for r in auto[:3]], py_given=given[0]["codes"] if given else None,
                py_alt=given[0]["alt_codes"] if given else None, py_stamped=[bool(r and r[0]["stamped"]) for r in (auto, given)], py_p=D.certainty(auto), py_tier=D.confidence(auto),
                py_stations=given[0]["stations"] if given else None, py_margins=given[0]["cut_margins"] if given else None)


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    n = int(sys.argv[2])
    files = files[:: max(1, len(files) // n)][:n]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 6) as pool:
        rows = pool.map(one, files, chunksize=1)
    Path(sys.argv[3]).write_text(json.dumps(rows))
