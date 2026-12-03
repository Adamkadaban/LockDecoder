"""After a decoder change that only affects photos with no uncut plateau (decode.no_plateau), copy
the unaffected rows of an older row cache to the current decoder's row cache, so family_report.py
--rowcache re-decodes only the affected photos. usage: python seed_rows.py CACHE_DIR OLD_HASH"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa

cache, old = Path(sys.argv[1]), sys.argv[2]
root = Path(__file__).resolve().parent
hsh = hashlib.md5(b"".join((root / f).read_bytes() for f in ("decode.py", "dpdecode.py", "../engine/catalog.json"))).hexdigest()[:10]
src = cache.with_name(cache.name + f".rows.{old}.jsonl")
dst = cache.with_name(cache.name + f".rows.{hsh}.jsonl")
kept = dropped = 0
with dst.open("w") as fh:
    for line in src.read_text().splitlines():
        r = json.loads(line)
        d = np.load(cache / f"{r['name']}.npz", allow_pickle=True)
        h, xsh = D.blade_heights(d["top"].astype(float), d["bot"].astype(float))
        if h is not None and D.no_plateau(h, xsh):
            dropped += 1
            continue
        fh.write(line + "\n")
        kept += 1
print(f"{cache.name}: kept {kept}, to re-decode {dropped} -> {dst.name}")
