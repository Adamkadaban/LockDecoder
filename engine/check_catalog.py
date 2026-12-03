"""Sanity checks for engine/catalog.json.

MACS consistency: a cut is only readable (and only cut as specified) if its neighbours' flanks do
not reach above its root anywhere on its flat, i.e. (spacing - flat/2) * slope >= MACS * increment,
with slope = 1 / tan(angle / 2). Exits non-zero if any family fails.
usage: python engine/check_catalog.py
"""
import json
import math
import sys
from pathlib import Path

cat = json.loads((Path(__file__).parent / "catalog.json").read_text())["families"]
bad = 0
for f in cat:
    slope = 1 / math.tan(math.radians(f["angle"] / 2))
    limit = (f["spacing"] - f["flat"] / 2) * slope / f["increment"]
    ok = f["macs"] <= limit + 1e-9 and f["root0"] <= f["blade_h"]
    bad += not ok
    print(f"{f['id']:6s} MACS {f['macs']:2d} (geometric limit {limit:5.2f})  {'ok' if ok else 'FAIL'}")
sys.exit(1 if bad else 0)
