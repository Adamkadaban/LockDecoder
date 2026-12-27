"""Writes engine/blanks.json, the cross-sections and outlines used by blanks.py, from the OpenSCAD models of keygen.

The models (https://github.com/ervanalb/keygen, CC0 1.0) are moved to the key frame of specs.py. A cross-section is drawn
there as seen from the tip with the cuts up, mirrored: its +x side is the face seen with the tip to the right and the
cuts up (z > 0, the reverse of KeyNet's Schlage photos), its -x side the other face (KeyNet's obverse).

usage: python engine/import_blanks.py KEYGEN_DIR
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

PROFILES = [("KW1", "kwikset", "warding_kw1"), ("M1", "master", "warding_k1"),
            *((f"BEST-{k.upper()}", "best", f"warding_{k}") for k in ("a", "b", "c", "fm")),
            *((f"SC-{k.upper()}", "schlage", f"warding_{k}") for k in ("c", "ce", "e", "ef", "f", "fg", "g", "h", "j", "k", "l"))]
# Outline, and the points whose x and y are the origin (as in keygen's own .scad files).
OUTLINES = [("KW1", "kwikset", "outline", 34, 26), ("SC1", "schlage", "outline_5pin", 92, 98), ("SC4", "schlage", "outline_6pin", 92, 98),
            ("M1", "master", "outline_k1", 61, 40), ("BEST", "best", "outline", 42, 37)]


def array(root, file, name, kind):
    text = (root / "scad" / f"{file}.gen.scad").read_text()
    return json.loads(re.search(rf"^{name}_{kind} = (\[\[.*?\]\]);", text, re.M)[1])


def side(p, sign):
    """[height, depth below the face plane] from the back up, of one side of a cross-section, with height and thickness."""
    p = p - [(p[:, 0].min() + p[:, 0].max()) / 2, p[:, 1].min()]
    height, thickness, n = p[:, 1].max(), np.ptp(p[:, 0]), len(p)
    q = p * [sign, 1]
    start = max((i for i in range(n) if q[i, 1] < 1e-3), key=lambda i: q[i, 0])
    end = max((i for i in range(n) if q[i, 1] > height - 1e-2), key=lambda i: q[i, 0])
    for step in (1, -1):  # walk up that side of the polygon
        c = [start]
        while c[-1] != end:
            c.append((c[-1] + step) % n)
        if all(q[i, 1] > 1e-3 for i in c[1:]):
            break
    out = []
    for y, z in zip(q[c, 1], thickness / 2 - q[c, 0]):
        y, z = round(float(y), 3), round(max(float(z), 0.0), 3)
        z = 0.0 if z < 0.004 else z
        y = max(y, out[-1][0]) if out else y  # a tiny undercut becomes a step
        if not out or [y, z] != out[-1]:
            out.append([y, z])
    return out, round(float(height), 3), round(float(thickness), 3)


def main():
    root = Path(sys.argv[1])
    rev = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()[:12]
    profiles, outlines = {}, {}
    for name, file, var in PROFILES:
        p = np.array(array(root, file, var, "points"))
        front, h, t = side(p, 1)
        profiles[name] = dict(height=h, thickness=t, front=front, back=side(p, -1)[0])
    for name, file, var, i, j in OUTLINES:
        q = np.array(array(root, file, var, "points"))
        q = q - [q[i][0], q[j][1]]
        rings = array(root, file, var, "paths")
        g = Polygon(q[rings[0]], [q[r] for r in rings[1:]]).buffer(0).simplify(0.004)
        outlines[name] = [[[round(float(x), 3), round(float(y), 3)] for x, y in r.coords[:-1]] for r in (g.exterior, *g.interiors)]
    data = dict(
        _source=f"ervanalb/keygen {rev} (https://github.com/ervanalb/keygen, CC0 1.0), written by import_blanks.py",
        _units="mm, key frame of specs.py. profiles: [height above the blade back, depth below the face plane] from the back up; "
               "front is the face seen with the tip to the right and the cuts up (z > 0); two depths at one height are a step. "
               "outlines: outer ring, then holes; x from the shoulder (BEST: from the tip stop), y from the blade back",
        profiles=profiles, outlines=outlines)
    s = json.dumps(data, indent=1)
    s = re.sub(r"\[\s+(-?[\d.]+),\s+(-?[\d.]+)\s+\]", r"[\1, \2]", s)
    s = re.sub(r"\],\s+\[(?=-?\d)", "], [", s)
    (Path(__file__).parent / "blanks.json").write_text(s + "\n")
    print(len(profiles), "profiles,", len(outlines), "outlines")


if __name__ == "__main__":
    main()
