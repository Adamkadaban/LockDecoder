"""Sanity checks for blanks.py: the mesh that is rendered against the shapes the labels are drawn from.

For keys of every family: the mesh is closed, its faces cover the outline exactly, every point of a face lies at the depth
of the milled cross-section (so labels and pixels agree), the metal is never thinner than 0.4 mm, and the thickness at the
cuts and the blade height stay within the ranges of real blanks. Generated profiles have 3 to 8 corners per face. Exits non-zero if any key fails.
usage: python engine/check_blanks.py [KEYS_PER_FAMILY]
"""
import random
import sys
from dataclasses import replace

import numpy as np
import shapely

import blanks
from geometry import random_bitting
from specs import FAMILIES, random_family


def check(name, seed):
    rng = random.Random(f"{name} {seed}")
    fam = random_family(rng) if name == "RANDOM" else FAMILIES[name]
    chart = fam.blade_h
    fam = replace(fam, blade_h=blanks.blade_height(chart, rng))
    k = blanks.design(fam, random_bitting(fam, rng), rng, rng.choice([0.0, 0.0, 0.1, 0.25]))
    V, N, M = blanks.mesh(k)
    e = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]) / 2
    unit = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    bad = []
    if np.abs(e.sum(0)).max() > 0.01:
        bad.append(f"open mesh {np.abs(e.sum(0)).max():.3f} mm2")
    if abs(e[e[:, 2] > 0, 2].sum() - k.P.area) > 1e-3 * k.P.area:
        bad.append("faces do not cover the outline")
    if ((N * unit[:, None]).sum(-1) < 0).any():
        bad.append("normals point inwards")
    # Points of the faces away from the bevelled edges, against the depth functions the labels use.
    core = k.P.buffer(-max(k.edge[1][0], k.edge[-1][0], k.edge["blank"][0]) - 0.01)
    p = V.mean(1)
    for side in (1, -1):
        q = p[(unit[:, 2] * side > 0.05) & shapely.contains_xy(core, p[:, 0], p[:, 1])]
        off = np.abs(q[:, 2] - k.z(side, q[:, 0], q[:, 1])).max()
        if off > 1e-3:
            bad.append(f"surface {side:+d} off by {off:.3f} mm")
    x, y = np.meshgrid(np.arange(k.P.bounds[0], k.tip_x, 0.1), np.arange(k.P.bounds[1], k.P.bounds[3], 0.1))
    thin = (k.z(1, x, y) - k.z(-1, x, y))[shapely.contains_xy(k.P, x, y)].min()
    if thin < 0.4:
        bad.append(f"only {thin:.2f} mm thick")
    if not 0.09 < k.thickness_at_cuts / k.H < 0.20:
        bad.append(f"{k.thickness_at_cuts / k.H:.3f} blade heights thick at the cuts")
    if k.profile == "generated":
        front, back, t = blanks.random_profile(fam.blade_h, min(fam.root_height(d) for d in fam.depths), rng)
        n, cut = [blanks.corners(p) for p in (front, back)], (t - front[-1][1] - back[-1][1]) / fam.blade_h
        if not (3 <= min(n) and max(n) <= 8 and 0.0999 < cut < 0.1801):
            bad.append(f"generated profile with {n} corners, {cut:.3f} blade heights thick at the cuts")
    if not 0.985 < k.H / chart < 1.045:
        bad.append(f"blade height {k.H / chart:.3f} of the chart")
    return k, bad


def main():
    n, failed = int(sys.argv[1]) if len(sys.argv) > 1 else 12, 0
    for name in [*FAMILIES, "RANDOM"]:
        keys = [check(name, i) for i in range(n)]
        for i, (k, bad) in enumerate(keys):
            if bad:
                failed += 1
                print(f"{name} {i} ({k.profile}): {'; '.join(bad)}")
        t = [k.thickness_at_cuts for k, _ in keys]
        print(f"{name:6s} {n - sum(bool(b) for _, b in keys)}/{n} ok, {min(t):.2f} to {max(t):.2f} mm at the cuts, profiles {sorted({k.profile for k, _ in keys})}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
