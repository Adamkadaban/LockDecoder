"""Shapes of real keys: milled cross-sections, outlines, meshes, and the two edges a photo shows (REAL_BLANK in render.py).

A blank is a stamped plate. Form cutters mill the keyway into both faces along the whole blade, so the part that holds the
cuts is thinner than the plate and set back from one or both faces. Past the shoulder the cutters lift out along an arc.

Pure numpy and shapely, mm, in the key frame of specs.py: x from the shoulder to the tip, y up from the blade back, z the
thickness. The front (z > 0) is the face seen with the tip to the right and the cuts up. blanks.json holds the CC0
cross-sections and outlines (import_blanks.py), blanks_measured.json cross-sections measured on other makers' blanks; the rest
get generated profiles.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import shapely
from shapely.affinity import scale as shp_scale, translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from specs import IN

DATA = json.loads((Path(__file__).parent / "blanks.json").read_text())
DATA["profiles"].update(json.loads((Path(__file__).parent / "blanks_measured.json").read_text())["profiles"])
DATA["profiles"]["NA-R"] = {**DATA["profiles"]["NA"], "front": DATA["profiles"]["NA"]["back"], "back": DATA["profiles"]["NA"]["front"]}
CATALOG = {c["id"]: c for c in json.loads((Path(__file__).parent / "catalog.json").read_text())["families"]}
SCHLAGE_OTHERS = [k for k in DATA["profiles"] if k.startswith("SC-") and k not in ("SC-C", "SC-C2")]
# Measured keyways of the other makers' types and how often keys get them; the remaining ones get a generated profile
# (American Lock: american_profile), since copies and other keyways differ.
MEASURED = {"AM": (("AM", 0.75),), "AM5": (("AM", 0.75),), "Y1": (("Y1", 0.8),), "Y2": (("Y1", 0.8),), "WR5": (("WR5", 0.75),),
            "WR6": (("WR5", 0.75),), "SA": (("SA-LA", 0.65),), "SA5": (("SA-LA", 0.65),), "LSA5": (("SA-LA", 0.65),), "AR": (("AR1", 0.75),),
            "CR6": (("CR-L4", 0.45), ("CR-60", 0.35)), "LW4": (("LW4", 0.75),), "LW5": (("LW4", 0.75),), "NA5": (("NA", 0.6), ("NA-R", 0.4))}
OFF_BRAND = float(os.environ.get("OFF_BRAND", "0.25"))  # share of Kwikset, Schlage and American Lock keys with another bow, as copies have
GENERIC_TAIL = (4.3, 5.9)  # last cut to tip of types without a blade_len in the catalog
DATA_NOSE = max(x for x, _ in DATA["outlines"]["BEST"][0])  # how far the model's nose reaches past the tip stop
FAR = 1e3


# ------------------------------------------------------------------ cross-sections
class Side:
    """One face of the blade. y, d: depth below the face plane against height, straight pieces, zero at both ends. The
    depth holds for x >= x0; towards the bow the cutter (radius R) lifts out along its arc, drawn with n straight pieces."""

    def __init__(self, y, d, a0, a1, x0, R, n=14):
        self.y, self.d, self.a0, self.a1 = (np.asarray(v, float) for v in (y, d, a0, a1))
        self.x0, self.R = x0, R
        top = max(float(self.d.max()), 0.0)
        run = math.sqrt(max(2 * R * top - top * top, 0.0)) + 0.05
        self.cx = x0 - run * np.linspace(1, 0, n + 1)
        self.cl = R - np.sqrt(R * R - (x0 - self.cx) ** 2)
        self.milled = top > 0

    def raw(self, x, y):
        """Depth before the cutter is clear of the face: negative where it no longer reaches the metal."""
        lift = np.where(x < self.cx[0], FAR, np.interp(x, self.cx, self.cl))
        return np.interp(y, self.y, self.d, left=0.0, right=0.0) - lift

    def depth(self, x, y):
        return np.maximum(self.raw(np.asarray(x, float), np.asarray(y, float)), 0.0)


def fillet(y, d, r_edge, r_root):
    """Rounds the corners of a depth curve: outer edges of the metal with r_edge, inner corners with r_root. Returns
    y, d and the slope angle at both ends of every piece, for smooth shading across the roundings."""
    p = np.c_[y, d]
    out, ang = [p[0]], []
    u = np.diff(p, axis=0)
    n = np.linalg.norm(u, axis=1)
    th = np.arctan2(u[:, 1], u[:, 0])
    for i in range(1, len(p) - 1):
        turn = th[i] - th[i - 1]
        r = r_edge if turn > 0 else r_root
        t = min(r * math.tan(abs(turn) / 2), 0.45 * n[i - 1], 0.45 * n[i])
        if abs(turn) < 0.08 or t < 0.01:
            out.append(p[i])
            ang.append((th[i - 1], th[i - 1]))
            continue
        a, b = p[i] - u[i - 1] / n[i - 1] * t, p[i] + u[i] / n[i] * t
        k = max(1, int(round(abs(turn) / 0.55)))
        out.append(a)
        ang.append((th[i - 1], th[i - 1]))
        for s in np.arange(1, k + 1) / k:
            out.append((1 - s) ** 2 * a + 2 * s * (1 - s) * p[i] + s * s * b)
            ang.append((th[i - 1] + turn * (s - 1 / k), th[i - 1] + turn * s))
    out.append(p[-1])
    ang.append((th[-1], th[-1]))
    out, ang = np.array(out), np.array(ang)
    keep = np.r_[True, np.diff(out[:, 0]) > 1e-5]
    return out[keep, 0], out[keep, 1], ang[keep[1:], 0], ang[keep[1:], 1]


def make_side(points, H, rng, x0, R, draft, r_edge, r_root, over, under):
    """Side from profile points [(y, depth)] bottom to top. The cutter is a little wider than the blade: over and under
    are how far it cuts into the neck above and below it. Steps get the draft angle of a form cutter."""
    p = [[y, d if d > 1e-4 else 0.0] for y, d in points]
    p[-1][0] = H + over if p[-1][1] > 0 else H + 1.0
    if p[-1][1] > 0:
        p.append([p[-1][0], 0.0])
    if p[0][1] > 0:
        p[0][0] = -under
        p.insert(0, [-under, 0.0])
    y, d = [p[0][0] - 1.0], [0.0]
    for i, (a, b) in enumerate(p):
        w = 0.0
        if i and abs(a - p[i - 1][0]) < 1e-3:
            w = abs(b - p[i - 1][1]) * draft
        elif i + 1 < len(p) and abs(a - p[i + 1][0]) < 1e-3:
            w = -abs(b - p[i + 1][1]) * draft
        y.append(max(a + w / 2, y[-1] + 1e-3))
        d.append(b)
    y.append(y[-1] + 1.0)
    d.append(0.0)
    return Side(*fillet(np.array(y), np.array(d), r_edge, r_root), x0, R)


def model_profile(name, H, rng):
    """(front, back, thickness) of a modelled blank with the scatter of real ones. Heights follow the cut depths, not
    the blade height, so only the top of the land moves with H."""
    m = DATA["profiles"][name]
    k = 1 + max(-0.03, min(0.03, rng.gauss(0, 0.012)))
    t = m["thickness"] * k
    a, b = (0.05, 0.025) if m.get("confidence", "high") == "high" else (0.10, 0.06)
    shift = [rng.gauss(0, a) for _ in range(2)]

    def vary(pts, dy):
        out, last = [], None
        for i, (y, d) in enumerate(pts):
            if last is not None and abs(y - last) < 1e-3:
                yy = out[-1][0]
            else:
                yy = y if i in (0, len(pts) - 1) else y + dy + rng.gauss(0, b)
            last = y
            out.append((yy, d * k))
        return [(max(yy, out[max(i - 1, 0)][0]), d) for i, (yy, d) in enumerate(out)]
    return vary(m["front"], shift[0]), vary(m["back"], shift[1]), t


def american_profile(H, rng):
    """American Lock blanks, measured on photos: one rounded groove in the front; in the back a land set back from the
    face, a ridge, a square groove and a flush bottom ledge."""
    t = rng.uniform(1.98, 2.10)
    land = t - rng.uniform(0.130, 0.178) * H
    y0, y1 = 2.38 + rng.gauss(0, 0.08), 4.10 + rng.gauss(0, 0.09)
    dep = rng.uniform(0.72, 1.0)
    if rng.random() < 0.65:  # round-nosed cutter
        a = np.linspace(-1, 1, 9)
        rr = ((y1 - y0) ** 2 / 4 + dep ** 2) / (2 * dep)
        ys = (y0 + y1) / 2 + a * (y1 - y0) / 2
        front = [(0, 0), *zip(ys, np.maximum(dep - rr + np.sqrt(np.maximum(rr * rr - (ys - (y0 + y1) / 2) ** 2, 0)), 0)), (H, 0)]
    else:
        s0, s1 = rng.uniform(0.2, 0.75), rng.uniform(0.1, 0.6)
        front = [(0, 0), (y0, 0), (y0 + s0, dep), (y1 - s1, dep), (y1, 0), (H, 0)]
    g0, g1, r1 = 1.0 + rng.gauss(0, 0.08), 2.52 + rng.gauss(0, 0.07), 4.36 + rng.gauss(0, 0.05)
    dg = rng.uniform(0.85, 1.08) * land
    w0, w1, w2 = (rng.uniform(0.03, 0.22) for _ in range(3))
    back = [(0, 0), (g0, 0), (g0 + w0, dg), (g1 - w1, dg), (g1, 0), (r1 - w2, 0), (r1, land), (H, land)]
    return front, back, t


def corners(points):
    """Number of corners along one face of a cross-section; a round floor counts as one curve between two corners."""
    q = np.array(points, float)
    q = q[np.r_[True, np.abs(np.diff(q, axis=0)).sum(1) > 1e-6]]
    d = np.diff(q, axis=0)
    turn = np.degrees(np.diff(np.arctan2(d[:, 1], d[:, 0])))
    n = 0
    for i, t in enumerate(turn):
        # Inside a round floor every turn goes the same way, towards the face, and its pieces are equally wide.
        inner = t < 0 and 0 < i < len(turn) - 1 and abs(d[i, 0] - d[i + 1, 0]) < 1e-6 and d[i, 0] > 1e-6
        n += int(abs(t) > 1 and not inner)
    return n


def random_profile(H, root_min, rng):
    """A plausible keyway: 0.10 to 0.18 blade heights thick at the cuts, the land set back by any share from either
    face, and below it ridges and grooves with steps, slopes, long ledges and round floors, 3 to 8 corners per face.
    A groove in one face lies opposite metal, so the web stays at least 0.55 mm."""
    grid = np.linspace(0, H, 160)
    for _ in range(400):
        cut, t = rng.uniform(0.10, 0.18) * H, rng.uniform(1.85, 2.25)
        share = rng.choice([0.0, 1.0, rng.random(), rng.random(), rng.uniform(0, 0.3), rng.uniform(0.7, 1.0)])
        lands = [v if v >= 0.06 else 0.0 for v in (share * (t - cut), (1 - share) * (t - cut))]
        t = cut + sum(lands)
        sides = []
        for land in lands:
            low = rng.uniform(0.80, 0.985) * root_min if land else rng.uniform(0.40, 0.98) * root_min
            pts, d = [(0.0, 0.0)], 0.0
            if rng.random() < 0.15:  # the bottom ledge is set back too
                d = rng.uniform(0.1, 0.5)
                pts = [(0.0, d)]
            y = rng.uniform(0.04, 0.34) * H
            for _ in range(rng.choice([1, 1, 1, 2, 2]) if not land else rng.choice([0, 1, 1, 1, 2])):  # grooves below the land
                room = low - y
                if room < 1.0:
                    break
                w = rng.uniform(0.7, min(3.4, room))
                g = rng.uniform(0.25, 1.15)
                kind = rng.random()
                if kind < 0.15:  # round floor
                    a = np.linspace(-1, 1, 7)
                    pts += [(y + (v + 1) / 2 * w, max(d, g * math.sqrt(max(1 - v * v, 0)))) for v in a]
                    d = 0.0
                else:
                    s0, s1 = (rng.choice([0.0, 0.05, rng.uniform(0.05, 0.45), rng.uniform(0.3, 0.9)]) * w * 0.55 for _ in range(2))
                    pts += [(y, d), (y + s0, g)]
                    if kind > 0.8 and w - s0 - s1 > 0.6:  # stepped floor
                        ym, g2 = y + s0 + rng.uniform(0.3, 0.7) * (w - s0 - s1), max(0.1, g + rng.uniform(-0.4, 0.4))
                        pts += [(ym, g), (ym, g2)]
                        g = g2
                    pts += [(y + w - s1, g)]
                    d = 0.0 if rng.random() < 0.8 else rng.uniform(0.05, 0.25)
                    pts += [(y + w, d)]
                y += w + rng.uniform(0.25, 1.6)
            y = min(y, low)
            run = rng.choice([0.0, 0.04, rng.uniform(0.1, 0.8), rng.uniform(0.4, 1.2)])
            a = max(pts[-1][0], low - run)
            pts += [(a, d), (max(a, low), land), (H, land)]
            sides.append([q for i, q in enumerate(pts) if i == 0 or q != pts[i - 1]])
        web = t - np.interp(grid, *zip(*sides[0])) - np.interp(grid, *zip(*sides[1]))
        if web.min() >= 0.55 and all(3 <= corners(p) <= 8 for p in sides):
            return (*sides, t)
    return model_profile("KW1", H, rng)


# ------------------------------------------------------------------ outlines
def _warp(rings, fx, fy):
    return [np.c_[fx(np.array(r)[:, 0]), fy(np.array(r)[:, 1])] for r in rings]


def model_outline(name, H, L, rng, nose=1.0):
    """Uncut outline of a modelled blank, stretched to height H and length L (BEST: bow to tip stop, with the nose
    beyond it scaled by nose), its bow and shoulder varied by a few percent. Returns (polygon, end of the straight back)."""
    rings = DATA["outlines"][name]
    r = np.array(rings[0])
    Hm = {"KW1": 8.509, "M1": 7.136, "BEST": 8.382}.get(name, 8.712)
    sx, sy = rng.uniform(0.96, 1.04), rng.uniform(0.965, 1.035)
    back = r[np.abs(r[:, 1]) < 0.02, 0].max()
    top = r[np.abs(r[:, 1] - Hm) < 0.02, 0].max()
    tip = 0.0 if name == "BEST" else r[:, 0].max()
    xa, xb = (-35.4, min(back, top) - 0.3) if name == "BEST" else (2.6, min(back, top) - 0.3)
    base = -35.48 if name == "BEST" else 0.0
    dx = L - tip

    def fx(x):
        head = (x - base) * sx
        blade = x - base + (np.clip(x, xa, xb) - xa) / (xb - xa) * (dx + base)
        blade = np.where((name == "BEST") & (x > 0), L + x * nose, blade)
        return np.where(x < base, head, blade)

    def fy(y):
        return np.where(y < 0, y * sy, np.where(y > Hm, H + (y - Hm) * sy, y * H / Hm))
    q = _warp(rings, fx, fy)
    p = Polygon(q[0], q[1:]).buffer(0)
    p = p if p.geom_type == "Polygon" else max(p.geoms, key=lambda g: g.area)
    return p, float(fx(np.array([back]))[0])


def round_corners(p, convex, concave):
    if concave > 0:
        p = p.buffer(concave, quad_segs=6).buffer(-concave, quad_segs=6)
    if convex > 0:
        p = p.buffer(-convex, quad_segs=6).buffer(convex, quad_segs=6)
    return p


def blade_blank(H, L, rng, american=False):
    """Uncut blade with a stamped tip: a slope from the cut edge to the nose and a bevel to the back."""
    apex = (rng.uniform(0.44, 0.58) if american else rng.uniform(0.30, 0.58)) * H
    nose = rng.uniform(0.15, 0.7) if american else rng.choice([rng.uniform(0.2, 0.8), rng.uniform(0.6, 2.2)])
    a, b = (math.tan(math.radians(rng.uniform(*v))) for v in (((42, 49), (44, 53)) if american else ((40, 52), (36, 56))))
    p = Polygon([(-3, 0), (L - apex / b, 0), (L, apex), (L - (H - apex) / a, H), (-3, H)]).buffer(-nose, quad_segs=8).buffer(nose, quad_segs=8)
    d = L - p.bounds[2]
    p = Polygon([(x + (d if x > L * 0.6 else 0.0), y) for x, y in p.exterior.coords])
    return p.union(box(-3, 0, L * 0.5, H)), L - apex / b + d - 0.3


# The makers whose factory keys have a bow of their own shape (makers_bow), by the first two letters of their types.
MAKERS = {"WR": "weiser", "AR": "arrow", "SA": "sargent", "CR": "corbin", "LW": "lockwood", "Y1": "yale", "Y2": "yale", "NA": "national"}
TITAN = float(os.environ.get("TITAN", "0.55"))  # share of Kwikset's 6-pin keys with the Titan's bow, not that of the KW1
OWN_BOW = float(os.environ.get("OWN_BOW", "0.65"))  # share of their keys that have it


def makers_bow(maker, H, rng):
    """Neck and bow of a factory key of one of MAKERS, or of Kwikset's 6-pin Titan, drawn after photos, with some scatter. Returns the
    same as neck_and_bow."""
    if maker == "national":  # Ilco's 1646: a shield with rounded sides, on a neck that flares towards the shoulder
        s, cy, step = rng.uniform(0.92, 1.06), H / 2 + rng.uniform(-0.3, 0.3), rng.uniform(6.4, 7.8)
        up = [(-30.6, 0), (-29.9, 4.8), (-27.8, 9.0), (-24.5, 10.2), (-21.1, 10.6), (-16.5, 10.0), (-11.9, 7.8)]
        bow = Polygon([(x * s, cy + y * s) for x, y in up] + [(x * s, cy - y * s) for x, y in up[:0:-1]]).buffer(-0.6).buffer(0.6)
        neck = Polygon([(-13 * s, cy - 7 * s), (-9.4, cy - 5.6), (-step - 0.6, -1.4), (-step, -1.4), (-step, 0), (0, 0), (0, H + rng.uniform(1.9, 2.7)),
                        (-7.6, H + 1.4), (-9.4, cy + 5.8), (-13 * s, cy + 7 * s)])
        body = round_corners(unary_union([bow, neck]), 0.25, 0.8).union(box(-0.5, 0, 0, H * 0.99)).difference(Point(-25.9 * s, cy).buffer(rng.uniform(2.1, 3.4), 24))
        return body, (bow.buffer(-rng.uniform(0.5, 1.0)) if rng.random() < 0.7 else None)
    cy, both = H / 2 + rng.uniform(-0.5, 0.5), True  # shoulders above and below the blade
    lobed = maker == "titan" or maker == "corbin" and rng.random() < 0.8 or maker == "sargent" and rng.random() < 0.4 or maker == "yale" and rng.random() < 0.1
    up, down, joint = rng.uniform(1.8, 3.0), rng.uniform(1.0, 2.8), rng.uniform(0.6, 2.2)
    if lobed:  # an oval across the key, and a lobe with a round hole at its end (Titan: with three corners)
        n, a, b, r = rng.uniform(3.5, 6.5), rng.uniform(24, 29), rng.uniform(13, 17), rng.uniform(5.3, 7.2)
        oval = round_corners(shp_scale(Point(-n - b / 2, cy).buffer(1, 32), b / 2, a / 2).union(box(-n - 0.62 * b, cy - 0.40 * a, -n - 0.38 * b, cy + 0.40 * a)), 1, 1)
        lobe = Point(-n - b - rng.uniform(-2.5, 1.0), cy).buffer(r, 32)
        bow = round_corners(oval.union(lobe), 0, rng.uniform(1.5, 5))
        x, w = lobe.centroid.x - rng.uniform(0, 1), rng.uniform(2.4, 3.6)
        hole = (Polygon([(x - 1.2 * w, cy), (x + 0.8 * w, cy - 1.25 * w), (x + 0.8 * w, cy + 1.25 * w)]).buffer(-0.5).buffer(0.5) if maker == "titan" else
                Point(x, cy).buffer(w, 5 if maker == "corbin" and rng.random() < 0.4 else 24))
    elif maker == "weiser":  # a wide rectangle and a small loop
        n, a, b, loop = rng.uniform(4.4, 6.6), rng.uniform(23.5, 29), rng.uniform(15.5, 18.5), rng.uniform(3.6, 5.2)
        x, w0, w1 = -n - b, rng.uniform(6.8, 8.4), rng.uniform(5.4, 6.8)
        bow = round_corners(box(x, cy - a / 2, -n, cy + a / 2), rng.uniform(1.2, 3.6), 0)
        bow = round_corners(bow.union(Polygon([(x + 1, cy - w0), (x + 1, cy + w0), (x - loop, cy + w1), (x - loop, cy - w1)])), 0.8, 0.8)
        hole = box(x - loop + 1.4, cy - w1 + 1.2, x + rng.uniform(-0.4, 0.4), cy + w1 - 1.2).buffer(-0.4).buffer(0.4)
    elif maker == "arrow":  # nearly square, with a lobe
        n, a, b, r = rng.uniform(4.0, 6.0), rng.uniform(20.5, 25), rng.uniform(12.5, 16.5), rng.uniform(4.9, 6.6)
        square = Polygon([(-n, cy - a / 2), (-n, cy + a / 2), (-n - b, cy + a * rng.uniform(0.40, 0.5)), (-n - b, cy - a * rng.uniform(0.40, 0.5))])
        lobe = Point(-n - b - rng.uniform(-0.5, 2.0), cy).buffer(r, 32)
        bow = round_corners(round_corners(square, rng.uniform(1.2, 3), 0).union(lobe), 0, rng.uniform(0.8, 3))
        hole = Point(lobe.centroid.x - rng.uniform(0, 1), cy).buffer(rng.uniform(2.3, 3.2), 24)
    elif maker in ("lockwood", "yale"):  # a disc, with a nub on the neck or a high shoulder above only
        n, r = rng.uniform(4.0, 6.0), rng.uniform(11.8, 13.6)
        c = -n - r + 0.8
        bow = Point(c, cy).buffer(r, 48)
        if maker == "yale":
            hole = Point(c - r + rng.uniform(6.2, 8.2), cy).buffer(rng.uniform(3.0, 4.3), 24)
        else:
            w, h = rng.uniform(4.2, 7.5), rng.uniform(6.0, 8.0)
            hole = Polygon([(c - 1.5, cy - h), (c - 1.5, cy + h), (c - 1.5 - w, cy + 0.6 * h), (c - 1.5 - w, cy - 0.6 * h)]).buffer(-0.8).buffer(0.8)
        both, down = False, 0.0
        joint = rng.uniform(1.5, 6)
    else:  # sargent (and others for its keyway): flared, widest near the blade, with a three-cornered or half-round hole
        n, a, b = rng.uniform(3.8, 6.8), rng.uniform(24, 28.5), rng.uniform(13.5, 18)
        f, s = a * rng.uniform(0.70, 0.92), rng.uniform(2.0, 5.0)
        bow = round_corners(Polygon([(-n, cy - 0.27 * a), (-n, cy + 0.27 * a), (-n - s, cy + a / 2), (-n - b, cy + f / 2), (-n - b, cy - f / 2), (-n - s, cy - a / 2)]),
                            rng.uniform(1.5, 3.5), 0)
        x, w, h = -n - b + rng.uniform(1.6, 2.6), rng.uniform(3.4, 5.2), rng.uniform(3.0, 4.6)
        hole = (Polygon([(x, cy - h), (x, cy + h), (x + w, cy + 0.6), (x + w, cy - 0.6)]).buffer(-0.5).buffer(0.5) if rng.random() < 0.6 else
                Point(x, cy).buffer(h, 24).intersection(box(x, -99, x + w, 99)))
        down = rng.uniform(0.8, 2.0)
    if both or maker == "lockwood" and rng.random() < 0.5:
        neck = round_corners(box(-n - 4, -down, 0, H + up), min(rng.uniform(0.1, 1.2), 0.45 * n), 0).union(box(-n - 1, 0.1 * H, 0, 0.9 * H))
        parts = [bow, neck]
    else:
        x, r = -rng.uniform(0.9, 2.2), rng.uniform(0.8, 1.3)
        parts = [bow, box(-n - 4, 0, 0, H), Point(x, H + rng.uniform(0.6, 1.8)).buffer(r, 12)]
        if maker == "yale":
            parts.append(Point(x - rng.uniform(-0.5, 0.8), -rng.uniform(0.0, 0.6)).buffer(0.9 * r, 12))
    body = round_corners(unary_union(parts), 0, joint).intersection(box(-99, -99, 0, 99)).union(box(-0.5, 0, 0, H * 0.99)).difference(hole)
    if body.geom_type != "Polygon":
        body = max(body.geoms, key=lambda g: g.area)
    return body, (bow.buffer(-rng.uniform(0.8, 1.8)) if rng.random() < 0.6 else None)


def neck_and_bow(H, rng, kind=None, end=0.0):
    """Neck and bow of the types without a model, the neck ending at x = end. Returns (polygon with holes, coined line
    to press into the bow)."""
    kind = kind or rng.choices(["round", "trapezoid", "rect", "kwikset", "schlage", "blob", "maker"], [31, 13, 25, 4, 4, 17, 6])[0]
    if kind == "maker":
        kind = rng.choice([*MAKERS.values()])
    if kind == "titan" or kind in MAKERS.values():
        return makers_bow(kind, H, rng)
    if kind in ("kwikset", "schlage"):
        p, _ = model_outline("KW1" if kind == "kwikset" else "SC1", H, 27.0, rng)
        return p.intersection(box(-99, -99, 0, 99)), None
    if kind == "american":  # wide at the blade, narrow at the far end, with a slot; a long or a short neck
        up, down = rng.uniform(0.22, 0.34) * H, 0.0
        n = rng.uniform(4.0, 5.6) if rng.random() < 0.45 else rng.uniform(8.8, 11.6)
        near, far, lb = rng.uniform(23.5, 26), rng.uniform(14.5, 17), rng.uniform(17.5, 20)
        cy = (H + up) / 2 + rng.uniform(-0.4, 0.4)
        bow = Polygon([(-n, cy - near / 2), (-n, cy + near / 2), (-n - lb, cy + far / 2), (-n - lb, cy - far / 2)])
        bow = round_corners(bow, rng.uniform(1.0, 2.0), 0)
        s, w = rng.uniform(1.9, 2.6), rng.uniform(3.6, 4.6)
        slot = Polygon([(-n - lb + s, cy - far / 2 + s + 0.4), (-n - lb + s + w, cy - far / 2 + s - 0.3), (-n - lb + s + w, cy + far / 2 - s + 0.3),
                        (-n - lb + s, cy + far / 2 - s - 0.4)]).buffer(-0.4).buffer(0.4)
        r1, r2 = rng.uniform(0.7, 1.6), rng.uniform(0.5, 1.6)
        neck = unary_union([round_corners(box(-n - 4, 0, end, H + up), r1, 0), box(-n - 4, 0, 0, H * 0.7)])
        body = round_corners(unary_union([bow, neck]), 0, min(r2, 0.4 * n))
        return body.difference(slot), bow.buffer(-rng.uniform(0.9, 1.4))
    style = rng.choices(["both", "top", "nubs"], [50, 32, 18])[0]
    n = rng.uniform(2.0, 6.5) if style != "top" else rng.uniform(2.5, 10.0)
    up = rng.uniform(0.10, 0.34) * H
    down = rng.uniform(0.08, 0.30) * H if style == "both" else 0.0
    cy = H / 2 + rng.uniform(-0.6, 0.6)
    if kind == "round":
        r = rng.uniform(11.5, 14.5)
        bow = shp_scale(Point(0, 0).buffer(r, 48), rng.uniform(0.92, 1.0), rng.uniform(0.95, 1.05))
        bow = translate(bow, -n - r + 0.8, cy)
        hole = Point(-n - 2 * r + rng.uniform(5.0, 7.5), cy + rng.uniform(-1, 1)).buffer(rng.uniform(2.2, 4.4), 24)
    elif kind == "trapezoid":
        a, b, lb = rng.uniform(20, 26), rng.uniform(13, 24), rng.uniform(17, 23)
        bow = round_corners(Polygon([(-n, cy - a / 2), (-n, cy + a / 2), (-n - lb, cy + b / 2), (-n - lb, cy - b / 2)]), rng.uniform(1.0, 4.0), 0)
        hole = Point(-n - lb + 5, cy).buffer(rng.uniform(1.9, 3.2), 24) if rng.random() < 0.6 else box(-n - lb + 2.5, cy - 4.5, -n - lb + 6.5, cy + 4.5).buffer(0.4)
    elif kind == "rect":
        a, lb = rng.uniform(18, 27), rng.uniform(17, 25)
        bow = round_corners(box(-n - lb, cy - a / 2, -n, cy + a / 2), rng.uniform(1.5, 8.0), 0)
        hole = Point(-n - lb + 4.5, cy).buffer(rng.uniform(1.9, 3.4), 24) if rng.random() < 0.7 else box(-n - lb + 2.5, cy - 3.8, -n - lb + 5.5, cy + 3.8).buffer(0.5)
    else:
        k, r0 = rng.randint(5, 9), rng.uniform(9.5, 13)
        c = -n - r0
        pts = [(c + r0 * rng.uniform(0.8, 1.2) * math.cos(2 * math.pi * i / k), cy + r0 * rng.uniform(0.8, 1.2) * math.sin(2 * math.pi * i / k)) for i in range(k)]
        bow = Polygon(pts).buffer(0).buffer(rng.uniform(1.5, 3.5), quad_segs=6)
        bow = bow if bow.geom_type == "Polygon" else bow.convex_hull
        hole = Point(c - r0 * 0.5, cy).buffer(rng.uniform(2.0, 3.0), 24)
    neck = box(min(-n - 3, bow.centroid.x), -down, 0, H + up)
    neck = round_corners(neck, min(rng.uniform(0.1, 1.2), 0.45 * n), 0).union(box(-n - 1, 0.1 * H, 0, 0.9 * H))
    parts = [bow, neck]
    if style == "nubs":  # Yale: round stops above and below a slim neck
        x, r = -rng.uniform(1.2, 3.0), rng.uniform(0.9, 1.4)
        slim = box(min(-n - 3, bow.centroid.x), 0, 0, H * rng.uniform(1.0, 1.06))
        parts = [bow, slim, Point(x, H + rng.uniform(0.3, 1.0)).buffer(r, 12), Point(x - rng.uniform(-0.5, 1.5), -rng.uniform(0.1, 0.5)).buffer(r * 0.8, 12)]
    body = round_corners(unary_union(parts), 0, rng.uniform(0.3, 2.0))
    body = body.intersection(box(-99, -99, 0, 99)).union(box(-0.5, 0, 0, H * 0.99))
    c, room = bow.centroid, body.buffer(-1.0)
    for f in (0, 0.2, 0.4, 0.6, 0.8, 1):  # keep the hole inside the bow
        h = translate(hole, (c.x - hole.centroid.x) * f, (c.y - hole.centroid.y) * f)
        if room.contains(h):
            break
    body = body.difference(h)
    if body.geom_type != "Polygon":
        body = max(body.geoms, key=lambda g: g.area)
    return body, (bow.buffer(-rng.uniform(0.8, 1.8)) if rng.random() < 0.5 else None)


def cutter(fam, rng):
    """(included angle, flat width) of the wheel that cut a key. Factory keys follow the maker's numbers. Copies are cut
    with whatever wheel the machine has: on photos, Schlage flats were 1.4 times the published width, American Lock
    flats 1.25 times, and Kwikset slopes a tenth flatter."""
    angle, flat = fam.cutter_angle, fam.flat
    if rng.random() < 0.6:
        angle += rng.uniform(-6, 12)
        wide = {"SC": (0.95, 1.9), "AM": (1.0, 1.5), "KW": (0.8, 1.05)}.get(fam.name[:2], (0.85, 1.5))
        flat *= rng.uniform(*wide)
    return angle, min(flat, 0.6 * fam.spacing)


def cut_zone(fam, bitting, L, H, angle=None, flat=None, start=0.0):
    """What the cutter removes: a flat with slopes at every cut. It leaves the shoulder, which ends at x = start, alone."""
    slope = 1.0 / math.tan(math.radians((angle or fam.cutter_angle) / 2))
    top = H + 12.0
    v = []
    for i, code in enumerate(bitting):
        x, r = fam.cut_x(i, L), fam.root_height(code)
        w = (flat or fam.flat) / 2
        v.append(Polygon([(x - w, r), (x + w, r), (x + w + (top - r) / slope, top), (x - w - (top - r) / slope, top)]))
    return unary_union(v).intersection(box(start, 0, FAR, FAR))


# ------------------------------------------------------------------ the key
class Key:
    """A cut key: outline P (shapely, mm), front and back Side, thickness t, height H, blade length L and names."""

    def z(self, side, x, y):
        """Height (z) of the surface of one side, +1 front or -1 back."""
        s = self.front if side > 0 else self.back
        return side * (self.t / 2 - s.depth(x, y))

    def cut_depth(self, side):
        """Set-back of one side where the cuts are."""
        s = self.front if side > 0 else self.back
        return float(np.interp(self.y_cut, s.y, s.d))


def blade_height(H, rng):
    """Blade height of real blanks around the published one: most within 1%, some up to 4% taller."""
    return H * (1 + (rng.uniform(-0.01, 0.01) if rng.random() < 0.78 else rng.uniform(0.01, 0.04)))


def design(fam, bitting, rng, wear=0.0):
    """Key of a family (its blade_h already final) with the profile and outline its blanks have."""
    k, n, H = Key(), fam.name, fam.blade_h
    c = CATALOG.get(n, {})
    root_min = min(fam.root_height(d) for d in fam.depths)
    brand = "KW" if n.startswith("KW") else "SC" if n.startswith("SC") else n
    name = None
    if brand == "KW":
        name = "KW1"
    elif brand == "SC":
        name = rng.choice(["SC-C", "SC-C2", "SC-C2"]) if rng.random() < 0.75 else rng.choice(["SC-E", "SC-F", *SCHLAGE_OTHERS])
    elif n == "M1":
        name = "M1"
    elif n == "BEST7":
        name = rng.choices(["BEST-A", "BEST-B", "BEST-C", "BEST-FM"], [55, 15, 15, 15])[0]
    draw = rng.random()
    for key, share in MEASURED.get(n, ()):
        if name is None and draw < share:
            name = key
        draw -= share
    if name:
        f, b, t = model_profile(name, H, rng)
    elif n in ("AM", "AM5"):
        name = "american"
        f, b, t = american_profile(H, rng)
    else:
        name = "generated"
        f, b, t = random_profile(H, root_min, rng)
    # Length from the shoulder to the tip (from the bow to the tip stop where cuts are measured from the tip).
    if fam.stop == "tip":
        L = rng.uniform(32.8, 35.5) if n == "BEST7" else fam.blade_len + rng.uniform(1.0, 6.0)
    elif c.get("blade_len"):
        L = c["blade_len"] * IN + max(-0.4, min(0.4, rng.gauss(0, 0.15)))
    else:
        L = fam.first_cut + (fam.pins - 1) * fam.spacing + rng.uniform(*GENERIC_TAIL)
    coin = None
    copy = brand in ("KW", "SC", "AM", "AM5") and rng.random() < OFF_BRAND
    titan = n == "KW10" and not copy and rng.random() < TITAN
    if brand in ("KW", "SC", "M1", "BEST7") and not copy and not titan:
        model = {"KW": "KW1", "M1": "M1", "BEST7": "BEST"}.get(brand, n)
        nose = c["nose"] * IN / DATA_NOSE + rng.uniform(-0.05, 0.05) if c.get("nose") else 1.0
        blank, back_end = model_outline(model, H, L, rng, nose)
        style = {"KW": "kwikset", "SC": "schlage", "M1": "master", "BEST7": "best"}[brand]
    else:
        american = n in ("AM", "AM5")
        blade, back_end = blade_blank(H, L, rng, american)
        american = american and not copy
        style = "american" if american else "titan" if titan else MAKERS[n[:2]] if n[:2] in MAKERS and rng.random() < OWN_BOW else "generic"
        # The cuts of American Lock keys keep their distance from the tip; the neck of other makers' blanks may end early or late.
        end = rng.uniform(-0.3, 0.36) * H if american and rng.random() < 0.3 else 0.0
        k.shoulder = end
        head, coin = neck_and_bow(H, rng, None if style == "generic" else style, end)
        blank = unary_union([blade.intersection(box(min(0.0, end) - 0.2, -1, 99, 99)), head]).buffer(1e-3, join_style=2).buffer(-1e-3, join_style=2)
    if c.get("shoulder_ahead") and rng.random() < 0.8:  # some blanks have it level with the other shoulder
        k.ahead = c["shoulder_ahead"] * IN
        top = max(blank.intersection(LineString([(-0.3, H / 2), (-0.3, FAR)])).bounds[3], 1.15 * H)
        blank = blank.union(box(-0.4, H / 2, k.ahead, top))
    blank = round_corners(blank, 0, rng.uniform(0.05, 0.4))
    if blank.geom_type != "Polygon":
        blank = max(blank.geoms, key=lambda g: g.area)
    P = blank.difference(cut_zone(fam, bitting, L, H, *cutter(fam, rng), getattr(k, "ahead", 0.0)))
    if n == "NA5" and rng.random() < 0.6:  # factory keys have no ridges between the cuts
        for i in range(fam.pins - 1):
            P = P.difference(box(fam.cut_x(i, L), max(fam.root_height(d) for d in bitting[i:i + 2]), fam.cut_x(i + 1, L), FAR))
    r = max(wear, rng.choice([0.0, 0.02, 0.05]))
    if r > 0:  # wear rounds the peaks and, less, the roots
        P = P.buffer(-r, quad_segs=4).buffer(r, quad_segs=4)
        P = P.buffer(0.6 * r, quad_segs=4).buffer(-0.6 * r, quad_segs=4)
    if P.geom_type != "Polygon":
        P = max(P.geoms, key=lambda g: g.area)
    P = P.simplify(0.002)
    # Cutter run-out: the deepest groove ends 3 to 9 mm behind the shoulder; the two faces are milled separately.
    top = max(max(d for _, d in f), max(d for _, d in b), 0.3)
    sides = []
    for pts in (f, b):
        R = math.exp(rng.uniform(math.log(14), math.log(46)))
        deep = max(max(d for _, d in pts), 0.2)
        end = -rng.uniform(3.2, 8.2) if style != "best" else -rng.uniform(-0.2, 1.4)
        x0 = min(end + math.sqrt(2 * R * deep), 2.6 if style != "best" else 9.0)
        sides.append(make_side(pts, H, rng, x0, R, math.tan(math.radians(rng.uniform(2, 7))), rng.uniform(0.03, 0.10), rng.uniform(0.02, 0.10),
                               rng.uniform(0.02, 0.5), rng.uniform(0.0, 0.5)))
    k.front, k.back = sides
    k.P, k.blank, k.t, k.H, k.L = P, blank, t, H, L
    k.back_end, k.coin, k.profile, k.style, k.top = back_end, coin, name, style, top
    k.y_cut = (min(fam.root_height(d) for d in bitting) + H) / 2
    k.tip_x = P.bounds[2]
    c = np.array(P.exterior.coords)
    k.tip_y = float(np.median(c[c[:, 0] > k.tip_x - 0.02, 1]))
    k.thickness_at_cuts = t - k.cut_depth(1) - k.cut_depth(-1)
    h = max(P.interiors, key=lambda r: Polygon(r).area) if P.interiors else None
    hc = Polygon(h).centroid if h is not None else Point(P.bounds[0] + 4, H / 2)
    k.hole = (hc.x, hc.y, math.sqrt(Polygon(h).area / math.pi) if h is not None else 2.0)
    # Edges: (width, drop, burr) of the bevel along the cuts of either face, and (width, drop) of the stamped outline.
    # Fresh cuts are nearly sharp, some are deburred wider, and the cutter leaves a burr on the face it comes out of.
    k.edge = {1: None, -1: None, "blank": (rng.uniform(0.08, 0.28), rng.uniform(0.05, 0.16))}
    burr = rng.choice([1, -1]) if rng.random() < 0.35 else 0
    for side in (1, -1):
        w = rng.uniform(0.10, 0.24) if rng.random() < 0.12 else rng.uniform(0.012, 0.065)
        k.edge[side] = (w, w * rng.uniform(0.6, 1.0), rng.uniform(0.5, 1.0) if side == burr else 0.0)
    k.burr_phase = [rng.uniform(0, 6.3) for _ in range(3)]
    return k


def landmarks(k):
    """As specs.landmarks: shoulder at the cut edge and at the back, end of the straight back, tip."""
    x = getattr(k, "shoulder", 0.0)
    return {"shoulder_bit": (x + getattr(k, "ahead", 0.0), k.H), "shoulder_back": (x, 0.0), "back_tip": (k.back_end - 0.2, 0.0), "tip": (k.tip_x, k.tip_y)}


# ------------------------------------------------------------------ edges seen in a photo
def subdivide(ring, sides, lines=()):
    """Points of a closed ring with extra points wherever the depth of either side bends along an edge, and where it
    crosses lines given as (axis, value)."""
    a = np.asarray(ring, float)[:-1]
    u = np.roll(a, -1, axis=0) - a

    def ordered(e, t):
        e, t = np.concatenate(e), np.concatenate(t)
        o = np.lexsort((t, e))
        e, t = e[o], t[o]
        keep = np.r_[True, (np.diff(e) != 0) | (np.diff(t) > 1e-9)]
        return e[keep], t[keep]

    e, t = [np.arange(len(a))], [np.zeros(len(a))]
    with np.errstate(divide="ignore", invalid="ignore"):
        for ax, v in [*((1, s.y) for s in sides), *((0, s.cx) for s in sides), *((a, np.array([v])) for a, v in lines)]:
            q = (v[None] - a[:, ax:ax + 1]) / u[:, ax:ax + 1]
            i, j = np.nonzero((q > 1e-9) & (q < 1 - 1e-9))
            e.append(i)
            t.append(q[i, j])
    e, t = ordered(e, t)
    p = a[e] + t[:, None] * u[e]
    # Between those points the depth is linear, so where a cutter leaves the face follows from its two ends.
    q = np.roll(p, -1, axis=0)
    t1 = np.where(np.roll(e, -1) == e, np.roll(t, -1), 1.0)
    ee, tt = [e], [t]
    for s in sides:
        r0, r1 = s.raw(p[:, 0], p[:, 1]), s.raw(q[:, 0], q[:, 1])
        i = np.nonzero((r0 * r1 < 0) & (np.abs(r0) < FAR / 2) & (np.abs(r1) < FAR / 2))[0]
        ee.append(e[i])
        tt.append(t[i] + (t1[i] - t[i]) * r0[i] / (r0[i] - r1[i]))
    e, t = ordered(ee, tt)
    return a[e] + t[:, None] * u[e]


def edge_curve(k, poly, side, step=0.6):
    """The outline of poly as it lies on the surface of one side: closed curve of (x, y, z)."""
    r = poly.exterior.segmentize(step).coords
    p = subdivide(np.array(r), (k.front, k.back))
    return np.c_[p, k.z(side, p[:, 0], p[:, 1])]


def blade_part(k):
    p = k.P.intersection(box(0, -99, 999, 99))
    return p if p.geom_type == "Polygon" else max(p.geoms, key=lambda g: g.area)


# ------------------------------------------------------------------ mesh
BLANK, MILLED, CUT, RIM = 0, 1, 2, 3  # material slots: stamped faces, milled faces, cut walls, stamped walls


def _clip(poly, val):
    """Part of a convex polygon where the values given at its corners, linear in between, are positive."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q, a, b = poly[i], poly[(i + 1) % n], val[i], val[(i + 1) % n]
        if a >= 0:
            out.append(p)
        if a * b < 0:
            s = a / (a - b)
            out.append((p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])))
    return out


def _cells(s, xmax):
    """Flat facets of one milled side: polygons with (depth, d/dx, d/dy) of their plane and what the shading needs."""
    cols = [(s.cx[i], s.cx[i + 1], s.cl[i], s.cl[i + 1]) for i in range(len(s.cx) - 1)] + [(s.x0, xmax, 0.0, 0.0)]
    polys, plane, tilt = [], [], []
    for j in range(len(s.y) - 1):
        y0, y1, d0, d1 = s.y[j], s.y[j + 1], s.d[j], s.d[j + 1]
        if d0 <= 1e-9 and d1 <= 1e-9:
            continue
        gy = (d1 - d0) / (y1 - y0)
        for xa, xb, la, lb in cols:
            v = (d0 - la, d0 - lb, d1 - lb, d1 - la)
            if max(v) <= 1e-7:
                continue
            q = [(xa, y0), (xb, y0), (xb, y1), (xa, y1)]
            if min(v) < 0:
                q = _clip(q, v)
                if len(q) < 3:
                    continue
            polys.append(q)
            gx = (la - lb) / (xb - xa)
            plane.append((d0 - la - gx * xa - gy * y0, gx, gy))
            tilt.append((y0, y1, s.a0[j], s.a1[j]))
    return polys, np.array(plane), np.array(tilt)


def _polygons(rings):
    """Shapely polygons from lists of corners, all at once."""
    n = [len(r) for r in rings]
    return shapely.polygons(shapely.linearrings(np.concatenate([np.asarray(r, float) for r in rings]), indices=np.repeat(np.arange(len(n)), n)))


def _triangles(geoms):
    """Counter-clockwise triangles (n, 3, 2) of polygons and the index of the polygon each came from."""
    parts, i0 = shapely.get_parts(np.asarray(geoms, dtype=object), return_index=True)
    ok = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) > 1e-9)
    parts, i0 = parts[ok], i0[ok]
    if not len(parts):
        return np.zeros((0, 3, 2)), np.zeros(0, int)
    tri, i1 = shapely.get_parts(shapely.constrained_delaunay_triangles(parts), return_index=True)
    c = shapely.get_coordinates(tri).reshape(-1, 4, 2)[:, :3]
    a, b = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    c[area < 0] = c[area < 0][:, ::-1]
    ok = np.abs(area) > 1e-10
    return c[ok], i0[i1][ok]


def mesh(k):
    """Triangles of the key: vertices (n, 3, 3), normals (n, 3, 3) and material slot per triangle. Every edge of the
    outline has a small bevel, shaded round; the outline itself is exact."""
    t, xmax = k.t, k.tip_x + 1.0
    zone = box(0.05, 0.30 * k.H, 999, 99)  # fresh cuts have finer edges than the stamped outline
    # One set of outline points for the faces, their bevels and the walls, so that these meet everywhere.
    P = Polygon(*(lambda r: (r[0], r[1:]))([subdivide(r.coords, (k.front, k.back), ((0, 0.05), (1, 0.30 * k.H))) for r in (k.P.exterior, *k.P.interiors)]))
    wb = k.edge["blank"]
    rest = P.buffer(-wb[0], join_style=2, mitre_limit=2).difference(zone)
    line = P.boundary
    old_edge = k.blank.boundary.buffer(0.1, quad_segs=2)
    for g in (line, old_edge, zone):
        shapely.prepare(g)
    V, N, M = [], [], []

    def turn_down(q, sgn):
        """1 where the edge is bevelled, down to -1 where a burr stands up."""
        b = k.edge[sgn][2]
        if not b:
            return np.ones(q.shape[:-1])
        x, y = q[..., 0], q[..., 1]
        a = sum(np.sin(f * x + g * y + p) for f, g, p in zip((7.0, 17.0, 41.0), (5.0, -13.0, 29.0), k.burr_phase)) / 3
        return np.where(shapely.contains_xy(zone, x, y), 1 - b * np.clip(1.0 + 1.6 * a, 0, 2), 1.0)

    def drop(q, sgn):
        """Bevel height at outline points of one face."""
        return np.where(shapely.contains_xy(zone, q[..., 0], q[..., 1]), k.edge[sgn][1], wb[1]) * turn_down(q, sgn)

    for sgn, s in ((1, k.front), (-1, k.back)):
        inner = unary_union([P.buffer(-k.edge[sgn][0], join_style=2, mitre_limit=2).intersection(zone), rest]).buffer(1e-6)
        ring = P.difference(inner)
        shapely.prepare(inner)
        polys, plane, tilt = _cells(s, xmax) if s.milled else ([], np.zeros((0, 3)), np.zeros((0, 4)))
        cells = _polygons(polys) if polys else np.zeros(0, object)
        flat = P.difference(shapely.union_all(cells)) if polys else P
        geoms = np.append(cells, flat)
        plane = np.vstack([plane, [0.0, 0.0, 0.0]])
        tilt = np.vstack([tilt, [-9.0, 9.0, 0.0, 0.0]])
        inside = shapely.contains_properly(inner, geoms)
        core = np.where(inside, geoms, shapely.intersection(geoms, inner))
        rim = shapely.intersection(geoms[~inside], ring)
        rim_id = np.nonzero(~inside)[0]
        for part, ids, is_rim in ((core, np.arange(len(geoms)), False), (rim, rim_id, True)):
            c, i = _triangles(part)
            if not len(c):
                continue
            i = ids[i]
            x, y = c[..., 0], c[..., 1]
            pl, tl = plane[i], tilt[i]
            depth = pl[:, :1] + pl[:, 1:2] * x + pl[:, 2:] * y
            # Slopes for shading: along y the piece's own angles, along x the true arc.
            ty = tl[:, 2:3] + (tl[:, 3:] - tl[:, 2:3]) * np.clip((y - tl[:, :1]) / (tl[:, 1:2] - tl[:, :1]), 0, 1)
            dx = np.clip(s.x0 - x, 0, 0.95 * s.R)
            gx = np.where(i[:, None] == len(geoms) - 1, 0.0, dx / np.sqrt(s.R ** 2 - dx ** 2))
            n = np.stack([gx, np.tan(np.clip(ty, -1.52, 1.52)), np.ones_like(x)], -1)
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            z = t / 2 - np.maximum(depth, 0.0)
            if is_rim:
                on = shapely.distance(shapely.points(c.reshape(-1, 2)), line).reshape(x.shape) < 2e-5
                e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
                det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
                f = on.astype(float)
                f1, f2 = f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]
                g = np.stack([(f1 * e2[:, 1] - f2 * e1[:, 1]), (f2 * e1[:, 0] - f1 * e2[:, 0])], -1) / np.where(np.abs(det) < 1e-12, 1, det)[:, None]
                gl = np.linalg.norm(g, axis=1, keepdims=True)
                g = np.where(gl > 1e-6, g / np.maximum(gl, 1e-6), 0.0)
                lean = 1.15 * turn_down(c, sgn)[..., None]
                m = n * np.cos(lean)
                m[..., :2] += g[:, None] * np.sin(lean)
                m /= np.linalg.norm(m, axis=-1, keepdims=True)
                n = np.where((on & (gl > 1e-6))[..., None], m, n)
                z = z - np.where(on, drop(c, sgn), 0.0)
                fresh = shapely.contains_xy(zone, x.mean(1), y.mean(1)) & ~shapely.contains_xy(old_edge, x.mean(1), y.mean(1))
                mat = np.where(fresh, CUT, np.where(i == len(geoms) - 1, BLANK, MILLED))
            else:
                mat = np.where(i == len(geoms) - 1, BLANK, MILLED)
            v = np.dstack([c, sgn * z])
            n = n * [1, 1, sgn]
            if sgn < 0:
                v, n = v[:, ::-1], n[:, ::-1]
            V.append(v)
            N.append(n)
            M.append(mat)
    # Side walls, between the two surfaces less their bevels.
    core_blank = k.blank.buffer(-0.04)
    for hole, r in [(False, P.exterior), *((True, r) for r in P.interiors)]:
        c = np.array(r.coords)
        if not r.is_ccw:
            c = c[::-1]
        a = c[:-1]
        b = np.roll(a, -1, axis=0)
        u = b - a
        ln = np.linalg.norm(u, axis=1)
        ok = ln > 1e-7
        a, b, u, ln = a[ok], b[ok], u[ok], ln[ok]
        out = np.c_[u[:, 1], -u[:, 0]] / ln[:, None]
        if hole:
            out = -out
        pv, nx = np.roll(out, 1, axis=0), np.roll(out, -1, axis=0)
        na = np.where((np.sum(pv * out, 1) > 0.80)[:, None], pv + out, 2 * out)
        nb = np.where((np.sum(nx * out, 1) > 0.80)[:, None], nx + out, 2 * out)
        na /= np.linalg.norm(na, axis=1, keepdims=True)
        nb /= np.linalg.norm(nb, axis=1, keepdims=True)
        za, zb = k.z(1, *a.T) - drop(a, 1), k.z(1, *b.T) - drop(b, 1)
        ya, yb = k.z(-1, *a.T) + drop(a, -1), k.z(-1, *b.T) + drop(b, -1)
        m = (a + b) / 2
        cut = shapely.contains_xy(core_blank, m[:, 0], m[:, 1]) & (m[:, 0] > 0.02)
        q = [np.c_[a, ya], np.c_[b, yb], np.c_[b, zb], np.c_[a, za]]
        nn = [np.c_[na, 0 * ln], np.c_[nb, 0 * ln], np.c_[nb, 0 * ln], np.c_[na, 0 * ln]]
        for idx in ((0, 1, 2), (0, 2, 3)):
            idx = idx[::-1] if hole else idx
            V.append(np.stack([q[i] for i in idx], 1))
            N.append(np.stack([nn[i] for i in idx], 1))
            M.append(np.where(cut, CUT, RIM))
    V, N, M = np.concatenate(V), np.concatenate(N), np.concatenate(M).astype(np.int32)
    g = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    bad = (N * g[:, None]).sum(-1).min(1) < 0.1  # slivers: shade them by their own plane
    N[bad] = g[bad, None]
    return V, N, M
