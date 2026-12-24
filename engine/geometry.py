"""2D key outline generation (pure Python, shapely). Units: mm, key frame (see specs.py)."""
import math
import os
import random

import numpy as np
from shapely.affinity import scale as shp_scale, translate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from specs import Family, TIP_END


def random_bitting(f: Family, rng: random.Random):
    b = [rng.choice(f.depths)]
    while len(b) < f.pins:
        d = rng.choice(f.depths)
        if abs(d - b[-1]) <= f.macs:
            b.append(d)
    return b


def top_edge(f: Family, bitting, x, blade_len=None):
    """Bitting-edge height above the blade back at x (mm from shoulder), ideal cutter."""
    slope = 1.0 / math.tan(math.radians(f.cutter_angle / 2))
    y = f.blade_h
    for i, code in enumerate(bitting):
        r = f.root_height(code)
        y = min(y, r + max(0.0, abs(x - f.cut_x(i, blade_len)) - f.flat / 2) * slope)
    return y


def blade_polygon(f: Family, bitting, blade_len, tip_style):
    H, L = f.blade_h, blade_len
    lo, hi = TIP_END
    slope = 1.0 / math.tan(math.radians(f.cutter_angle / 2))
    last = f.cut_x(f.pins - 1, L)
    # The tip ramp descends from the bitting edge to the tip end face.
    tip_top = hi * H
    ramp_dx = (H - tip_top) / max(slope, 0.6)
    x_ramp = max(last + f.flat / 2 + 0.2, L - ramp_dx)
    xs = np.linspace(0.0, x_ramp, 900)
    pts = [(x, top_edge(f, bitting, x, L)) for x in xs]
    y_at_ramp = pts[-1][1]
    pts.append((L, min(tip_top, y_at_ramp)))
    if tip_style == "round":
        pts.append((L, lo * H))
        pts.append((L - 1.0, 0.0))
    else:
        pts.append((L, lo * H))
        pts.append((L - 0.6, 0.0))
    return Polygon([(0.0, 0.0)] + pts)


# REAL_SHAPE=p: with probability p a key is drawn with the shapes measured on photos of real keys: a
# pointed tip with a long back bevel, American Lock necks with rounded corners and fillets, and (in
# render.py) wide grooves that taper out toward the bow. 0 keeps the shapes of the earlier render sets.
REAL_SHAPE = float(os.environ.get("REAL_SHAPE", 0.0))


def real_tip(f: Family, bitting, L, rng: random.Random):
    """Blade outline with a real key's tip; returns (polygon, height of the point, back bevel length)."""
    H = f.blade_h
    apex, half = rng.uniform(0.30, 0.56) * H, rng.uniform(0.0, 0.12) * H
    bevel = min(rng.uniform(1.0, 3.8), (apex - half) / 0.5)
    last = f.cut_x(f.pins - 1, L)
    x_ramp = min(max(last + f.flat / 2 + 0.2, L - (H - apex - half) / rng.uniform(0.7, 1.3)), L - 0.05)
    pts = [(x, top_edge(f, bitting, x, L)) for x in np.linspace(0.0, x_ramp, 900)]
    pts += [(L, min(apex + half, pts[-1][1])), (L, min(apex - half, pts[-1][1] - 0.05)), (L - bevel, 0.0)]
    return Polygon([(0.0, 0.0)] + pts), apex, bevel


# Upper half outlines (distance from the neck, height above the head's axis; mm) of the head Kwikset-style
# blanks share (six sides, three spokes) and the stepped one of Schlage-style blanks.
KWIKSET3 = [(0.0, 8.5), (1.2, 11.0), (13.5, 11.7), (24.0, 3.4), (24.3, 2.4)]
SCHLAGE5 = [(0.0, 6.7), (2.8, 6.9), (2.9, 9.0), (5.8, 9.2), (5.9, 11.0), (7.8, 11.2), (7.9, 12.0), (9.0, 13.2), (12.6, 13.2),
            (13.8, 11.8), (14.0, 7.2), (20.8, 4.4)]


def head_polygon(f: Family, style, rng: random.Random, real=False):
    """Head (bow) shape on the x<0 side. Returns (polygon, hole_center)."""
    H = f.blade_h
    cy = H / 2
    neck_len = rng.uniform(2.0, 3.5)
    neck = box(-neck_len - 4.0, -rng.uniform(0.3, 1.0), 0.0, H + rng.uniform(0.8, 1.6))
    if style == "american":
        # American Lock padlock keys: a neck flush with the blade back and about 1.28 blade heights
        # tall runs up to about 11 mm (long-neck keys for shrouded padlocks) before it steps down to
        # the blade at the shoulder, where the cuts are measured from; then a trapezoid bow with a slot.
        neck_len = rng.uniform(1.5, 11.0)
        neck_h = H * rng.uniform(1.22, 1.32)
        neck = box(-neck_len - 1.0, 0.0, 0.0, neck_h)
        lb, w_near, w_far = rng.uniform(17, 22), rng.uniform(15, 19), rng.uniform(24, 28)
        cy = neck_h / 2 + rng.uniform(-0.5, 0.5)
        x_near, x_far = -neck_len, -neck_len - lb
        shape = Polygon([(x_near, cy - w_near / 2), (x_far + 2.5, cy - w_far / 2), (x_far, cy - w_far / 2 + 2.5),
                         (x_far, cy + w_far / 2 - 2.5), (x_far + 2.5, cy + w_far / 2), (x_near, cy + w_near / 2)])
        shape = shape.buffer(-1.0, join_style=1).buffer(1.0, join_style=1)
        hole = (x_far + rng.uniform(4.0, 5.5), cy)
        if real:
            # Stamped blanks: a rounded corner where the neck ends, large fillets between the neck and the
            # bow, a neck of varying height, and sometimes a scoop that leaves a hump before the step.
            neck_h = H * rng.uniform(1.10, 1.34)
            neck = box(-neck_len - 1.0, 0.0, 0.0, neck_h)
            if neck_len > 3.5 and rng.random() < 0.35:
                a = rng.uniform(0.3, 0.5) * (neck_len - 1.0)
                scoop = shp_scale(Point(0, 0).buffer(1.0, 48), a, rng.uniform(0.6, 2.2))
                neck = neck.difference(translate(scoop, -neck_len + a * rng.uniform(0.6, 1.0), neck_h))
            r = rng.uniform(0.3, 1.3)
            neck = unary_union([neck.buffer(-r, join_style=1).buffer(r, join_style=1), box(-neck_len - 1.0, 0.0, 0.0, H * 0.8)])
            r = min(rng.uniform(0.4, 3.5), 0.45 * neck_len)
            shape = unary_union([shape, neck]).buffer(r, join_style=1).buffer(-r, join_style=1)
    elif style == "schlage":
        w = rng.uniform(20, 23)
        x0 = -neck_len - rng.uniform(14, 17)
        body = box(x0, cy - w / 2, -neck_len, cy + w / 2).buffer(1.0, join_style=1)
        wing_x = rng.uniform(0.35, 0.6)
        wx0 = x0 + (-neck_len - x0) * wing_x
        wings = box(wx0 - 2.5, cy - w / 2 - 1.6, wx0 + 2.5, cy + w / 2 + 1.6).buffer(0.4, join_style=1)
        bow = Polygon([(x0 + 1, cy - 6.5), (x0 - 7.5, cy - 3.5), (x0 - 7.5, cy + 3.5), (x0 + 1, cy + 6.5)]).buffer(1.5, join_style=1)
        shape = unary_union([body, wings, bow])
        hole = (x0 - 3.5, cy)
    elif style == "kwikset":
        w = rng.uniform(22, 25)
        x0 = -neck_len - rng.uniform(17, 20)
        body = Point(0, 0).buffer(1.0, 96)
        body = shp_scale(body, (-neck_len - x0) / 2, w / 2)
        body = translate(body, (x0 + (-neck_len)) / 2, cy)
        flat = box(x0 - 1, cy - w / 2 - 1, -neck_len, cy + w / 2 + 1).intersection(
            box(x0 + 2.0, cy - w / 2, -neck_len, cy + w / 2))
        shape = unary_union([body, flat.buffer(1.5, join_style=1).intersection(body.buffer(0.8))])
        hole = (x0 + 4.0, cy)
    elif style in ("kwikset3", "schlage5"):  # the two common house-key heads as measured on photos
        s = rng.uniform(0.93, 1.06)
        half = KWIKSET3 if style == "kwikset3" else SCHLAGE5
        half = [(-neck_len - s * d, s * y * rng.uniform(0.98, 1.02)) for d, y in half]
        shape = Polygon([(x, cy + y) for x, y in half] + [(x, cy - y) for x, y in reversed(half)])
        r = rng.uniform(0.3, 0.8) if style == "schlage5" else rng.uniform(1.0, 2.0)
        shape = shape.buffer(-r, join_style=1).buffer(2 * r, join_style=1).buffer(-r, join_style=1)
        hole = (-neck_len - s * 17.0, cy, s)
    elif style == "round":
        r = rng.uniform(9, 13)
        shape = Point(-neck_len - r + 0.5, cy).buffer(r, 96)
        hole = (-neck_len - 2 * r + 4.5, cy)
    elif style == "rect":
        w, l = rng.uniform(16, 26), rng.uniform(15, 24)
        shape = box(-neck_len - l, cy - w / 2, -neck_len + 0.5, cy + w / 2).buffer(rng.uniform(1, 5), join_style=1)
        hole = (-neck_len - l + 4.0, cy)
    else:  # "blob": smoothed random polygon
        n = rng.randint(5, 9)
        r0 = rng.uniform(9, 13)
        c = (-neck_len - r0, cy)
        pts = [(c[0] + r0 * rng.uniform(0.75, 1.2) * math.cos(2 * math.pi * k / n),
                c[1] + r0 * rng.uniform(0.75, 1.2) * math.sin(2 * math.pi * k / n)) for k in range(n)]
        shape = Polygon(pts).buffer(rng.uniform(1.5, 3.5), join_style=1)
        hole = (c[0] - r0 * 0.55, cy)
    if real and style != "american":  # the rounded bows reach past the neck: keep a neck before the shoulder
        dx = -neck_len - shape.bounds[2]
        shape, hole = translate(shape, dx), (hole[0] + dx, *hole[1:])
        neck = neck.union(box(shape.centroid.x, 0.0, 0.0, H))
    head = unary_union([shape, neck])
    return head, hole


def key_outline(f: Family, bitting, rng: random.Random, head_style=None, wear=0.0):
    blade_len = f.blade_len + rng.uniform(-0.7, 0.7)
    if f.stop != "tip":
        blade_len = max(blade_len, f.cut_x(f.pins - 1) + f.flat / 2 + 1.5)
    tip_style = rng.choice(["round", "sharp"])
    head_style = head_style or rng.choice(["schlage", "kwikset", "round", "rect", "blob"])
    real_rng = random.Random(repr((f.name, tuple(bitting), round(blade_len, 6))))  # own stream
    real = real_rng.random() < REAL_SHAPE
    tip = None
    if real:
        blade, *tip = real_tip(f, bitting, blade_len, real_rng)
    else:
        blade = blade_polygon(f, bitting, blade_len, tip_style)
    head, hole_c = head_polygon(f, head_style, rng, real)
    # Head must not intrude past the shoulder (x>0).
    head = head.intersection(box(-200, -200, 0.0, 200))
    outline = unary_union([blade, head])
    if head_style == "american" and real:  # close hairline gaps at x = 0 left by the rounding
        outline = outline.buffer(1e-3, join_style=2).buffer(-1e-3, join_style=2)
    hole_r = rng.uniform(1.8, 2.8)
    if head_style == "schlage":
        hx, hy = hole_c
        hole_poly = Polygon([(hx + 2.2, hy - 3.2), (hx - 2.2, hy - 1.6), (hx - 2.2, hy + 1.6), (hx + 2.2, hy + 3.2)]).buffer(0.5, join_style=1)
    elif head_style == "kwikset3":  # three openings between the spokes
        hx, hy, s = hole_c
        hole_poly = unary_union([Polygon([(hx - s * (d - 17.0), hy + s * y) for d, y in p]).buffer(-0.5).buffer(0.8, join_style=1)
                                 for p in ([(11, 1.2), (11, 8.6), (18, 7.4)], [(11, -1.2), (11, -8.6), (18, -7.4)],
                                           [(12.4, 0), (17.5, 5.2), (21.2, 2.2), (21.2, -2.2), (17.5, -5.2)])])
    elif head_style == "schlage5":
        hx, hy, s = hole_c
        hole_poly = Polygon([(hx + s * 2.0, hy + s * 4.3), (hx - s * 1.9, hy + s * 2.5), (hx - s * 1.9, hy - s * 2.5),
                             (hx + s * 2.0, hy - s * 4.3)]).buffer(0.5, join_style=1)
    elif head_style == "american":  # a wide slot across the bow
        hx, hy = hole_c
        hw, hl = rng.uniform(6.5, 8.5), rng.uniform(1.8, 2.6)
        hole_poly = box(hx - hl, hy - hw, hx + hl, hy + hw).buffer(0.6, join_style=1)
    else:
        hole_poly = Point(*hole_c).buffer(hole_r, 48)
    outline = outline.difference(hole_poly)
    if wear > 0:
        # Morphological opening then closing rounds both peaks and roots.
        outline = outline.buffer(-wear, join_style=1).buffer(wear, join_style=1)
        outline = outline.buffer(wear * 0.6, join_style=1).buffer(-wear * 0.6, join_style=1)
    if outline.geom_type != "Polygon":
        outline = max(outline.geoms, key=lambda g: g.area)
    return outline, dict(blade_len=blade_len, tip_style=tip_style, head_style=head_style,
                         wear=wear, hole=(hole_c[0], hole_c[1], hole_r), real=real, tip=tip)
