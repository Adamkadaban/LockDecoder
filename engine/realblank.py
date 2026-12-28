"""Blender side of blanks.py: puts a Key into the scene with the metal of real keys (REAL_BLANK in render.py).

Stamped faces are smooth with a fine grain, scratches, pits and pressed lettering; milled faces carry the cutter's long
lines and a band per tooth; walls left by cutting the key are bare metal scored across the blade; edges are worn, corners
and grooves dirty. All of it is drawn per key into one small map (slopes, roughness, tarnish) from tiles made once per
process, so a key costs a few texture lookups to render.
"""
import math

import bpy
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import blanks as B

RES = 32.0  # map pixels per mm of the labelled key
RES_OTHER = 16.0  # and of the other keys in a scene
TILE = 1024
PAD_H, PAD_W = 1100, 2200  # largest map; tiles are stored repeated so that any window of them is a plain slice
_tiles = {}


# ------------------------------------------------------------------ tiles
def _blur(a, sx, sy=None):
    """Gaussian blur that wraps around, through the FFT."""
    sy = sx if sy is None else sy
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * np.pi ** 2 * ((fx * sx) ** 2 + (fy * sy) ** 2)), a.shape).astype(np.float32)


def _smooth(a, s):
    """Small Gaussian blur of a float array, edges held."""
    r = max(1, int(round(2.6 * s)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in (0, 1)], mode="edge")
        n = a.shape[ax]
        a = sum(w * (p[i:i + n] if ax == 0 else p[:, i:i + n]) for i, w in enumerate(k))
    return a


def _slopes(h):
    """x and y slope of a wrapping height tile, scaled to unit spread. Rows run up the key."""
    sx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2
    sy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2
    k = 1 / (math.sqrt(float((sx ** 2).mean() + (sy ** 2).mean()) / 2) + 1e-9)
    return sx * k, sy * k


def _scratch_tile(g, n, length, curve):
    """Height tile of n hair-thin scratches with random directions, lengths (mm) and depths, most of them faint."""
    S = TILE
    im = Image.new("F", (S, S), 0.0)
    d = ImageDraw.Draw(im)
    x, y, a = g.uniform(0, S, n), g.uniform(0, S, n), g.uniform(0, math.pi, n)
    L, bend = np.exp(g.uniform(*np.log(length), n)) * RES, g.normal(0, curve, n)
    depth = -np.exp(g.normal(-1.6, 0.9, n)).clip(0, 2.5)
    t = np.linspace(-0.5, 0.5, 7)[None]
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    u, v = L[:, None] * t, (L * bend)[:, None] * t * t
    px, py = x[:, None] + u * c - v * s, y[:, None] + u * s + v * c
    for i in range(n):
        for ox in (-S, 0, S):
            if px[i].max() + ox < 0 or px[i].min() + ox > S:
                continue
            for oy in (-S, 0, S):
                if py[i].max() + oy > 0 and py[i].min() + oy < S:
                    d.line([(float(p + ox), float(q + oy)) for p, q in zip(px[i], py[i])], fill=float(depth[i]), width=1)
    return np.asarray(im, np.float32)


def tiles():
    """Wrapping tiles shared by every key of a process: slopes of the grain, scratches, pits and milling lines, clouds."""
    if _tiles:
        return _tiles
    g = np.random.default_rng(5)
    w = [g.standard_normal((TILE, TILE)).astype(np.float32) for _ in range(4)]
    grain = [_slopes(_blur(w[i], s)) for i, s in enumerate((0.6, 1.0, 2.2))]
    t = dict(grain=tuple(sum(k * v[i] for k, v in zip((0.9, 0.4, 0.06), grain)) for i in (0, 1)),
             fine=_slopes(_blur(_scratch_tile(g, 2600, (0.3, 5), 0.05), 0.42)), long=_slopes(_blur(_scratch_tile(g, 110, (4, 34), 0.12), 0.45)))
    pits = np.where(g.random((TILE, TILE)) < 0.006, -g.random((TILE, TILE)) ** 4, 0).astype(np.float32)
    t["pits"] = _slopes(_blur(pits, 0.5) + 0.8 * _blur(_scratch_tile(g, 5000, (0.05, 0.25), 0.3), 0.45))  # dents and nicks
    # Milling: long lines along x, each with its own depth that drifts slowly.
    lines = [_slopes(_blur(w[i], a, b))[1] for i, a, b in ((0, 130, 0.6), (1, 40, 1.1), (2, 400, 2.6))]
    t["lines"] = (sum(k * v / v.std() for k, v in zip((0.6, 0.5, 0.6), lines)),)
    c = sum(_blur(w[i], s) * s * k for i, (s, k) in enumerate(((5, 0.05), (15, 0.12), (60, 0.8), (150, 1.6))))
    t["cloud"] = (np.clip(0.5 + (c - c.mean()) / c.std() / 4, 0, 1),)
    c = sum(_blur(w[3 - i], s) * s * k for i, (s, k) in enumerate(((1.5, 0.8), (4, 1.0), (11, 1.0))))
    t["speck"] = (np.clip(0.5 + c / c.std() / 4, 0, 1),)
    _tiles.update({n: tuple(np.pad(q, ((0, PAD_H), (0, PAD_W)), mode="wrap").astype(np.float32) for q in v) for n, v in t.items()})
    return _tiles


# ------------------------------------------------------------------ pressed lettering
WORDS = ["KWIKSET", "SCHLAGE", "ILCO", "HY-KO", "USA", "WEISER", "AXXESS+", "HILLMAN", "DO NOT DUPLICATE", "JMA", "SILCA", "COLE", "TAYLOR", "CURTIS",
         "LOWE'S", "ACE", "MADE IN USA", "TRUE VALUE", "MINUTE KEY", "ORION", "KEYLINE"]


def _text(draw, rng, s, x, y, size, turn, depth, px, spread=0.0, RES=RES):
    """Lettering centred at (x, y) mm, size in mm, turned by quarter turns; stamped codes jitter letter by letter."""
    font = ImageFont.load_default(max(6, size * RES * 1.35))
    stretch = rng.uniform(0.75, 1.15)
    bold = rng.choice([0, 0, 1])
    boxes = [font.getlength(ch) for ch in s]
    pad = spread * size * RES
    W, Hh = int(sum(boxes) + pad * len(s) + 24), int(size * RES * 1.9)
    t = Image.new("L", (W, Hh), 0)
    d = ImageDraw.Draw(t)
    u = 12
    for ch, b in zip(s, boxes):
        j = (rng.gauss(0, 0.05), rng.gauss(0, 0.05)) if spread else (0, 0)
        d.text((u + j[0] * size * RES, Hh * 0.5 + j[1] * size * RES), ch, fill=255, font=font, anchor="lm", stroke_width=bold)
        u += b + pad
    t = t.resize((max(1, int(W * stretch)), Hh), Image.BILINEAR).transpose(Image.FLIP_TOP_BOTTOM)  # map rows run up
    t = t.rotate(turn, expand=True, resample=Image.BILINEAR)
    cx, cy = px(x, y)
    a = np.asarray(t, np.float32) / 255 * depth
    h, w = a.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    H, Wd = draw.shape
    a = a[max(0, -y0):max(0, H - y0), max(0, -x0):max(0, Wd - x0)]
    if a.size:
        draw[max(0, y0):max(0, y0) + a.shape[0], max(0, x0):max(0, x0) + a.shape[1]] += a


def _line(shape, pts, px, width, closed=True, RES=RES):
    im = Image.new("L", (shape[1] * 2, shape[0] * 2), 0)
    q = [tuple(2 * v for v in px(*p)) for p in pts]
    ImageDraw.Draw(im).line(q + ([q[0]] if closed else []), fill=255, width=max(1, int(round(2 * width * RES))), joint="curve")
    return np.asarray(im.reduce(2), np.float32) / 255


def relief(k, rng, shape, px, seen, RES=RES):
    """Height (mm) pressed into the camera-side face of the bow and neck: borders, ribs, brand, code. Lettering reads
    correctly from the side it is on, so it is mirrored for the back."""
    h = np.zeros(shape, np.float32)
    x0, y0, x1, y1 = k.P.bounds
    cy = (y0 + y1) / 2
    mirror = seen < 0
    turn = rng.choice([90, -90]) if k.style != "schlage" else 90
    depth = -rng.uniform(0.05, 0.13) if rng.random() < 0.7 else rng.uniform(0.04, 0.10)
    code = "".join(rng.choice("0123456789") for _ in range(rng.randint(3, 7)))
    if rng.random() < 0.25:
        code = rng.choice("ABCDEFGHJKLMNPRSTX") + code

    def text(s, x, y, size, t=turn, d=depth, spread=0.0):
        layer = np.zeros_like(h)
        _text(layer, rng, s, x, y, size, t, d, px, spread, RES)
        if mirror:  # flip about the lettering's own centre, across its reading direction
            cx, cyy = (int(round(v)) for v in px(x, y))
            if t in (90, -90):
                r = min(cyy, shape[0] - 1 - cyy)
                if r > 0:
                    layer[cyy - r:cyy + r + 1] = layer[cyy - r:cyy + r + 1][::-1].copy()
            else:
                r = min(cx, shape[1] - 1 - cx)
                if r > 0:
                    layer[:, cx - r:cx + r + 1] = layer[:, cx - r:cx + r + 1][:, ::-1].copy()
        h[:] += layer

    coin = k.coin
    if k.style == "schlage":
        sgn = rng.choice([-1, 1]) * rng.uniform(0.06, 0.14)
        for x in (-18.0, -16.35, -11.7, -10.2, -8.6, -4.65):
            h += sgn * _line(shape, [(x, y0 - 1), (x, y1 + 1)], px, rng.uniform(0.25, 0.42), closed=False, RES=RES)
        r = rng.random()
        if r < 0.45:
            text(rng.choice(["SCHLAGE", "SCHLAGE", *WORDS]), -14.0, cy, rng.uniform(1.8, 2.6))
        elif r < 0.8:
            text(code, -14.0, cy, rng.uniform(1.8, 2.6), spread=0.25)
        if rng.random() < 0.55:
            text(code[:5], -6.7, cy + rng.uniform(-0.5, 0.5), rng.uniform(1.7, 2.3), d=-rng.uniform(0.06, 0.14), spread=rng.uniform(0.1, 0.4))
        if rng.random() < 0.6:
            text(rng.choice(["C", "C", "SC1", "E", "SC4", "F"]), -2.6, rng.uniform(6.8, 8.2), rng.uniform(1.4, 2.0), t=rng.choice([0, 90]))
    else:
        if k.style in ("kwikset", "master", "best"):
            cutx = {"kwikset": -rng.uniform(4.4, 5.8), "master": -rng.uniform(3.4, 4.2), "best": -rng.uniform(1.4, 2.2)}[k.style]
            coin = k.blank.intersection(B.box(-99, -99, cutx, 99))
            coin = B.Polygon(coin.exterior if coin.geom_type == "Polygon" else max(coin.geoms, key=lambda g: g.area).exterior).buffer(-rng.uniform(0.5, 1.4), join_style=rng.choice([1, 2]))
        if coin is not None and not coin.is_empty and rng.random() < 0.8:
            coin = coin if coin.geom_type == "Polygon" else max(coin.geoms, key=lambda g: g.area)
            ring = [p for p in coin.exterior.coords][:-1]
            if rng.random() < 0.5:  # a raised rim: the field inside is pressed down
                im = Image.new("L", (shape[1], shape[0]), 0)
                ImageDraw.Draw(im).polygon([px(*p) for p in ring], fill=255)
                h -= np.asarray(im, np.float32) / 255 * rng.uniform(0.05, 0.14)
            else:
                h += rng.choice([-1, 1]) * rng.uniform(0.05, 0.12) * _line(shape, ring, px, rng.uniform(0.15, 0.4), RES=RES)
        bx = x0 * rng.uniform(0.30, 0.52)
        if k.style == "american":
            bx = k.coin.bounds[2] - rng.uniform(4.5, 6.5) if k.coin is not None else bx
        if k.style == "kwikset":
            bx = -rng.uniform(8.0, 10.0)
        r = rng.random()
        if k.style == "american" and r < 0.5:
            sz = rng.uniform(2.3, 3.0)
            text("AMERICAN", bx - sz * 1.15, cy, sz, spread=0.05)
            text("LOCK", bx + sz * 0.45, cy, sz, spread=0.05)
        elif r < 0.45:
            text(code, bx, cy + rng.uniform(-2, 2), rng.uniform(1.6, 2.8), spread=rng.uniform(0.1, 0.4))
        elif r < 0.85:
            w = {"kwikset": ["KWIKSET", "KW1"], "master": ["MASTER", "M1"], "best": ["BEST", "A", "1A"], "american": ["AMERICAN", "MASTER"], "corbin": ["CORBIN", "RUSSWIN"], "titan": ["TITAN", "KWIKSET"],
                 **{m: [m.upper()] for m in ("weiser", "arrow", "sargent", "lockwood", "yale")}}.get(k.style, ["YALE", "WEISER", "SARGENT", "ARROW", "CORBIN"])
            text(rng.choice(w * 3 + WORDS), bx, cy, rng.uniform(1.6, 2.6))
        if rng.random() < 0.06:  # knurled grip
            u, v = np.meshgrid(np.arange(shape[1]) / RES, np.arange(shape[0]) / RES)
            cx = (bx - x0)
            m = (np.abs(u - cx) < 2.2) & (np.abs(v - (cy - y0)) < 7)
            h += m * 0.05 * np.maximum(np.abs(((u + v) / 0.9) % 1 - 0.5), np.abs(((u - v) / 0.9) % 1 - 0.5))
    return h


# ------------------------------------------------------------------ the map of one key
def surface_map(k, rng, seen, look, RES=RES):
    """RGBA float map over the key's bounding box: slopes in x and y, roughness, and tarnish (positive) or wear
    through to the base metal (negative)."""
    T, a, f32 = tiles(), look, np.float32
    x0, y0, x1, y1 = (v + d for v, d in zip(k.P.bounds, (-0.3, -0.3, 0.3, 0.3)))
    w, h = min(int((x1 - x0) * RES) + 1, PAD_W), min(int((y1 - y0) * RES) + 1, PAD_H)
    px = lambda x, y: ((x - x0) * RES - 0.5, (y - y0) * RES - 0.5)  # noqa: E731
    xs, ys = x0 + (np.arange(w) + 0.5) / RES, y0 + (np.arange(h) + 0.5) / RES
    s = k.front if seen > 0 else k.back
    out = np.empty((h, w, 4), f32)

    def c(n):
        """A random window of a tile: one array, or the two slopes of one."""
        j, i = rng.randrange(TILE), rng.randrange(TILE)
        v = tuple(q[j:j + h, i:i + w] for q in T[n])
        return v if len(v) > 1 else v[0]

    # How near a pixel is to the outline (0 far, 1 at the edge) and which way it lies, from a small blurred mask.
    q = 4
    m = Image.new("L", (w // q + 1, h // q + 1), 0)
    d = ImageDraw.Draw(m)
    d.polygon([tuple(v / q for v in px(*p)) for p in k.P.exterior.coords], fill=255)
    for r in k.P.interiors:
        d.polygon([tuple(v / q for v in px(*p)) for p in r.coords], fill=0)
    soft = np.asarray(m.filter(ImageFilter.GaussianBlur(rng.uniform(0.25, 0.6) * RES / q)), f32) / 255
    up = lambda v: np.asarray(Image.fromarray(v).resize((m.width * q, m.height * q), Image.BILINEAR), f32)[:h, :w]  # noqa: E731
    near = up(np.clip(2 * (1 - soft), 0, 1))
    gy, gx = np.gradient(soft)
    roll = a["roll"] * rng.uniform(8, 16) / q

    # Stamped faces: grain, scratches, pits, and a slight roll-off towards the edges from tumbling.
    parts = [(c(n), f32(a[n])) for n in ("grain", "fine", "long", "pits")]
    for i, g in ((0, gx), (1, gy)):
        t = up(g * f32(-roll))
        for v, amp in parts:
            t = t + amp * v[i]
        out[..., i] = t
    out[..., 2] = f32(a["rough"])
    cols, rows = np.nonzero(xs > s.cx[0])[0], np.nonzero(np.interp(ys, s.y, s.d, left=0, right=0) > 0)[0]
    deep = np.zeros((h, w), f32)
    if s.milled and len(cols) and len(rows):
        # Milled faces: lines along the blade, one shallow band per tooth.
        u, v = slice(cols[0], w), slice(rows[0], rows[-1] + 1)
        lift = np.interp(xs[u], s.cx, s.cl)
        raw = (np.interp(ys[v], s.y, s.d)[:, None] - lift[None]).astype(f32)
        on = raw > 0
        f, R = a["feed"], s.R
        ph = xs[u] / f + 0.35 * np.sin(xs[u] * rng.uniform(0.2, 0.9) + rng.uniform(0, 6))
        n = np.floor(ph).astype(int)
        tooth = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1, n.max() - n.min() + 1)[n - n.min()]
        band = ((f / R) * ((ph - n) - 0.5) * a["scallop"] + tooth * a["tooth"]).astype(f32)
        (g0, g1), (f0, f1) = parts[0][0], parts[1][0]
        k0, k1 = f32(0.3 * a["grain"]), f32(0.6 * a["fine"])
        np.copyto(out[v, u, 0], band[None] + k0 * g0[v, u] + k1 * f0[v, u], where=on)
        np.copyto(out[v, u, 1], f32(a["lines"]) * c("lines")[v, u] + k0 * g1[v, u] + k1 * f1[v, u], where=on)
        np.copyto(out[v, u, 2], f32(a["rough_milled"]), where=on)
        deep[v, u] = raw * on
    # Lettering and ribs.
    hh = relief(k, rng, (h, w), px, seen, RES)
    press = None
    used = np.nonzero(hh.any(0))[0]
    if len(used):
        u = slice(max(0, used[0] - 6), used[-1] + 7)
        t = _smooth(hh[:, u], rng.uniform(0.035, 0.09) * RES)
        off = deep[:, u] <= 0
        for i, g in ((0, np.diff(t, axis=1, append=t[:, -1:])), (1, np.diff(t, axis=0, append=t[-1:]))):
            out[:, u, i] += np.clip(g * f32(-RES), -1.1, 1.1) * off
        r = Image.fromarray(t)  # dirt stays in narrow lines, not across a whole pressed field
        r = np.asarray(r.reduce(4).resize((max(1, r.width // 12), max(1, r.height // 12)), Image.BOX).resize(r.size, Image.BILINEAR), f32)
        press = (u, np.clip((r - t) * f32(1 / 0.05), 0, 1) * off)

    # Tarnish: a slow haze, dirt in the grooves, their corners and the lettering; polished off near the edges.
    cloud, speck = c("cloud"), c("speck")
    mix = np.zeros((h, w), f32)
    if a["dirt"] > 0:
        mix += deep * f32(0.6)
        bend = np.zeros(h, f32)
        for yy, turn in zip(s.y[:-1], np.diff(s.a0, prepend=0.0)):
            if turn < -0.12:
                bend = np.maximum(bend, np.exp(-np.abs(ys - yy) / 0.13).astype(f32) * f32(min(1.0, -turn)))
        r = np.nonzero(bend > 0.02)[0]
        if len(r):
            mix[r] += f32(0.9) * bend[r, None] * (deep[r] > 0)
        if press:
            mix[:, press[0]] += f32(0.9) * press[1]
        mix *= f32(a["dirt"]) * (f32(0.45) + f32(0.9) * speck)
    if a["haze"] > 0:
        mix += f32(a["haze"]) * (f32(0.45) + f32(0.55) * cloud)
    if a["spots"] > 0:
        np.maximum(mix, f32(a["spots"]) * np.clip((speck * cloud - f32(a["spot_level"])) * 9, 0, 1), out=mix)
    if mix.any():
        mix *= 1 - f32(a["polish"]) * near
        np.clip(mix, 0, 1, out=mix)
        out[..., 2] += f32(0.35) * mix
    if a["wear"] > 0:
        wear = f32(a["wear"]) * np.clip(near * f32(1.7) + f32(0.8) * cloud - f32(1.1), 0, 1) * (f32(0.5) + speck)
        if a["patches"] > 0:  # plating worn through in patches
            np.maximum(wear, np.clip((c("cloud") + f32(0.35) * near - f32(1 - a["patches"])) * 14, 0, 1), out=wear)
        np.copyto(mix, -np.minimum(wear, 1), where=wear > 0.03)
    out[..., 2] *= f32(0.9) + f32(0.2) * cloud
    np.clip(out[..., 2], 0.03, 1, out=out[..., 2])
    out[..., 3] = mix
    return out, (x0, y0, w / RES, h / RES)


# ------------------------------------------------------------------ materials
def _nodes(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links, m.node_tree.nodes["Principled BSDF"]


def _math(nodes, links, op, *v):
    n = nodes.new("ShaderNodeMath")
    n.operation = op
    for i, q in enumerate(v):
        if isinstance(q, (int, float)):
            n.inputs[i].default_value = q
        else:
            links.new(q, n.inputs[i])
    return n.outputs[0]


def _vmath(nodes, links, op, *v, scale=None):
    n = nodes.new("ShaderNodeVectorMath")
    n.operation = op
    for i, q in enumerate(v):
        if isinstance(q, tuple):
            n.inputs[i].default_value = q
        else:
            links.new(q, n.inputs[i])
    if scale is not None:
        links.new(scale, n.inputs["Scale"])
    return n.outputs[0]


def _axis(nodes, links, v):
    """A key axis in world space."""
    t = nodes.new("ShaderNodeVectorTransform")
    t.vector_type, t.convert_from, t.convert_to = "VECTOR", "OBJECT", "WORLD"
    t.inputs["Vector"].default_value = v
    return _vmath(nodes, links, "NORMALIZE", t.outputs[0])


def _mix(nodes, links, fac, a, b):
    m = nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    for s, v in ((m.inputs["Factor"], fac), (m.inputs["A"], a), (m.inputs["B"], b)):
        if isinstance(v, tuple):
            s.default_value = (*v, 1)
        else:
            links.new(v, s)
    return m.outputs["Result"]


def face_material(name, img, area, base, tarnish, under, metallic=1.0, aniso=0.0, coat=0.0, pattern=None):
    """Metal whose slopes, roughness and tarnish come from the key's map."""
    m, nodes, links, b = _nodes(name)
    coord = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / area[2], 1 / area[3], 1)
    mp.inputs["Location"].default_value = (-area[0] / area[2], -area[1] / area[3], 0)
    links.new(coord.outputs["Object"], mp.inputs["Vector"])
    t = nodes.new("ShaderNodeTexImage")
    t.image, t.extension = img, "EXTEND"
    links.new(mp.outputs["Vector"], t.inputs["Vector"])
    s = nodes.new("ShaderNodeSeparateColor")
    links.new(t.outputs["Color"], s.inputs[0])
    X, Y = _axis(nodes, links, (1, 0, 0)), _axis(nodes, links, (0, 1, 0))
    geo = nodes.new("ShaderNodeNewGeometry")
    d = _vmath(nodes, links, "ADD", _vmath(nodes, links, "SCALE", X, scale=s.outputs[0]), _vmath(nodes, links, "SCALE", Y, scale=s.outputs[1]))
    links.new(_vmath(nodes, links, "NORMALIZE", _vmath(nodes, links, "SUBTRACT", geo.outputs["Normal"], d)), b.inputs["Normal"])
    links.new(s.outputs[2], b.inputs["Roughness"])
    col = base if pattern is None else pattern(nodes, links, coord)
    col = _mix(nodes, links, t.outputs["Alpha"], col, tarnish)
    if under is not None:
        col = _mix(nodes, links, _math(nodes, links, "MULTIPLY", t.outputs["Alpha"], -1.0), col, under)
        if metallic < 1:
            links.new(_math(nodes, links, "MAXIMUM", _math(nodes, links, "MULTIPLY", t.outputs["Alpha"], -1.0), metallic), b.inputs["Metallic"])
    links.new(col, b.inputs["Base Color"])
    if under is None or metallic >= 1:
        b.inputs["Metallic"].default_value = metallic
    if aniso:
        b.inputs["Anisotropic"].default_value = aniso
        links.new(X, b.inputs["Tangent"])
    if coat:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.08
    return m


def wall_material(name, base, rough, score, rng, dark=0.0, metallic=1.0):
    """Walls: scored across the blade by the cutter or the shear, each score turning the wall a little."""
    m, nodes, links, b = _nodes(name)
    coord = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (rng.uniform(5, 14), rng.uniform(5, 14), rng.uniform(0.1, 0.5))
    links.new(coord.outputs["Object"], mp.inputs["Vector"])
    n = nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 1.0, 2.0
    links.new(mp.outputs["Vector"], n.inputs["Vector"])
    geo = nodes.new("ShaderNodeNewGeometry")
    Z = _axis(nodes, links, (0, 0, 1))
    T = _vmath(nodes, links, "CROSS_PRODUCT", geo.outputs["Normal"], Z)
    s = _math(nodes, links, "MULTIPLY", _math(nodes, links, "SUBTRACT", n.outputs["Fac"], 0.5), score)
    links.new(_vmath(nodes, links, "NORMALIZE", _vmath(nodes, links, "ADD", geo.outputs["Normal"], _vmath(nodes, links, "SCALE", T, scale=s))), b.inputs["Normal"])
    links.new(_math(nodes, links, "ADD", _math(nodes, links, "MULTIPLY", n.outputs["Fac"], rough * 0.5), rough * 0.75), b.inputs["Roughness"])
    if dark:
        links.new(_mix(nodes, links, _math(nodes, links, "MULTIPLY", n.outputs["Fac"], dark), base, tuple(c * 0.3 for c in base)), b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = (*base, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Anisotropic"].default_value = 0.4
    links.new(Z, b.inputs["Tangent"])
    return m


def _metal(rng, kind):
    """Reflectance (linear) of clean metal."""
    if kind == "brass":
        q = rng.uniform(0.84, 0.92)
        return q, q * rng.uniform(0.69, 0.84), q * rng.uniform(0.26, 0.45)
    if kind == "nickel":
        q = rng.uniform(0.60, 0.72)
        return q, q * rng.uniform(0.955, 0.985), q * rng.uniform(0.88, 0.96)
    if kind == "silver":  # nickel silver
        q = rng.uniform(0.62, 0.74)
        return q, q * rng.uniform(0.92, 0.96), q * rng.uniform(0.78, 0.88)
    if kind == "steel":
        q = rng.uniform(0.50, 0.62)
        return q, q, q * 0.99
    q = rng.uniform(0.88, 0.94)  # copper
    return q, q * rng.uniform(0.60, 0.68), q * rng.uniform(0.45, 0.56)


def surfaces(k, rng, seen, plated, finish, color_weight, res, kind=None):
    """Material slots of a key and the numbers its map needs. Returns (materials, name of the metal)."""
    brand = k.style
    odds = dict(american=(84, 6, 6, 2, 2), best=(12, 20, 66, 2, 0), master=(66, 24, 6, 4, 0), kwikset=(36, 40, 18, 4, 2), schlage=(44, 36, 14, 4, 2)).get(brand, (42, 34, 18, 4, 2))
    kind = kind or rng.choices(["brass", "nickel", "silver", "steel", "copper", "color"], [*odds, color_weight])[0]
    core = _metal(rng, "brass" if kind in ("brass", "nickel", "color") else kind)
    face = _metal(rng, kind) if kind != "color" else tuple(rng.uniform(0.02, 0.85) ** 1.3 for _ in range(3))
    old = rng.random()  # 0 new, 1 long in use
    look = dict(
        grain=math.exp(rng.uniform(math.log(0.003), math.log(0.05 if kind in ("brass", "copper") else 0.02))), fine=rng.uniform(0.002, 0.012) * (0.4 + old), long=rng.uniform(0.001, 0.007) * (0.3 + old),
        pits=rng.uniform(0.0, 0.012), roll=rng.uniform(0.02, 0.14), rough=rng.uniform(0.13, 0.36), rough_milled=rng.uniform(0.12, 0.30),
        feed=math.exp(rng.uniform(math.log(0.3), math.log(0.95))), scallop=rng.uniform(0.5, 2.0), tooth=math.exp(rng.uniform(math.log(0.001), math.log(0.012))), lines=rng.uniform(0.006, 0.04),
        haze=rng.uniform(0.0, 0.8) * old if kind in ("brass", "copper") else rng.uniform(0, 0.15) * old, dirt=rng.choice([0.0, rng.uniform(0.05, 0.4), rng.uniform(0.2, 1.0) * old]),
        spots=0.0, spot_level=0.5, polish=rng.uniform(0.2, 0.9), wear=0.0, patches=0.0)
    q = rng.uniform(0.35, 0.6)
    tarnish = tuple(f * q * c for f, c in zip(face, (1.0, rng.uniform(0.80, 0.95), rng.uniform(0.55, 0.85))))
    under, metallic, coat, pattern = None, 1.0, 0.0, None
    if kind == "nickel" and rng.random() < 0.5:
        look["wear"], under = rng.uniform(0.1, 1.0) * old, core
    if kind == "color":
        metallic, under, look["wear"] = rng.uniform(0.0, 0.9), core, rng.uniform(0.2, 1.0) * old
        look["haze"] = 0.0
    milled_bare = False
    if plated:  # black nickel, paint or anodising
        v = rng.uniform(0.012, 0.08)
        face = (v, v, v) if rng.random() < 0.6 else tuple(v * rng.uniform(0.6, 3.0) for _ in range(3))
        metallic, under, milled_bare = rng.uniform(0.3, 1.0), core, rng.random() < 0.6
        look.update(wear=rng.uniform(0.0, 1.0), haze=0.0, dirt=0.0, rough=rng.uniform(0.12, 0.5))
        kind = "coated"
    elif finish == "printed":
        cols = [tuple(rng.random() for _ in range(3)) for _ in range(2)]
        tex, sc, sat = rng.choice(["ShaderNodeTexVoronoi", "ShaderNodeTexWave", "ShaderNodeTexMagic", "ShaderNodeTexChecker"]), rng.uniform(0.04, 0.4), rng.uniform(0, math.pi)

        def pattern(nodes, links, coord):
            mp = nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value, mp.inputs["Rotation"].default_value = (sc,) * 3, (0, 0, sat)
            links.new(coord.outputs["Object"], mp.inputs["Vector"])
            t = nodes.new(tex)
            links.new(mp.outputs["Vector"], t.inputs["Vector"])
            return _mix(nodes, links, t.outputs[1] if tex.endswith("Checker") else t.outputs[0], *cols)
        metallic, under, milled_bare = rng.uniform(0.0, 0.4), core, rng.random() < 0.7
        coat = rng.uniform(0, 1)
        look.update(wear=rng.uniform(0.0, 1.0), haze=0.0, rough=rng.uniform(0.15, 0.45))
    elif finish == "worn":
        kind, face, core = "nickel", _metal(rng, "nickel"), _metal(rng, "brass")
        under = core
        look.update(wear=1.0, patches=rng.uniform(0.25, 0.6))
    elif finish == "patina":
        tarnish = rng.choice([(0.12, 0.20, 0.15), (0.20, 0.12, 0.06), (0.09, 0.15, 0.14), (0.10, 0.06, 0.04)])
        look.update(haze=rng.uniform(0.6, 1.6), spots=rng.uniform(0.5, 1.0), spot_level=rng.uniform(0.25, 0.45))
    elif finish == "grime":
        g = rng.uniform(0.02, 0.10)
        tarnish = (g * 1.2, g, g * 0.8)
        look.update(dirt=rng.uniform(0.8, 2.0), haze=rng.uniform(0.2, 0.8), spots=rng.uniform(0.3, 1.0), spot_level=rng.uniform(0.3, 0.5))
    data, area = surface_map(k, rng, seen, look, res)
    img = bpy.data.images.new("keymap", data.shape[1], data.shape[0], alpha=True, float_buffer=True, is_data=True)
    img.alpha_mode = "CHANNEL_PACKED"
    img.pixels.foreach_set(data.ravel())
    img.update()
    blank = face_material("blank", img, area, face, tarnish, under, metallic, coat=coat, pattern=pattern)
    if milled_bare:
        milled = face_material("milled", img, area, core, tuple(c * 0.4 for c in core), None, aniso=rng.uniform(0.2, 0.6))
    else:
        milled = face_material("milled", img, area, face, tarnish, under, metallic, aniso=rng.uniform(0.2, 0.6) if metallic >= 1 else 0.0, pattern=pattern)
    # Bare metal where the key was cut: brighter than the faces when fresh, duller on an old key.
    age = rng.random() ** 2 * old
    fresh = tuple(min(0.97, c * (1.08 - 0.45 * age)) for c in core)
    cut = wall_material("cut", fresh, rng.uniform(0.14, 0.42), rng.uniform(0.15, 0.7), rng, dark=rng.uniform(0, 0.6) * age)
    rim = wall_material("rim", face if kind != "color" or rng.random() < 0.7 else core, rng.uniform(0.2, 0.5), rng.uniform(0.1, 0.5), rng, dark=rng.uniform(0, 0.5), metallic=metallic)
    return [blank, milled, cut, rim], kind


# ------------------------------------------------------------------ object
def to_object(k, name="key"):
    """Mesh object of a key in mm, with exact shading normals and a material slot per kind of surface."""
    V, N, M = B.mesh(k)
    n = len(V)
    me = bpy.data.meshes.new(name)
    me.vertices.add(3 * n)
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(3 * n)
    me.loops.foreach_set("vertex_index", np.arange(3 * n, dtype=np.int32))
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * n, 3, dtype=np.int32))
    me.polygons.foreach_set("material_index", M)
    me.polygons.foreach_set("use_smooth", np.ones(n, bool))
    me.update(calc_edges=True)
    me.normals_split_custom_set(N.reshape(-1, 3).tolist())
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    return o


def make(fam, bitting, rng, wear=0.0, seen=1, plated=False, finish=None, color_weight=2.0, res=RES, kind=None):
    """A cut key of a family lying in its key frame (mm). seen: the side that will face the camera (+1 front, -1 back).
    Returns (object, Key, metal)."""
    k = B.design(fam, bitting, rng, wear)
    o = to_object(k)
    mats, metal = surfaces(k, rng, seen, plated, finish, color_weight, res, kind)
    for m in mats:
        o.data.materials.append(m)
    return o, k, metal
