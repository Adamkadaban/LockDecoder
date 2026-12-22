"""Key family specifications. Lengths in millimetres, measured in the key frame.

Key frame: x runs along the blade from the shoulder (x=0) toward the tip,
y is measured up from the blade back (y=0) toward the bitting edge,
z is the thickness axis (faces at +-thickness/2).
"""
import os
from dataclasses import dataclass, field, replace

IN = 25.4


@dataclass(frozen=True)
class Family:
    name: str
    pins: int
    first_cut: float          # shoulder to first cut centre
    spacing: float            # cut centre to cut centre
    root0: float              # root height of the shallowest depth code
    increment: float          # root height change per depth code
    depths: tuple             # valid depth codes, shallow -> deep
    macs: int                 # maximum adjacent cut specification
    cutter_angle: float       # included angle of the V cutter, degrees
    flat: float               # cutter flat width at the root
    blade_h: float            # uncut blade height (back to bitting edge)
    thickness: float
    blade_len: float          # shoulder to tip end
    grooves: tuple = field(default_factory=tuple)  # (y0, y1, face(+1/-1), depth)
    stop: str = "shoulder"    # "tip": first_cut is measured from the tip to the cut nearest the tip

    def root_height(self, code: int) -> float:
        return self.root0 - (code - self.depths[0]) * self.increment

    def cut_x(self, i: int, blade_len: float | None = None) -> float:
        if self.stop == "tip":
            L = blade_len or self.blade_len
            return L - (self.first_cut + (self.pins - 1 - i) * self.spacing)
        return self.first_cut + i * self.spacing


# Schlage SC1: Schlage spec chart (.343 blade, .335 zero-cut), Framon FC10031 cutter.
SC1 = Family(
    name="SC1", pins=5, first_cut=0.231 * IN, spacing=0.156 * IN,
    root0=0.335 * IN, increment=0.015 * IN, depths=tuple(range(10)), macs=7,
    cutter_angle=100.0, flat=0.031 * IN, blade_h=0.343 * IN,
    thickness=0.085 * IN, blade_len=1.04 * IN,
    grooves=((1.3, 2.6, 1, 0.55), (3.6, 4.7, -1, 0.6), (5.4, 6.3, 1, 0.45)),
)

# Shoulder to tip of Kwikset blanks: 1.077 in is the median of 35 real KW1 photos, scaled by their cut
# spacing. The earlier render sets (REAL_SHAPE unset, see geometry.py) used .99.
KW_LEN = 1.077 if float(os.environ.get("REAL_SHAPE", 0)) > 0 else 0.99

# Kwikset KW1: Kwikset spec chart (.335 blade, 1=.329 ... 7=.191), 90 degree cutter.
KW1 = Family(
    name="KW1", pins=5, first_cut=0.247 * IN, spacing=0.150 * IN,
    root0=0.329 * IN, increment=0.023 * IN, depths=tuple(range(1, 8)), macs=4,
    cutter_angle=90.0, flat=0.080 * IN, blade_h=0.335 * IN,
    thickness=0.080 * IN, blade_len=KW_LEN * IN,
    grooves=((1.2, 2.3, -1, 0.5), (3.0, 4.2, 1, 0.55), (5.2, 6.0, -1, 0.4)),
)

# 6-pin variants share the 5-pin geometry with one more cut and a longer blade.
SC4 = replace(SC1, name="SC4", pins=6, blade_len=SC1.blade_len + SC1.spacing)
KW10 = replace(KW1, name="KW10", pins=6, blade_len=KW1.blade_len + KW1.spacing)

def _catalog_families():
    import json
    from pathlib import Path
    cat = json.loads((Path(__file__).parent / "catalog.json").read_text())["families"]
    out = {}
    for c in cat:
        if c["id"] in ("SC1", "SC4", "KW1", "KW10"):
            continue
        lo, hi = c["depths"]
        step = c.get("depth_step", 1)  # e.g. 2: only odd (or even) codes exist
        n = c["pins"]
        if c["stop"] == "tip":
            blade_len = (c["first_cut"] + (n - 1) * c["spacing"] + 0.20) * IN
        else:
            blade_len = (c["first_cut"] + (n - 1) * c["spacing"] + 0.17) * IN
        if c["id"] == "KW1P" and KW_LEN > 1:
            blade_len = KW_LEN * IN
        out[c["id"]] = Family(
            name=c["id"], pins=n, first_cut=c["first_cut"] * IN, spacing=c["spacing"] * IN,
            root0=c["root0"] * IN, increment=c["increment"] * IN, depths=tuple(range(lo, hi + 1, step)),
            macs=c["macs"], cutter_angle=c["angle"], flat=c["flat"] * IN, blade_h=c["blade_h"] * IN,
            thickness=0.080 * IN, blade_len=blade_len,
            grooves=((1.3, 2.4, 1, 0.5), (3.4, 4.5, -1, 0.55), (5.2, 6.0, 1, 0.4)), stop=c["stop"])
    return out


FAMILIES = {f.name: f for f in (SC1, SC4, KW1, KW10)}
FAMILIES.update(_catalog_families())
FAMILY_WEIGHTS = {"SC1": 25, "KW1": 25, "SC4": 8, "KW10": 8, "Y1": 5, "Y2": 2, "WR5": 6, "M1": 6,
                  "SA": 4, "AR": 4, "AM": 3, "AM5": 3, "BEST7": 4}


def random_grooves(rng, blade_h):
    """1 to 4 keyway grooves at random heights, widths, faces and depths (fractions of thickness)."""
    grooves = []
    for _ in range(rng.randint(1, 4)):
        y0 = rng.uniform(0.08, 0.75) * blade_h
        grooves.append((y0, y0 + rng.uniform(0.6, 1.6), rng.choice([1, -1]), rng.uniform(0.3, 0.65)))
    return tuple(grooves)


def random_family(rng) -> Family:
    """A plausible but arbitrary single-sided pin-tumbler key spec, for generalization."""
    pins = rng.choices([4, 5, 6, 7], [1, 4, 3, 1])[0]
    blade_h = rng.uniform(0.29, 0.40) * IN
    spacing = rng.uniform(0.115, 0.170) * IN
    first_cut = rng.uniform(0.150, 0.290) * IN
    n_depths = rng.randint(5, 10)
    root0 = blade_h - rng.uniform(0.004, 0.030) * IN
    max_inc = (root0 - 0.45 * blade_h) / (n_depths - 1)
    increment = min(rng.uniform(0.0125, 0.030) * IN, max_inc)
    angle = rng.uniform(80, 110)
    flat = rng.uniform(0.005, 0.090) * IN
    flat = min(flat, spacing * 0.55)
    # Keep blade length within 3.5 blade heights (real keys sit between about 2.5 and 3.5).
    tail = rng.uniform(0.10, 0.25) * IN
    max_len = 3.5 * blade_h
    if first_cut + (pins - 1) * spacing + tail > max_len:
        spacing = max(0.10 * IN, (max_len - first_cut - tail) / (pins - 1))
        flat = min(flat, spacing * 0.55)
    start = rng.choice([0, 1])
    grooves = random_grooves(rng, blade_h)
    return Family(
        name="RANDOM", pins=pins, first_cut=first_cut, spacing=spacing, root0=root0,
        increment=increment, depths=tuple(range(start, start + n_depths)),
        macs=rng.randint(max(2, n_depths // 2), n_depths - 1), cutter_angle=angle, flat=flat,
        blade_h=blade_h, thickness=rng.uniform(0.070, 0.095) * IN,
        blade_len=first_cut + (pins - 1) * spacing + tail,
        grooves=tuple(grooves),
    )
FAMILY_NAMES = tuple(FAMILIES)
MAX_PINS = 6
MAX_DEPTH_CLASSES = 10

# Canonical rectified blade crop shared by all families (reader input).
CANON_PX_PER_MM = 24.0
CANON_X0, CANON_X1 = -3.0, 29.0      # mm
CANON_Y0, CANON_Y1 = -2.0, 11.333    # mm
CANON_W = round((CANON_X1 - CANON_X0) * CANON_PX_PER_MM)  # 768
CANON_H = round((CANON_Y1 - CANON_Y0) * CANON_PX_PER_MM)  # 320

TIP_END = (0.12, 0.40)  # tip end face spans these fractions of blade height


def landmarks(f: Family, blade_len: float | None = None, tip=None):
    """Landmark positions on the outline, in the key frame (mm). tip: (height of the point, back bevel)
    of a real_tip outline; the back landmark then stays on the straight part of the back."""
    L = blade_len or f.blade_len
    return {
        "shoulder_bit": (0.0, f.blade_h),
        "shoulder_back": (0.0, 0.0),
        "back_tip": (L - max(2.5, tip[1] if tip else 0.0), 0.0),
        "tip": (L, tip[0] if tip else f.blade_h * sum(TIP_END) / 2),
    }


LANDMARK_NAMES = ("shoulder_bit", "shoulder_back", "back_tip", "tip")
