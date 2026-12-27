"""Blender scene engine: renders photoreal keys with exact geometric labels.

Run with the bpy venv:  .venv-blender/bin/python engine/render.py OUT_DIR START COUNT
Each image gets OUT_DIR/NNNNNNN.jpg and OUT_DIR/NNNNNNN.json.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from dataclasses import replace

from mathutils import Euler, Matrix, Quaternion, Vector
from shapely.affinity import scale as shp_scale
from shapely.geometry import MultiPoint, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
from geometry import REAL_SHAPE, key_outline, random_bitting  # noqa: E402
from specs import FAMILIES, FAMILY_NAMES, FAMILY_WEIGHTS, landmarks, random_family, random_grooves  # noqa: E402
import blanks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
import os
# ASSET_DIR=data/assets_test renders with the held-out HDRIs and textures (engine/fetch_assets.py).
ASSETS = Path(os.environ.get("ASSET_DIR", ROOT / "data" / "assets"))
HDRIS = sorted((ASSETS / "hdri").glob("*.hdr"))
TEXTURES = sorted((ASSETS / "tex").glob("*_diff.jpg"))
MM = 0.001
# RENDER_PRESET=clear: the intended use case, a sharp, roughly head-on phone photo of a catalog key
# with the key filling much of the frame. Used for evaluation only.
import os
CLEAR = os.environ.get("RENDER_PRESET") == "clear"
# WIDE=1: the widest plausible variation (render_wide): every catalog type, taller blanks, random grooves,
# free finger placement, more surfaces and lights, lens, resolution, framing and focus. A view is kept
# when the key's blade is in the frame and mostly visible and no other key is fully shown. Its settings
# below are defaults; any of them can still be set explicitly.
WIDE = os.environ.get("WIDE") == "1"
# REAL_BLANK=p: render_wide with, for a share p of the scenes, keys built like real ones (blanks.py, realblank.py):
# blades milled to their keyway's cross-section, so thin and set back where the cuts sit, the makers' outlines, cut
# walls of bare metal, milling marks, stamping, tarnish and worn edges, seen at a roll and a yaw of up to 35 degrees.
# Labels gain the blade's edges on both surfaces (near_px, far_px), H_cut, roll, yaw, profile and thickness.
REAL_BLANK = float(os.environ.get("REAL_BLANK", 0.0))
if REAL_BLANK > 0:
    WIDE = True
    for _k, _v in dict(SAMPLES="16", FINISH="0.12", PLATED="0.08").items():
        os.environ.setdefault(_k, _v)
if WIDE:
    for _k, _v in dict(EXTRA_ASSETS="1", TWEEZERS="0.15", TOUCH_KEYS="0.2", BG_EXTRA="0.45", FINISH="0.25",
                       PLATED="0.15", AMERICAN="0.85", SAMPLES="12,16,24", CAM_RETRY="8").items():
        os.environ.setdefault(_k, _v)
FAMILY_CYCLE = os.environ.get("FAMILY_CYCLE") == "1"
# Family order for FAMILY_CYCLE: the original 12, then catalog additions (or FAMILIES=SC1,KW1,...).
CYCLE = os.environ["FAMILIES"].split(",") if os.environ.get("FAMILIES") else \
    list(FAMILY_WEIGHTS) + [f for f in FAMILY_NAMES if f not in FAMILY_WEIGHTS]
# Clear-preset camera ranges, overridable for harder handheld benchmarks (e.g. TILT_MAX=15).
TILT_MAX = float(os.environ.get("TILT_MAX", 6))
# Relative weight of coloured (anodised or painted) keys among metal finishes; 6 in training.
BRAND_HEADS = float(os.environ.get("BRAND_HEADS", 0))  # WIDE only: chance of the usual head for the key's brand
COLOR_WEIGHT = float(os.environ.get("COLOR_WEIGHT", 6))
SPAN_MIN = float(os.environ.get("SPAN_MIN", 0.5))
TILT_MIN = float(os.environ.get("TILT_MIN", 0))
# TILT_AXIS=long: the camera tilts about the key's long axis (a key held by its bow and rolled), the
# handheld case where the far face and side wall become visible. Default: random azimuth.
TILT_AXIS = os.environ.get("TILT_AXIS", "")
# HANDHELD=1: the key is often lifted off the surface (held in the air, background out of focus),
# fingertips hold the head and sometimes lie across the blade back, tilt is uniform in
# [TILT_MIN, TILT_MAX]. Labels are amodal, so occluded outline stays labelled.
HANDHELD = os.environ.get("HANDHELD") == "1"
# PLATED: fraction of keys with a dark coating (black nickel, paint) and bright milled grooves and cuts.
PLATED = float(os.environ.get("PLATED", 0.0))
# AMERICAN=p: American Lock keys get the American bow and wide neck (short or long) with probability p.
# Off by default so earlier recipes render the same scenes.
AMERICAN = float(os.environ.get("AMERICAN", 0.0))
# REAL_SHAPE=p (geometry.py): keys with the shapes measured on real photos. Their grooves are wide and run
# 1 to 9 mm past the shoulder before the cutter lifts out. The other keys' grooves end squarely 1.0 to
# 2.5 mm behind the shoulder, a cue that real photos lack.
LENS = os.environ.get("LENS", "")  # e.g. "22,30": phone main camera range (35 mm equivalent)
# SAMPLES: Cycles sample counts drawn per scene (OptiX denoised). 16 looks the same as 24 to 48 at a
# fraction of the time; the default keeps earlier recipes' draws.
SAMPLES = [int(x) for x in os.environ.get("SAMPLES", "24,32,48").split(",")]
# CAM_RETRY (render_wide): camera redraws per view when a view is rejected.
CAM_RETRY = int(os.environ.get("CAM_RETRY", 0))
# render_wide acceptance: occluded share of the blade and of the band holding the cuts.
MAX_OCC_BLADE = float(os.environ.get("MAX_OCC_BLADE", 0.25))
MAX_OCC_CUTS = float(os.environ.get("MAX_OCC_CUTS", 0.15))
# Real-photo conditions, each a probability per scene and off by default (earlier recipes render the same
# scenes; each draws from its own random stream):
# TWEEZERS: tweezers grip the head or the blade back (the key is lifted).
# TOUCH_KEYS: another key touches or overlaps the tip, lying on top (clear of the cuts) or underneath.
# BG_EXTRA: a cloth, felt, cutting-mat, printed-paper, glossy or palm surface instead of the drawn one.
# FINISH: printed (patterned) keys, worn plating, patina or heavy grime.
TWEEZERS = float(os.environ.get("TWEEZERS", 0.0))
TOUCH_KEYS = float(os.environ.get("TOUCH_KEYS", 0.0))
BG_EXTRA = float(os.environ.get("BG_EXTRA", 0.0))
FINISH = float(os.environ.get("FINISH", 0.0))
# FINGER_BACK: chance of a thumb against the blade back in HANDHELD scenes (0.2 in earlier sets).
FINGER_BACK = float(os.environ.get("FINGER_BACK", 0.2))
# BLADE_ONLY=1 (render_wide with REAL_BLANK=1): render just a window around the blade, all that the reader and the
# calibrator look at, in a fraction of the time. The files are the window; labels are in its pixels.
BLADE_ONLY = os.environ.get("BLADE_ONLY") == "1"
# EXTRA_ASSETS=1 adds data/assets_extra (engine/fetch_assets.py --extra) to the HDRI and texture pools.
if os.environ.get("EXTRA_ASSETS") == "1":
    HDRIS += sorted((ROOT / "data/assets_extra/hdri").glob("*.hdr"))
    TEXTURES += sorted((ROOT / "data/assets_extra/tex").glob("*_diff.jpg"))


# ---------------------------------------------------------------- utilities
def setup_render(rng, res):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
    sc.cycles.samples = rng.choice(SAMPLES)
    # Keep render data between the views of a scene (measured: about a third less time per view).
    sc.render.use_persistent_data = True
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX"
    sc.cycles.max_bounces = 6
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = rng.randint(80, 96)
    sc.view_settings.view_transform = rng.choice(["AgX", "AgX", "Filmic", "Standard"])
    sc.view_settings.exposure = rng.uniform(-1.0, 0.3)
    return sc


def node_mat(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, mat.node_tree.nodes, mat.node_tree.links, mat.node_tree.nodes["Principled BSDF"]


def metal_material(rng, name="metal", kind=None):
    mat, nodes, links, b = node_mat(name)
    kind = kind or rng.choices(["brass", "nickel", "steel", "gold", "copper", "color"], [45, 30, 8, 7, 4, COLOR_WEIGHT])[0]
    base = {
        "brass": (rng.uniform(0.75, 0.92), rng.uniform(0.55, 0.70), rng.uniform(0.25, 0.40)),
        "nickel": (rng.uniform(0.70, 0.82),) * 3,
        "steel": (rng.uniform(0.55, 0.68),) * 3,
        "gold": (0.95, rng.uniform(0.72, 0.80), rng.uniform(0.35, 0.45)),
        "copper": (0.85, 0.50, 0.35),
        "color": tuple(rng.uniform(0.1, 0.9) for _ in range(3)),
    }[kind]
    b.inputs["Base Color"].default_value = (*base, 1)
    b.inputs["Metallic"].default_value = 1.0 if kind != "color" else rng.uniform(0.6, 1.0)
    rough = rng.uniform(0.08, 0.38)
    # Roughness variation and grime from noise.
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(200, 3000)
    noise.inputs["Detail"].default_value = 8
    ramp = nodes.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value = rough * 0.7
    ramp.inputs["To Max"].default_value = min(1.0, rough * 1.5)
    links.new(noise.outputs["Fac"], ramp.inputs["Value"])
    links.new(ramp.outputs["Result"], b.inputs["Roughness"])
    # Brushed / scratched micro-surface.
    scratch = nodes.new("ShaderNodeTexNoise")
    scratch.inputs["Scale"].default_value = rng.uniform(800, 4000)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1, rng.uniform(20, 120), 1)
    coord = nodes.new("ShaderNodeTexCoord")
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], scratch.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = rng.uniform(0.0, 0.04)
    bump.inputs["Distance"].default_value = 0.00002
    links.new(scratch.outputs["Fac"], bump.inputs["Height"])
    # Low-frequency undulation: real key faces are not optically flat.
    wave = nodes.new("ShaderNodeTexNoise")
    wave.inputs["Scale"].default_value = rng.uniform(0.02, 0.08)
    wave.inputs["Detail"].default_value = 0
    links.new(coord.outputs["Object"], wave.inputs["Vector"])
    bump2 = nodes.new("ShaderNodeBump")
    bump2.inputs["Strength"].default_value = rng.choice([0.0, rng.uniform(0.0, 0.03), rng.uniform(0.02, 0.07)])
    bump2.inputs["Distance"].default_value = 0.05
    links.new(wave.outputs["Fac"], bump2.inputs["Height"])
    links.new(bump.outputs["Normal"], bump2.inputs["Normal"])
    links.new(bump2.outputs["Normal"], b.inputs["Normal"])
    if rng.random() < 0.4:  # tarnish / dirt
        dirt = nodes.new("ShaderNodeTexNoise")
        dirt.inputs["Scale"].default_value = rng.uniform(100, 800)
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["Factor"].default_value = rng.uniform(0.1, 0.45)
        mix.inputs["A"].default_value = (*base, 1)
        mix.inputs["B"].default_value = (base[0] * 0.35, base[1] * 0.32, base[2] * 0.28, 1)
        mult = nodes.new("ShaderNodeMath")
        mult.operation = "MULTIPLY"
        mult.inputs[1].default_value = rng.uniform(0.2, 0.6)
        links.new(dirt.outputs["Fac"], mult.inputs[0])
        links.new(mult.outputs["Value"], mix.inputs["Factor"])
        links.new(mix.outputs["Result"], b.inputs["Base Color"])
    return mat


def plastic_material(rng):
    mat, nodes, links, b = node_mat("plastic")
    b.inputs["Base Color"].default_value = (*[rng.random() ** 1.5 for _ in range(3)], 1)
    b.inputs["Roughness"].default_value = rng.uniform(0.25, 0.7)
    return mat


def skin_material(rng):
    mat, nodes, links, b = node_mat("skin")
    tone = rng.uniform(0.25, 1.0)
    b.inputs["Base Color"].default_value = (0.8 * tone, 0.55 * tone, 0.42 * tone, 1)
    b.inputs["Roughness"].default_value = rng.uniform(0.4, 0.6)
    b.inputs["Subsurface Weight"].default_value = 0.3
    b.inputs["Subsurface Radius"].default_value = (0.004, 0.002, 0.001)
    return mat


def real_finger_materials(rng):
    """Skin with pores, creases and blotches, and a nail."""
    mat, nodes, links, b = node_mat("skin")
    t = rng.random()  # light to dark
    base = [a * (1 - t) + c * t for a, c in zip((0.72, 0.42, 0.31), (0.12, 0.055, 0.032))]
    b.inputs["Roughness"].default_value = rng.uniform(0.35, 0.6)
    b.inputs["Subsurface Weight"].default_value = rng.uniform(0.1, 0.3)
    b.inputs["Subsurface Radius"].default_value = (0.0035, 0.0012, 0.0006)
    coord = nodes.new("ShaderNodeTexCoord")
    blotch = nodes.new("ShaderNodeTexNoise")
    blotch.inputs["Scale"].default_value = rng.uniform(100, 260)  # object coordinates in metres
    links.new(coord.outputs["Object"], blotch.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.3, 0.7
    k = rng.uniform(0.7, 0.9)
    ramp.color_ramp.elements[0].color = (base[0], base[1] * k, base[2] * k, 1)
    ramp.color_ramp.elements[1].color = (*base, 1)
    links.new(blotch.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    pores = nodes.new("ShaderNodeTexVoronoi")
    pores.inputs["Scale"].default_value = rng.uniform(1800, 3200)
    links.new(coord.outputs["Object"], pores.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = rng.uniform(0.15, 0.45)
    bump.inputs["Distance"].default_value = 0.0001
    links.new(pores.outputs["Distance"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], b.inputs["Normal"])
    nail, _, _, n = node_mat("nail")
    n.inputs["Base Color"].default_value = (*[min(1.0, c * f) for c, f in zip(base, (1.12, 1.2, 1.25))], 1)
    n.inputs["Roughness"].default_value = rng.uniform(0.15, 0.4)
    n.inputs["Coat Weight"].default_value = rng.uniform(0.0, 0.6)
    return mat, nail


def finger_mesh(rng, sx, sy, sz):
    """A finger along y (metres) with its tip at +sy and its body running back past -sy: rounded tip,
    slightly thicker joints with skin folds, a flattened pad and a nail on the upper side (+z)."""
    n, m = 40, 90
    y0, y1 = -2.2 * sy, sy
    joint, fold = sy - 3.2 * sx, 0.035 * sx
    ys = y1 - (y1 - y0) * np.linspace(0, 1, m) ** 1.6
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    nail_len, nail_w = rng.uniform(1.0, 1.5) * sx, rng.uniform(0.6, 0.8)
    verts, faces, nail = [], [], []
    for y in ys:
        d = (y1 - y) / (1.25 * sx)
        w = math.sqrt(max(1 - (1 - min(d, 1.0)) ** 2, 1e-4)) * (1 + 0.05 * min((y1 - y) / (4 * sx), 2.0))
        w *= 1 + 0.05 * math.exp(-((y - joint) / (0.7 * sx)) ** 2)
        folds = sum(math.exp(-((y - joint - o * sx) / (0.06 * sx)) ** 2) for o in (-0.22, 0.0, 0.2))
        for t in a:
            x, z = math.cos(t), math.sin(t)
            rr = w - fold / sx * folds * (0.6 + 0.4 * abs(z))
            zz = z * (0.9 if z < 0 else 1.0)
            if z > 0 and 0.15 * sx < y1 - y < 0.15 * sx + nail_len and abs(x) < nail_w:
                zz = min(zz, 0.9) + 0.02
            verts.append((x * rr * sx, y, zz * rr * sz))
    for i in range(m - 1):
        for j in range(n):
            k = (j + 1) % n
            faces.append((i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j))
            ym, t = (ys[i] + ys[i + 1]) / 2, a[j] + math.pi / n
            nail.append(math.sin(t) > 0.3 and abs(math.cos(t)) < nail_w and 0.15 * sx < y1 - ym < 0.15 * sx + nail_len)
    faces.append(tuple(range(n)))
    nail.append(False)
    me = bpy.data.meshes.new("finger")
    me.from_pydata(verts, [], faces)
    for f, is_nail in zip(me.polygons, nail):
        f.use_smooth, f.material_index = True, int(is_nail)
    me.update()
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    fo = bpy.data.objects.new("finger", me)
    bpy.context.collection.objects.link(fo)
    return fo


# ------------------------------------------------------------------- key mesh
def poly_to_object(poly, name, thickness, z_center=0.0):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "2D"
    cu.fill_mode = "BOTH"
    cu.extrude = thickness / 2
    for ring in [poly.exterior, *poly.interiors]:
        pts = list(ring.coords)[:-1]
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for p, (x, y) in zip(sp.points, pts):
            p.co = (x, y, z_center, 1)
        sp.use_cyclic_u = True
    obj = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.active_object
    obj.data.materials.clear()
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def groove_cutter(rng, x0, x1, y0, y1, z_face, face, depth, kind=None, radius=None):
    """Prism along x whose (y, z) cross-section is a V, trapezoid, rounded channel or edge rabbet. With a
    radius (mm) the end at x0 rises out of the face along the arc of a milling cutter."""
    import bmesh
    kind = kind or rng.choice(["V", "trap", "round"])
    w = y1 - y0
    ym = (y0 + y1) / 2
    eps = 0.3  # extend above the face so the cut is clean
    if kind == "V":
        sec = [(y0, eps), (ym, -depth), (y1, eps)]
    elif kind == "trap":
        inset = w * rng.uniform(0.15, 0.35)
        sec = [(y0, eps), (y0 + inset, -depth), (y1 - inset, -depth), (y1, eps)]
    elif kind == "rabbet":
        wall = rng.uniform(0.0, 0.25)  # slightly sloped step wall
        sec = [(y0, eps), (y0, -depth), (y1, -depth), (y1 + wall, eps)]
    else:
        sec = [(y0, eps)] + [(ym - w / 2 * math.cos(a), -depth * math.sin(a)) for a in np.linspace(0.15, math.pi - 0.15, 12)] + [(y1, eps)]
    stops = [(x0, 0.0), (x1, 0.0)]  # (x, lift)
    if radius:
        run = math.sqrt(2 * radius * depth)
        stops = [(x0 - run * k / 8, (run * k / 8) ** 2 / (2 * radius)) for k in range(8, 0, -1)] + stops
    bm = bmesh.new()
    n = len(sec)
    # The top of the prism stays level so that the lifted sections still clear the face.
    rings = [[bm.verts.new((x, y, z_face + face * (z if z > 0 else z + lift))) for y, z in sec] for x, lift in stops]
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new([a[i], a[j], b[j], b[i]])
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("groove")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("groove", me)
    bpy.context.collection.objects.link(obj)
    return obj


def chamfer_bitting_edge(obj, f, blade_len, rng):
    """Chamfer the bitting edge on one face (or both), as left by deburring after cutting.

    The visible face-plane edge then sits inside the true outline; labels stay on the outline.
    """
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    t = f.thickness
    faces = [rng.choice([1, -1])] if rng.random() < 0.75 else [1, -1]
    edges = []
    for e in bm.edges:
        v0, v1 = e.verts
        if len(e.link_faces) != 2:
            continue
        zs = (v0.co.z, v1.co.z)
        on_face = [fz for fz in faces if all(abs(z - fz * t / 2) < 1e-3 for z in zs)]
        if not on_face:
            continue
        if not all(0.2 < v.co.x < blade_len - 0.3 and v.co.y > 0.35 * f.blade_h for v in (v0, v1)):
            continue
        ns = [abs(fc.normal.z) for fc in e.link_faces]
        if min(ns) < 0.3 and max(ns) > 0.9:  # between the face plane and the cut side wall
            edges.append(e)
    if edges:
        w = rng.uniform(0.15, 0.6)
        bmesh.ops.bevel(bm, geom=edges, offset=w, offset_type="OFFSET", segments=1, profile=0.5,
                        affect="EDGES", clamp_overlap=True)
    bm.to_mesh(obj.data)
    bm.free()


def coating_material(rng):
    """Black nickel, paint or anodising over the blank: dark, from satin to glossy."""
    mat, nodes, links, b = node_mat("coat")
    v = rng.uniform(0.015, 0.09)
    tint = (v, v, v) if rng.random() < 0.6 else tuple(v * rng.uniform(0.6, 3.0) for _ in range(3))
    b.inputs["Base Color"].default_value = (*tint, 1)
    b.inputs["Metallic"].default_value = rng.uniform(0.2, 1.0)
    b.inputs["Roughness"].default_value = rng.uniform(0.15, 0.55)
    return mat


def milled_faces(obj, f, blade_len):
    """Face indices cut through the coating: keyway grooves and ledges, chamfers, and the bitting
    edge below the uncut blade (cut flanks and roots). Faces on the original blank stay coated."""
    t, H = f.thickness, f.blade_h
    out = []
    for p in obj.data.polygons:
        c, n = p.center, p.normal
        if abs(n.z) > 0.9 and abs(abs(c.z) - t / 2) < 0.02:
            continue  # original face plane
        if abs(n.z) < 0.3 and abs(c.z) < 0.1 * t:  # full-thickness outline wall
            if 0.2 < c.x < blade_len and 0.25 * H < c.y < 0.97 * H:
                out.append(p.index)  # cut flanks and roots
            continue
        out.append(p.index)  # grooves, rabbets, chamfers
    return out


def make_key(f, bitting, rng, mat, wear, head_style=None, plated=False):
    poly, meta = key_outline(f, bitting, rng, head_style=head_style, wear=wear)
    obj = poly_to_object(poly, "key", f.thickness)
    t = f.thickness
    grooves = []
    for (y0, y1, face, depth) in f.grooves:
        # Real keyways vary widely: jitter position and width so catalog families are not memorised.
        c = (y0 + y1) / 2 + rng.uniform(-0.6, 0.6)
        w = (y1 - y0) * rng.uniform(0.7, 1.7)
        grooves.append((c - w / 2, c + w / 2, face, min(depth * rng.uniform(0.8, 1.3), 0.42 * t), None))
    # Stepped ledges (rabbets) along the blade back, as on Schlage-style keyways.
    if rng.random() < 0.6:
        face = rng.choice([1, -1])
        grooves.append((-1.0, rng.uniform(0.4, 1.9), face, rng.uniform(0.2, 0.42) * t, "rabbet"))
        if rng.random() < 0.35:
            grooves.append((-1.0, rng.uniform(0.4, 1.9), -face, rng.uniform(0.2, 0.42) * t, "rabbet"))
    real = random.Random(repr((f.name, tuple(bitting), round(meta["blade_len"], 6), "grooves"))) if meta["real"] else None
    if real:
        run = real.uniform(1.0, 9.0)
        if real.random() < 0.8:  # one groove dominates a real blade's face
            i = real.randrange(len(grooves))
            y0, y1, face, depth, kind = grooves[i]
            c, w = (y0 + y1) / 2, real.uniform(1.6, 3.0)
            grooves[i] = (c - w / 2, c + w / 2, face, depth, kind)
        if real.random() < 0.3:  # shallow milled step along the bitting side
            grooves.append((real.uniform(0.45, 0.7) * f.blade_h, f.blade_h + 6.0, real.choice([1, -1]), real.uniform(0.05, 0.15) * t, "rabbet"))
    for (y0, y1, face, depth, kind) in grooves:
        x0 = -2.5 + rng.uniform(0, 1.5)
        radius = None
        if real:
            x0 = -max(0.3, run + real.uniform(-1.0, 1.0))
            radius = real.uniform(8.0, 30.0) if real.random() < 0.8 else None
        x1 = meta["blade_len"] + 3
        c = groove_cutter(rng, x0, x1, y0, y1, face * t / 2, face, depth, kind, radius)
        mod = obj.modifiers.new("groove", "BOOLEAN")
        mod.object = c
        mod.operation = "DIFFERENCE"
        mod.solver = "MANIFOLD"
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(c)
    if rng.random() < 0.5:
        chamfer_bitting_edge(obj, f, meta["blade_len"], rng)
    bev = obj.modifiers.new("bevel", "BEVEL")
    bev.width = rng.uniform(0.05, 0.18)
    bev.segments = 2
    bev.limit_method = "ANGLE"
    obj.data.materials.clear()
    if plated:
        # Plated keys: the coating covers the blank, milling exposes bright metal underneath.
        obj.data.materials.append(coating_material(rng))
        obj.data.materials.append(metal_material(rng, "bare", kind=rng.choice(["nickel", "steel", "brass"])))
        milled = set(milled_faces(obj, f, meta["blade_len"]))
        for poly_face in obj.data.polygons:
            poly_face.material_index = 1 if poly_face.index in milled else 0
        mat = obj.data.materials[0]
    else:
        obj.data.materials.append(mat)
        for poly_face in obj.data.polygons:
            poly_face.material_index = 0
    if rng.random() < 0.6:
        head_region = poly.intersection(box(-200, -200, -4.0, 200))
        if not head_region.is_empty:
            c = head_region.representative_point()
            for face in ([1, -1] if rng.random() < 0.5 else [rng.choice([1, -1])]):
                bpy.ops.object.text_add()
                tx = bpy.context.active_object
                tx.data.body = rng.choice(["SCHLAGE", "KWIKSET", "DO NOT DUPLICATE", "USA", "WEISER", "ILCO", "HY-KO",
                                           "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(rng.randint(3, 8)))])
                tx.data.size = rng.uniform(1.6, 3.2)
                tx.data.extrude = rng.uniform(0.02, 0.06)
                tx.data.align_x = "CENTER"
                tx.data.align_y = "CENTER"
                tx.location = (c.x, c.y, face * t / 2)
                tx.rotation_euler = (0 if face > 0 else math.pi, 0, rng.choice([0, math.pi / 2, -math.pi / 2]) + rng.uniform(-0.1, 0.1))
                bpy.ops.object.convert(target="MESH")
                tx = bpy.context.active_object
                tx.data.materials.clear()
                tx.data.materials.append(mat)
                tx.parent = obj
        bpy.context.view_layer.objects.active = obj
    cap = None
    if rng.random() < 0.15:
        head = poly.intersection(box(-200, -200, -rng.uniform(2.5, 4.0), 200))
        if not head.is_empty and head.geom_type == "Polygon":
            head = head.buffer(rng.uniform(0.5, 1.5), join_style=1)
            cap = poly_to_object(head, "cap", t + rng.uniform(1.5, 4.0))
            cap.data.materials.append(plastic_material(rng))
            cap.parent = obj
    return obj, poly, meta


def finish_material(rng, kind):
    """Worn plating (nickel over brass), patina or heavy grime: two metals or a metal and a deposit,
    mixed by a noise mask."""
    mat, nodes, links, b = node_mat(kind)
    nickel = (rng.uniform(0.7, 0.82),) * 3
    brass = (rng.uniform(0.75, 0.9), rng.uniform(0.55, 0.68), rng.uniform(0.25, 0.38))
    if kind == "worn":
        a, c, metal_c = nickel, brass, 1.0
    elif kind == "patina":
        a = brass if rng.random() < 0.7 else nickel
        c = rng.choice([(0.25, 0.42, 0.33), (0.30, 0.22, 0.12), (0.18, 0.30, 0.28)])
        metal_c = 0.1
    else:  # grime
        a = brass if rng.random() < 0.6 else nickel
        g = rng.uniform(0.04, 0.15)
        c, metal_c = (g * 1.2, g, g * 0.8), 0.2
    coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(0.2, 1.5)  # object coordinates in mm
    noise.inputs["Detail"].default_value = rng.uniform(4, 12)
    links.new(coord.outputs["Object"], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    lo = rng.uniform(0.35, 0.6)
    ramp.color_ramp.elements[0].position = lo
    ramp.color_ramp.elements[1].position = lo + rng.uniform(0.02, 0.2)
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*a, 1)
    mix.inputs["B"].default_value = (*c, 1)
    links.new(ramp.outputs["Color"], mix.inputs["Factor"])
    links.new(mix.outputs["Result"], b.inputs["Base Color"])
    met = nodes.new("ShaderNodeMapRange")
    met.inputs["To Min"].default_value = 1.0
    met.inputs["To Max"].default_value = metal_c
    links.new(ramp.outputs["Color"], met.inputs["Value"])
    links.new(met.outputs["Result"], b.inputs["Metallic"])
    rough = nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = rng.uniform(0.1, 0.35)
    rough.inputs["To Max"].default_value = rng.uniform(0.4, 0.9)
    links.new(ramp.outputs["Color"], rough.inputs["Value"])
    links.new(rough.outputs["Result"], b.inputs["Roughness"])
    return mat


def printed_material(rng):
    """Decorative printed or painted key faces: a photo texture or a bold procedural pattern."""
    mat, nodes, links, b = node_mat("printed")
    coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (rng.uniform(0.02, 0.15),) * 3
    mapping.inputs["Rotation"].default_value[2] = rng.uniform(0, math.pi)
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    if TEXTURES and rng.random() < 0.5:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(rng.choice(TEXTURES)))
        out = tex.outputs["Color"]
    else:
        tex = nodes.new(rng.choice(["ShaderNodeTexVoronoi", "ShaderNodeTexWave", "ShaderNodeTexMagic", "ShaderNodeTexChecker"]))
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*[rng.random() for _ in range(3)], 1)
        ramp.color_ramp.elements[1].color = (*[rng.random() for _ in range(3)], 1)
        links.new(tex.outputs[1] if tex.bl_idname == "ShaderNodeTexChecker" else tex.outputs[0], ramp.inputs["Fac"])
        out = ramp.outputs["Color"]
    links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    hsv = nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = rng.uniform(0.8, 2.0)
    hsv.inputs["Value"].default_value = rng.uniform(0.6, 1.3)
    links.new(out, hsv.inputs["Color"])
    links.new(hsv.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = rng.uniform(0.0, 0.5)
    b.inputs["Roughness"].default_value = rng.uniform(0.1, 0.5)
    b.inputs["Coat Weight"].default_value = rng.uniform(0.0, 1.0)
    return mat


def apply_finish(obj, f, meta, rng):
    """Replaces the key's material (not plated keys) with a FINISH kind; returns its name."""
    kind = rng.choice(["printed", "printed", "worn", "patina", "grime"])
    obj.data.materials.clear()
    if kind == "printed":  # print on the blank faces, bright metal where milled
        obj.data.materials.append(printed_material(rng))
        obj.data.materials.append(metal_material(rng, "bare", kind=rng.choice(["nickel", "steel", "brass"])))
        milled = set(milled_faces(obj, f, meta["blade_len"]))
        for face in obj.data.polygons:
            face.material_index = 1 if face.index in milled else 0
    else:
        obj.data.materials.append(finish_material(rng, kind))
        for face in obj.data.polygons:
            face.material_index = 0
    return kind


# ------------------------------------------------------------------- scene
EXTRA_BG = ("felt", "cloth", "mat", "print", "glossy", "palm")


def extra_background(plane, rng, modes=EXTRA_BG):
    """Surfaces seen in real key photos but missing from the texture pool."""
    mode = rng.choice(list(modes))
    mat, nodes, links, b = node_mat("bg2")
    coord = nodes.new("ShaderNodeTexCoord")
    hue = rng.random()
    if mode in ("felt", "cloth"):
        col = (rng.uniform(0.35, 0.8), rng.uniform(0.0, 0.08), rng.uniform(0.0, 0.08)) if rng.random() < 0.35 else \
            tuple(rng.uniform(0.02, 0.8) ** 1.3 for _ in range(3))
        b.inputs["Base Color"].default_value = (*col, 1)
        b.inputs["Roughness"].default_value = rng.uniform(0.75, 1.0)
        b.inputs["Sheen Weight"].default_value = rng.uniform(0.2, 1.0)
        tex = nodes.new("ShaderNodeTexNoise" if mode == "felt" else "ShaderNodeTexWave")
        if mode == "cloth":
            tex.wave_type = "BANDS"
            tex.inputs["Scale"].default_value = rng.uniform(800, 3000)
            tex.inputs["Distortion"].default_value = rng.uniform(0, 4)
        else:
            tex.inputs["Scale"].default_value = rng.uniform(1500, 6000)
        links.new(coord.outputs["Object"], tex.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = rng.uniform(0.1, 0.5)
        links.new(tex.outputs[1] if mode == "cloth" else tex.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], b.inputs["Normal"])
    elif mode in ("mat", "print"):
        brick = nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.0 if mode == "mat" else rng.uniform(0, 0.5)
        cell = rng.uniform(0.005, 0.02) if mode == "mat" else rng.uniform(0.002, 0.008)
        brick.inputs["Brick Width"].default_value = cell if mode == "mat" else cell * rng.uniform(2, 12)
        brick.inputs["Row Height"].default_value = cell
        brick.inputs["Mortar Size"].default_value = cell * rng.uniform(0.04, 0.15)
        brick.inputs["Scale"].default_value = 1.0
        if mode == "mat":
            base = rng.choice([(0.02, 0.15, 0.06), (0.02, 0.05, 0.15), (0.02, 0.02, 0.02), (0.3, 0.3, 0.3)])
            line = (0.6, 0.6, 0.55) if rng.random() < 0.7 else (0.7, 0.6, 0.1)
        else:
            v = rng.uniform(0.75, 0.95)
            base, line = (v, v, v * 0.97), (v, v, v)
            brick.inputs["Color2"].default_value = (0.1, 0.1, 0.12, 1)  # rows of print
            brick.inputs["Bias"].default_value = rng.uniform(-1, -0.4)
        brick.inputs["Color1"].default_value = (*base, 1)
        if mode == "mat":
            brick.inputs["Color2"].default_value = (*base, 1)
        brick.inputs["Mortar"].default_value = (*line, 1)
        links.new(coord.outputs["Object"], brick.inputs["Vector"])
        links.new(brick.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = rng.uniform(0.4, 0.9)
    elif mode in ("graph", "lined"):  # strong straight lines that can run parallel to the blade
        brick = nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.0
        cell = rng.uniform(0.002, 0.007) if mode == "graph" else rng.uniform(0.006, 0.01)
        brick.inputs["Brick Width"].default_value = cell if mode == "graph" else 5.0
        brick.inputs["Row Height"].default_value = cell
        brick.inputs["Mortar Size"].default_value = rng.uniform(0.00012, 0.0003)
        brick.inputs["Mortar Smooth"].default_value = rng.uniform(0.0, 0.5)
        brick.inputs["Scale"].default_value = 1.0
        v = rng.uniform(0.8, 0.97)
        paper = (v, v, v * rng.uniform(0.9, 1.0))
        line = rng.choice([(0.45, 0.6, 0.8), (0.55, 0.55, 0.55), (0.4, 0.7, 0.5), (0.75, 0.45, 0.45)])
        brick.inputs["Color1"].default_value = (*paper, 1)
        brick.inputs["Color2"].default_value = (*paper, 1)
        brick.inputs["Mortar"].default_value = (*line, 1)
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value[2] = rng.uniform(0, math.pi)
        links.new(coord.outputs["Object"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], brick.inputs["Vector"])
        links.new(brick.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = rng.uniform(0.6, 0.95)
    elif mode == "glossy":
        g = rng.uniform(0.01, 0.4)
        b.inputs["Base Color"].default_value = (g * rng.uniform(0.6, 1.4), g, g * rng.uniform(0.6, 1.4), 1)
        b.inputs["Roughness"].default_value = rng.uniform(0.02, 0.2)
        b.inputs["Coat Weight"].default_value = rng.uniform(0.3, 1.0)
    else:  # palm of a hand
        tone = rng.uniform(0.25, 1.0)
        b.inputs["Base Color"].default_value = (0.8 * tone, 0.55 * tone, 0.42 * tone, 1)
        b.inputs["Roughness"].default_value = rng.uniform(0.35, 0.6)
        b.inputs["Subsurface Weight"].default_value = 0.3
        b.inputs["Subsurface Radius"].default_value = (0.004, 0.002, 0.001)
        crease = nodes.new("ShaderNodeTexWave")
        crease.inputs["Scale"].default_value = rng.uniform(20, 80)
        crease.inputs["Distortion"].default_value = rng.uniform(5, 15)
        links.new(coord.outputs["Object"], crease.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = rng.uniform(0.1, 0.4)
        links.new(crease.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], b.inputs["Normal"])
    _ = hue
    plane.data.materials.clear()
    plane.data.materials.append(mat)
    return mode


def background(rng):
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0, 0, 0))
    plane = bpy.context.active_object
    mat, nodes, links, b = node_mat("bg")
    mode = rng.choices(["texture", "paper", "noise"], [65, 20, 15])[0]
    if mode == "texture" and TEXTURES:
        tex_path = rng.choice(TEXTURES)
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(tex_path))
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (rng.uniform(2, 15),) * 3
        mapping.inputs["Rotation"].default_value[2] = rng.uniform(0, math.pi)
        coord = nodes.new("ShaderNodeTexCoord")
        links.new(coord.outputs["UV"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        hsv = nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Hue"].default_value = rng.uniform(0.4, 0.6) if rng.random() < 0.3 else 0.5
        hsv.inputs["Value"].default_value = rng.uniform(0.6, 1.4)
        links.new(tex.outputs["Color"], hsv.inputs["Color"])
        links.new(hsv.outputs["Color"], b.inputs["Base Color"])
        rough_path = Path(str(tex_path).replace("_diff.jpg", "_rough.jpg"))
        if rough_path.exists():
            rt = nodes.new("ShaderNodeTexImage")
            rt.image = bpy.data.images.load(str(rough_path))
            rt.image.colorspace_settings.name = "Non-Color"
            links.new(mapping.outputs["Vector"], rt.inputs["Vector"])
            links.new(rt.outputs["Color"], b.inputs["Roughness"])
        b.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1)
    elif mode == "paper":
        v = rng.uniform(0.55, 0.95)
        tint = [v * rng.uniform(0.92, 1.0) for _ in range(3)]
        b.inputs["Base Color"].default_value = (*tint, 1)
        b.inputs["Roughness"].default_value = rng.uniform(0.6, 1.0)
    else:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = rng.uniform(5, 400)
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*[rng.random() for _ in range(3)], 1)
        ramp.color_ramp.elements[1].color = (*[rng.random() for _ in range(3)], 1)
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = rng.uniform(0.3, 1.0)
    plane.data.materials.append(mat)
    return plane, mode


def world(rng):
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(rng.choice(HDRIS)))
    mapping = nt.nodes.new("ShaderNodeMapping")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping.inputs["Rotation"].default_value[2] = rng.uniform(0, 2 * math.pi)
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    bgn = nt.nodes["Background"]
    bgn.inputs["Strength"].default_value = rng.uniform(0.3, 1.3)
    nt.links.new(env.outputs["Color"], bgn.inputs["Color"])


_cast = {}


def balance_world(rng):
    """Phones balance white: take most of the colour cast out of the scene's HDRI."""
    nt = bpy.context.scene.world.node_tree
    env = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeTexEnvironment")
    img = env.image
    if img.filepath not in _cast:
        w, h = img.size
        a = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(a)
        a = a.reshape(h, w, 4)[h // 2:, ::4, :3]  # the upper half, where the light comes from
        _cast[img.filepath] = np.minimum(a, 20.0).mean((0, 1)) + 1e-4
    c = _cast[img.filepath]
    k = (c @ [0.2126, 0.7152, 0.0722] / c) ** rng.uniform(0.6, 1.0)
    w = bpy.context.scene.world.cycles  # rebuilt for every view, as each turns the HDRI: half its resolution is enough
    w.sampling_method, w.sample_map_resolution = "MANUAL", 512
    m = nt.nodes.new("ShaderNodeVectorMath")
    m.operation = "MULTIPLY"
    m.inputs[1].default_value = tuple(float(v) for v in k)
    nt.links.new(env.outputs["Color"], m.inputs[0])
    nt.links.new(m.outputs[0], nt.nodes["Background"].inputs["Color"])


def photographer(cam, target, rng):
    """The phone around the lens and the head and hand behind it. A flat key face mirrors them, which is why faces are
    often dark in photos while the milled slopes and the cut walls catch the light."""
    mat, _, _, b = node_mat("photographer")
    g = rng.uniform(0.01, 0.12)
    b.inputs["Base Color"].default_value = (g * rng.uniform(0.8, 1.3), g, g * rng.uniform(0.8, 1.2), 1)
    b.inputs["Roughness"].default_value = 0.8
    back = (cam.location - Vector(target)).normalized()
    quat = back.to_track_quat("Z", "Y")
    parts = []
    if rng.random() < 0.85:  # the lens sits near one end of the phone
        parts.append(((0.075, 0.155), Vector((rng.uniform(-0.02, 0.02), rng.choice([-1, 1]) * rng.uniform(0.04, 0.065), 0.006))))
    if rng.random() < 0.7:
        r = rng.uniform(0.16, 0.45)
        parts.append(((r, r * rng.uniform(1.0, 2.0)), Vector((rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(0.12, 0.4)))))
    turn = rng.uniform(0, 2 * math.pi)
    for (w, h), off in parts:
        bpy.ops.mesh.primitive_circle_add(vertices=24, radius=0.5, fill_type="NGON")
        o = bpy.context.active_object
        o.scale = (w * 1.12, h * 1.12, 1)
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = quat @ Quaternion((0, 0, 1), turn)
        o.location = cam.location + (quat @ Quaternion((0, 0, 1), turn)) @ off
        o.data.materials.append(mat)
        o.visible_camera = False


def clear_sheet(nodes, links, roughness):
    """A thin plastic sheet: reflects like plastic but does not bend the view. The single refracting plane of the other
    modes never lets the light out again, so a tilted key behind it is seen up to 0.3 mm away from its labels."""
    fresnel, clear = nodes.new("ShaderNodeFresnel"), nodes.new("ShaderNodeBsdfTransparent")
    gloss, mix = nodes.new("ShaderNodeBsdfAnisotropic"), nodes.new("ShaderNodeMixShader")
    fresnel.inputs["IOR"].default_value = 1.5
    gloss.inputs["Roughness"].default_value = roughness
    links.new(fresnel.outputs[0], mix.inputs[0])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(gloss.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], next(n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial").inputs["Surface"])


def phone_look(sc, rng):
    """Contrast and colour nearer to a phone's than the plain view transforms."""
    sc.view_settings.view_transform, sc.view_settings.look = rng.choices(
        [("Standard", "None"), ("AgX", "AgX - Punchy"), ("AgX", "AgX - Medium High Contrast"), ("AgX", "AgX - High Contrast"),
         ("Filmic", "High Contrast"), ("Filmic", "Medium High Contrast")], [45, 12, 12, 11, 10, 10])[0]


def add_light(rng, kind, location, energy, size):
    ld = bpy.data.lights.new(kind, kind)
    ld.energy = energy
    if kind == "AREA":
        ld.size = size
    else:
        ld.shadow_soft_size = size
    lo = bpy.data.objects.new(kind, ld)
    lo.location = location
    bpy.context.collection.objects.link(lo)
    return lo


def look_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def add_tweezers(key, f, meta, poly, rng):
    """Tweezers gripping the key: one prong above it, one below, the tips at a grip point on the head
    or across the blade back (reaching at most 0.35 blade heights in, below the cut roots). Returns
    where they grip, or None."""
    from shapely.geometry import Point
    H, t = f.blade_h, f.thickness
    if rng.random() < 0.5:
        for _ in range(20):
            g = (rng.uniform(-20, -3), rng.uniform(-4, H + 4))
            if poly.buffer(-1.5).contains(Point(g)):
                break
        else:
            return None
        phi, where = math.pi + rng.uniform(-0.9, 0.9), "head"
    else:
        g = (rng.uniform(1.0, meta["blade_len"] * 0.75), rng.uniform(0.05, 0.35) * H)
        phi, where = -math.pi / 2 + rng.uniform(-0.7, 0.7), "back"
    L, w0, w1 = rng.uniform(60, 110), rng.uniform(1.2, 3.0), rng.uniform(6, 10)
    pt = rng.uniform(0.6, 1.1)
    prong = Polygon([(0, -w0 / 2), (L, -w1 / 2), (L, w1 / 2), (0, w0 / 2)]).buffer(0.3, join_style=1)
    coated = rng.random() < 0.3
    mat = plastic_material(rng) if coated else metal_material(rng, "tweezers", kind="steel")
    splay = math.radians(rng.uniform(2, 6))
    for side in (1, -1):
        o = poly_to_object(prong, "tweezer", pt)
        o.data.materials.append(mat)
        o.location = (g[0], g[1], side * (t / 2 + pt / 2 + 0.05))
        o.rotation_euler = (0, -side * splay, phi)
        o.parent = key
    return where


def add_cap(key, poly, t, rng):
    """A plastic cap over the bow."""
    head = poly.intersection(box(-200, -200, -rng.uniform(2.5, 4.0), 200))
    if not head.is_empty and head.geom_type == "Polygon":
        cap = poly_to_object(head.buffer(rng.uniform(0.5, 1.5), join_style=1), "cap", t + rng.uniform(1.5, 4.0))
        cap.data.materials.append(plastic_material(rng))
        cap.parent = key


def real_key(fam, rng, wear=0.0, seen=1, plated=False, finish=None, bitting=None, res=None):
    """A key like a real one (REAL_BLANK) of a family, its blade height within the makers' tolerance. Returns
    (object, blanks.Key, family with the blank's own sizes, bitting, metal)."""
    import realblank
    fam = replace(fam, blade_h=blanks.blade_height(fam.blade_h, rng))
    bitting = bitting or random_bitting(fam, rng)
    obj, k, metal = realblank.make(fam, bitting, rng, wear, seen, plated, finish, COLOR_WEIGHT if "COLOR_WEIGHT" in os.environ else 2.0,
                                   res or realblank.RES)
    return obj, k, replace(fam, thickness=k.t, blade_len=k.L), bitting, metal


def other_key(rng, real):
    """Another key for the scene. Returns (object, outline, family)."""
    f2 = FAMILIES[rng.choice(FAMILY_NAMES)] if rng.random() < 0.5 else random_family(rng)
    if real:
        import realblank
        k2, k, f2, _, _ = real_key(f2, rng, seen=rng.choice([1, -1]), res=realblank.RES_OTHER)
        return k2, k.P, f2
    k2, poly2, _ = make_key(f2, random_bitting(f2, rng), rng, metal_material(rng, "m2"), 0.0)
    return k2, poly2, f2


def add_touching_key(key, f, meta, rng, lift, real=False):
    """Another key touching or overlapping the tip (or the blade back near it). On top it stays clear of
    the cuts; underneath it may run under the blade, as keys on one ring do. Returns (key, mode, extra
    lift for the target key, outline) or None."""
    H, t = f.blade_h, f.thickness
    if real:
        k2, poly2, f2 = other_key(rng, True)
    else:
        f2 = FAMILIES[rng.choice(list(FAMILIES))] if rng.random() < 0.6 else random_family(rng)
        k2, poly2, _ = make_key(f2, random_bitting(f2, rng), rng, metal_material(rng, "m3"), 0.0)
    k2.scale = (MM, MM, MM)
    mode = "top" if rng.random() < 0.4 else "under"
    m = key.matrix_world
    to_w = lambda x, y: m @ Vector((x, y, 0))  # noqa: E731
    cut_zone = Polygon([tuple(to_w(x, y)[:2]) for x, y in
                        [(-3, 0.22 * H), (meta["blade_len"] - 1.0, 0.22 * H), (meta["blade_len"] - 1.0, H + 4), (-3, H + 4)]])
    blade_w = Polygon([tuple(to_w(x, y)[:2]) for x, y in [(-3, -1), (meta["blade_len"] + 1, -1), (meta["blade_len"] + 1, H + 1), (-3, H + 1)]])
    pts2 = list(poly2.exterior.coords)
    for _ in range(25):
        if rng.random() < 0.75:
            p = (meta["blade_len"] + rng.uniform(-2.5, 2.0), rng.uniform(-1.0, H + 1.0))
        else:
            p = (rng.uniform(0.4, 1.0) * meta["blade_len"], -rng.uniform(-0.5, 1.5))
        flip2 = rng.random() < 0.5
        k2.rotation_euler = (math.pi * flip2, 0, rng.uniform(0, 2 * math.pi))
        k2.location = (0, 0, 0)
        bpy.context.view_layer.update()
        v = rng.choice(pts2)
        vw = k2.matrix_world @ Vector((v[0], v[1], 0))
        pw = to_w(*p)
        k2.location = (pw.x - vw.x, pw.y - vw.y, 0)
        bpy.context.view_layer.update()
        w2 = Polygon([tuple((k2.matrix_world @ Vector((x, y, 0)))[:2]) for x, y in pts2])
        if not w2.is_valid or w2.intersection(blade_w).area > 0.6 * blade_w.area:
            continue
        if mode == "top" and w2.intersects(cut_zone):
            continue
        z_key = key.location.z
        if mode == "top":
            k2.location.z = z_key + (t / 2 + f2.thickness / 2 + 0.05) * MM
            return k2, mode, 0.0, poly2
        if lift > 0:  # in the air: the other key hangs just below
            k2.location.z = z_key - (t / 2 + f2.thickness / 2 + 0.05) * MM
            return k2, mode, 0.0, poly2
        k2.location.z = (f2.thickness / 2 + 0.05) * MM  # on the table; the target key rests on it
        return k2, mode, (f2.thickness + 0.1) * MM, poly2
    for ch in list(k2.children):
        bpy.data.objects.remove(ch)
    bpy.data.objects.remove(k2)
    return None


# ------------------------------------------------------------------- render
def face_homography(sc, cam, key, z_face):
    """3x3 H mapping key-frame mm (x, y) on the plane z=z_face to image pixels."""
    W, Hh = sc.render.resolution_x, sc.render.resolution_y
    src, dst = [], []
    for x in (-10, 0, 10, 20, 30):
        for y in (-5, 0, 5, 10):
            co = world_to_camera_view(sc, cam, key.matrix_world @ Vector((x, y, z_face)))
            src.append((x, y))
            dst.append((co.x * W, (1 - co.y) * Hh))
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(A))
    Hm = vt[-1].reshape(3, 3)
    return (Hm / Hm[2, 2]).tolist(), max(abs(co.z) for co in [world_to_camera_view(sc, cam, key.matrix_world @ Vector((0, 0, z_face)))])


def apply_h(Hm, x, y):
    Hm = np.asarray(Hm)
    p = Hm @ np.array([x, y, 1.0])
    return p[:2] / p[2]


def render_and_save(sc, path, H_vis, poly, out_dir, target=None):
    """Render once and write the JPEG. With a target, phone-style auto-exposure first: the 97th
    percentile of luminance inside the key outline is brought to `target` (just under clipping).
    Exposure only scales the view transform, so it is set on the finished render instead of from
    preview renders (same image to within 0.014/255, a third less time per view)."""
    from PIL import Image, ImageDraw
    bpy.ops.render.render(write_still=False)
    img = bpy.data.images["Render Result"]
    if target is not None:
        fmt = sc.render.image_settings.file_format
        tmp = out_dir / f"_meter_{os.getpid()}.bmp"
        sc.render.image_settings.file_format = "BMP"
        for _ in range(3):
            img.save_render(str(tmp), scene=sc)
            im = Image.open(tmp).convert("RGB").reduce(4)
            a = np.asarray(im, np.float32) / 255.0
            f = a.shape[1] / sc.render.resolution_x
            mask = Image.new("L", (a.shape[1], a.shape[0]), 0)
            ImageDraw.Draw(mask).polygon([tuple(apply_h(H_vis, x, y) * f) for x, y in poly.exterior.coords], fill=255)
            m = np.asarray(mask) > 0
            if m.sum() < 20:
                break
            lum = (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2])[m]
            p97 = float(np.percentile(lum, 97))
            if 0.72 < p97 < 0.9:
                break
            # View transforms are roughly logarithmic near the top; step exposure in stops.
            step = np.log2(target / max(p97, 0.02))
            if p97 >= 0.99:
                step = -1.5
            sc.view_settings.exposure = float(np.clip(sc.view_settings.exposure + step, -6, 4))
        tmp.unlink(missing_ok=True)
        sc.render.image_settings.file_format = fmt
    img.save_render(str(path), scene=sc)


_curves = {}


def tone_curve(sc, tmp):
    """Exposure (stops) and display value of a grey ramp under the scene's view transform and look."""
    from PIL import Image
    v = sc.view_settings
    k = (v.view_transform, v.look)
    if k not in _curves:
        ev = np.linspace(-12, 8, 512)
        px = np.ones((512, 4), np.float32)
        px[:, :3] = 2.0 ** ev[:, None]
        ramp = bpy.data.images.new("ramp", 512, 1, float_buffer=True)
        ramp.pixels.foreach_set(px.ravel())
        keep, v.exposure = v.exposure, 0.0
        ramp.save_render(str(tmp), scene=sc)
        v.exposure = keep
        bpy.data.images.remove(ramp)
        shown = np.asarray(Image.open(tmp).convert("L"), np.float32)[0] / 255
        _curves[k] = ev, np.maximum.accumulate(shown) + np.arange(512) * 1e-7
    return _curves[k]


def render_metered(sc, path, key_px, out_dir, target=None, window=None):
    """render_and_save for REAL_BLANK: the same metering of the key's highlights, from one dark test image and the
    view transform's own curve instead of trial and error, which spares two full image conversions."""
    from PIL import Image, ImageDraw
    bpy.ops.render.render(write_still=False)
    img, v = bpy.data.images["Render Result"], sc.view_settings
    if target is not None:
        s = sc.render.image_settings
        fmt, tmp = s.file_format, out_dir / f"_meter_{os.getpid()}.bmp"
        s.file_format = "BMP"
        ev, shown = tone_curve(sc, tmp)
        v.exposure = -2.0
        for _ in range(2):
            img.save_render(str(tmp), scene=sc)
            im = Image.open(tmp).convert("RGB").reduce(4)
            f = im.width / sc.render.resolution_x
            mask = Image.new("L", im.size, 0)
            ImageDraw.Draw(mask).polygon([(x * f, y * f) for x, y in key_px], fill=255)
            lum = (np.asarray(im, np.float32) @ np.float32([0.2126, 0.7152, 0.0722]) / 255)[np.asarray(mask) > 0]
            if lum.size < 20:
                break
            p97 = float(np.percentile(lum, 97))
            v.exposure = float(np.clip(v.exposure + np.interp(target, shown, ev) - np.interp(p97, shown, ev), -6, 5))
            if 0.05 < p97 < 0.97:
                break
        tmp.unlink(missing_ok=True)
        s.file_format = fmt
    if window is None:
        img.save_render(str(path), scene=sc)
        return
    s = sc.render.image_settings
    fmt, tmp = s.file_format, out_dir / f"_window_{os.getpid()}.bmp"
    s.file_format = "BMP"
    img.save_render(str(tmp), scene=sc)
    s.file_format = fmt
    Image.open(tmp).convert("RGB").crop(window).save(path, quality=95)
    tmp.unlink(missing_ok=True)


def blade_window(sc, H_vis, L, H, W, Hh):
    """Restricts rendering to the blade and its surroundings, as wide as training crops reach. Returns the window
    (x0, y0, x1, y1) in pixels."""
    q = np.array([apply_h(H_vis, x, y) for x in (-1.3 * H, L + 1.5 * H) for y in (-0.8 * H, 1.9 * H)])
    x0, y0 = np.maximum(np.floor(q.min(0)), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(q.max(0)), (W, Hh)).astype(int)
    r = sc.render
    r.use_border, r.use_crop_to_border = True, False
    r.border_min_x, r.border_max_x = float(x0) / W, float(x1) / W
    r.border_min_y, r.border_max_y = 1 - float(y1) / Hh, 1 - float(y0) / Hh
    return int(x0), int(y0), int(x1), int(y1)


def shift_labels(label, x0, y0):
    """Labels of a full frame in the pixels of a window that starts at (x0, y0)."""
    for k in ("near_px", "far_px", "near_key_px", "far_key_px"):
        label[k] = [[round(u - x0, 2), round(v - y0, 2)] for u, v in label[k]]
    label["landmarks_px"] = {k: [round(u - x0, 2), round(v - y0, 2)] for k, (u, v) in label["landmarks_px"].items()}
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    for k in ("H_vis", "H_hid", "H_mid", "H_cut", "H_cut_far"):
        if k in label:
            label[k] = (T @ np.array(label[k], float)).tolist()


def render_one(out_dir: Path, idx: int, seed: int, n_views: int = 3):
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    portrait = rng.random() < 0.5
    res = (1080, 1440) if portrait else (1440, 1080)
    if CLEAR:
        res = (2250, 3000) if portrait else (3000, 2250)
    sc = setup_render(rng, res)

    if FAMILY_CYCLE:  # balanced benchmarks: scene k gets catalog family k mod len(CYCLE)
        fam = FAMILIES[CYCLE[(idx // n_views) % len(CYCLE)]]
    elif CLEAR:
        fam = FAMILIES[rng.choices(list(FAMILY_WEIGHTS), list(FAMILY_WEIGHTS.values()))[0]]
    elif rng.random() < 0.5:
        fam = FAMILIES[rng.choices(list(FAMILY_WEIGHTS), list(FAMILY_WEIGHTS.values()))[0]]
    else:
        fam = random_family(rng)
    bitting = random_bitting(fam, rng)
    wear = rng.choice([0.0, 0.0, rng.uniform(0.03, 0.12), rng.uniform(0.1, 0.3)])
    head_style = None
    if fam.name != "RANDOM" and rng.random() < 0.5:
        head_style = "schlage" if fam.name.startswith("SC") else "kwikset"
    if fam.name in ("AM", "AM5") and random.Random(seed * 37 + 11).random() < AMERICAN:  # own stream
        head_style = "american"
    plated = random.Random(seed * 31 + 7).random() < PLATED  # own stream: other draws unchanged
    key, poly, meta = make_key(fam, bitting, rng, metal_material(rng), wear, head_style, plated=plated)
    fin_rng = random.Random(seed * 59 + 19)
    finish = apply_finish(key, fam, meta, fin_rng) if (not plated and fin_rng.random() < FINISH) else None
    flipped = rng.random() < 0.5
    t = fam.thickness
    plane, bg_mode = background(rng)
    world(rng)
    bg_rng = random.Random(seed * 53 + 17)
    if bg_rng.random() < BG_EXTRA:
        bg_mode = extra_background(plane, bg_rng)

    # Key lies on the surface; slight rocking from head thickness or debris.
    rock = (rng.gauss(0, 1.5), rng.gauss(0, 1.5)) if rng.random() < 0.5 else (0.0, 0.0)
    key.rotation_euler = Euler((math.pi * flipped + math.radians(rock[0]), math.radians(rock[1]),
                                rng.uniform(0, 2 * math.pi)))
    key.scale = (MM, MM, MM)
    lift = rng.uniform(0.03, 0.25) if HANDHELD and rng.random() < 0.6 else 0.0
    tw_rng = random.Random(seed * 43 + 5)
    use_tweezers = tw_rng.random() < TWEEZERS
    if use_tweezers and lift == 0:  # held up by the tweezers
        lift = tw_rng.uniform(0.02, 0.2)
    key.location = (0, 0, (t / 2 + 0.05) * MM + lift)
    bpy.context.view_layer.update()

    if rng.random() < 0.35:  # key ring through the bow hole
        hx, hy, hr = meta["hole"]
        bpy.ops.mesh.primitive_torus_add(major_radius=rng.uniform(8, 14) * MM, minor_radius=rng.uniform(0.5, 0.9) * MM)
        ring = bpy.context.active_object
        major = ring.dimensions.x / 2
        ring.rotation_euler = (math.radians(rng.uniform(15, 40)), 0, key.rotation_euler.z + math.pi / 2)
        ring.location = key.matrix_world @ Vector((hx - hr * 0.3, hy, 0))
        ring.location += (key.matrix_world.to_3x3().normalized() @ Vector((-1, 0, 0))) * major * 0.9
        ring.location.z = major * 0.35
        ring.data.materials.append(metal_material(rng, "ring"))

    def world_poly(obj, local_poly):
        m = obj.matrix_world
        return Polygon([tuple((m @ Vector((x, y, 0)))[:2]) for x, y in local_poly.exterior.coords])

    bpy.context.view_layer.update()
    blade_zone = world_poly(key, box(-3, -3, meta["blade_len"] + 2, fam.blade_h + 3)).buffer(2 * MM)
    distractors = []
    for _ in range(rng.choices([0, 1, 2, 3], [45, 30, 15, 10])[0]):
        f2 = FAMILIES[rng.choice(list(FAMILIES))] if rng.random() < 0.5 else random_family(rng)
        k2, poly2, _ = make_key(f2, random_bitting(f2, rng), rng, metal_material(rng, "m2"), 0.0)
        k2.scale = (MM, MM, MM)
        for _try in range(10):
            ang = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(25, 70) * MM
            k2.location = (r * math.cos(ang), r * math.sin(ang), (f2.thickness / 2 + 0.05) * MM)
            k2.rotation_euler = (math.pi * (rng.random() < 0.5), 0, rng.uniform(0, 2 * math.pi))
            bpy.context.view_layer.update()
            if not world_poly(k2, poly2).intersects(blade_zone):
                distractors.append(k2)
                break
        else:
            for ch in list(k2.children):
                bpy.data.objects.remove(ch)
            bpy.data.objects.remove(k2)

    tweezers = add_tweezers(key, fam, meta, poly, tw_rng) if use_tweezers else None
    touch = None
    tk_rng = random.Random(seed * 47 + 13)
    if tk_rng.random() < TOUCH_KEYS:
        r = add_touching_key(key, fam, meta, tk_rng, lift)
        if r:
            _, touch, raise_z, _ = r
            key.location.z += raise_z
            bpy.context.view_layer.update()

    fingers = 0
    if (not CLEAR and rng.random() < 0.2) or (HANDHELD and rng.random() < 0.7):  # a fingertip on the head
        skin = skin_material(rng)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=48, ring_count=24)
        fo = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        fo.scale = (rng.uniform(7, 9) * MM, rng.uniform(30, 45) * MM, rng.uniform(6, 8) * MM)
        # Clear of the shoulder by more than the parallax of the fingertip's top under camera tilt.
        hx = -(fo.scale.x / MM + rng.uniform(4, 12))
        fo.location = key.matrix_world @ Vector((hx, fam.blade_h / 2 + rng.uniform(-8, 8), 0))
        fo.location.z = lift + rng.uniform(4, 7) * MM
        # Long axis across the key so the finger stays on the head, clear of the blade.
        fo.rotation_euler = (0, 0, key.rotation_euler.z + rng.uniform(-0.35, 0.35))
        fo.data.materials.append(skin)
        fingers += 1
    finger_back = False
    if HANDHELD and rng.random() < FINGER_BACK:  # a fingertip against the blade back (the bitting edge stays clear)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=48, ring_count=24)
        fb = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        fb.scale = (rng.uniform(6, 8) * MM, rng.uniform(25, 40) * MM, rng.uniform(3.0, 3.5) * MM)
        bx = rng.uniform(2, meta["blade_len"] * 0.6)
        # A thumb against the back edge in the key's plane, overlapping the blade by up to 1.8 mm (real
        # handheld photos): at 35 degrees of tilt its top (3.5 mm above the key) projects 2.5 mm
        # further, still below the deepest cut roots (about 4.9 mm above the back).
        fb.location = key.matrix_world @ Vector((bx, -(fb.scale.x / MM - rng.uniform(0, 1.8)), 0))
        fb.location.z = lift + rng.uniform(-1, 1) * MM
        # Long axis along the blade, below its back: covers the back edge, not the cuts.
        fb.rotation_euler = (0, 0, key.rotation_euler.z + math.pi / 2 + rng.uniform(-0.25, 0.25))
        fb.data.materials.append(skin_material(rng))
        fingers += 1
        finger_back = True

    laminate = rng.random() < 0.07 and not CLEAR
    if laminate:
        bpy.ops.mesh.primitive_plane_add(size=0.12, location=(0, 0, (t + 0.4) * MM))
        lam = bpy.context.active_object
        mat, nodes, links, b = node_mat("laminate")
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["Roughness"].default_value = rng.uniform(0.0, 0.15)
        b.inputs["IOR"].default_value = 1.5
        lam.data.materials.append(mat)

    labels = []
    env_map = [n for n in bpy.context.scene.world.node_tree.nodes if n.bl_idname == "ShaderNodeMapping"][0]
    env_bg = bpy.context.scene.world.node_tree.nodes["Background"]
    for v in range(n_views):
        before = set(bpy.data.objects)

        def cleanup():
            for o in list(bpy.data.objects):
                if o not in before:
                    bpy.data.objects.remove(o)

        env_map.inputs["Rotation"].default_value[2] = rng.uniform(0, 2 * math.pi)
        env_bg.inputs["Strength"].default_value = rng.uniform(0.3, 1.3)
        sc.view_settings.exposure = rng.uniform(-1.0, 0.3)
        # Camera: phone-like.
        cam_data = bpy.data.cameras.new("cam")
        cam_data.lens = rng.choice([rng.uniform(22, 30), rng.uniform(22, 30), rng.uniform(40, 75)])
        if LENS:
            lo_, hi_ = map(float, LENS.split(","))
            cam_data.lens = rng.uniform(lo_, hi_)
        cam_data.sensor_width = 36
        cam_data.clip_start = 0.005
        cam = bpy.data.objects.new("cam", cam_data)
        bpy.context.collection.objects.link(cam)
        sc.camera = cam
        key_len_mm = meta["blade_len"] + 25
        tilt_deg = rng.uniform(TILT_MIN, TILT_MAX) if (CLEAR or HANDHELD) else 32 * rng.random() ** 1.6
        target_local = Vector((rng.uniform(-8, meta["blade_len"] * 0.8), fam.blade_h / 2 + rng.uniform(-4, 4), 0))
        target = key.matrix_world @ target_local
        target.z = lift
        span = rng.uniform(SPAN_MIN, 0.9) if CLEAR else rng.uniform(0.3, 0.92)  # key length / frame long side
        fov_long = 36.0  # mm of sensor along the long side
        dist = (key_len_mm * MM / span) * cam_data.lens / fov_long
        az = rng.uniform(0, 2 * math.pi)
        if TILT_AXIS == "long":
            az = key.rotation_euler.z + math.pi / 2 + rng.choice([0.0, math.pi]) + rng.uniform(-0.3, 0.3)
        tilt = math.radians(tilt_deg)
        cam.location = target + Vector((math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt))) * dist
        look_at(cam, target)
        cam.rotation_euler.rotate_axis("Z", rng.uniform(0, 2 * math.pi))
        if HANDHELD and lift > 0:  # phone-like depth of field: key sharp, background softer
            cam_data.dof.use_dof = True
            cam_data.dof.focus_distance = dist
            cam_data.dof.aperture_fstop = rng.uniform(4, 11)
        elif not CLEAR and rng.random() < 0.6:
            cam_data.dof.use_dof = True
            cam_data.dof.focus_distance = dist * rng.uniform(0.97, 1.03)
            cam_data.dof.aperture_fstop = rng.uniform(4, 22)

        if rng.random() < 0.5:
            p = target + Vector((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0.3, 0.8)))
            lo = add_light(rng, "AREA", p, rng.uniform(3, 30), rng.uniform(0.05, 0.6))
            look_at(lo, target)
        r = rng.random()
        if r < 0.5:  # broad ceiling panel or window overhead, mirrored by the flat metal faces
            ld = bpy.data.lights.new("panel", "AREA")
            ld.shape = "RECTANGLE"
            ld.size, ld.size_y = rng.uniform(0.3, 1.5), rng.uniform(0.2, 1.0)
            ld.energy = rng.uniform(8, 120)
            lo = bpy.data.objects.new("panel", ld)
            bpy.context.collection.objects.link(lo)
            lo.location = target + Vector((rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(1.0, 2.2)))
            lo.rotation_euler = (rng.gauss(0, 0.15), rng.gauss(0, 0.15), rng.uniform(0, math.pi))
        elif r < 0.8:  # small light near the mirror direction: highlight streaks
            p = cam.location + Vector((rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0.2, 1.2)))
            lo = add_light(rng, "AREA", p, rng.uniform(0.5, 12), rng.uniform(0.03, 0.4))
            look_at(lo, target)
        if rng.random() < 0.12:  # phone flash next to the lens
            add_light(rng, "POINT", cam.location + cam.matrix_world.to_3x3() @ Vector((0.01, 0.0, 0)),
                      rng.uniform(0.05, 0.5), 0.002)
        if rng.random() < 0.35:  # the photographer and phone above the key, seen in reflections
            bpy.ops.mesh.primitive_circle_add(vertices=48, radius=rng.uniform(0.04, 0.25), fill_type="NGON")
            occ = bpy.context.active_object
            occ.location = cam.location + Vector((rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0.05, 0.3)))
            mat, nodes, links, b = node_mat("occluder")
            g = rng.uniform(0.01, 0.15)
            b.inputs["Base Color"].default_value = (g * rng.uniform(0.7, 1.3), g, g * rng.uniform(0.7, 1.3), 1)
            b.inputs["Roughness"].default_value = 0.9
            occ.data.materials.append(mat)
            occ.visible_camera = False
        bpy.context.view_layer.update()

        z_vis = -t / 2 if flipped else t / 2
        H_vis, _ = face_homography(sc, cam, key, z_vis)
        H_hid, _ = face_homography(sc, cam, key, -z_vis)
        H_mid, _ = face_homography(sc, cam, key, 0.0)
        W, Hh = res
        # Reject frames where the blade is not fully inside the image with margin.
        corners = [apply_h(H_vis, x, y) for x in (-2.0, meta["blade_len"] + 0.5) for y in (-0.5, fam.blade_h + 0.5)]
        inside = all(20 < u < W - 20 and 20 < v < Hh - 20 for u, v in corners)
        if not inside:
            cleanup()
            continue
        # Approximate pixels per mm along the blade.
        a, b2 = apply_h(H_vis, 0, 0), apply_h(H_vis, meta["blade_len"], 0)
        px_per_mm = float(np.linalg.norm(b2 - a) / meta["blade_len"])
        cam_dir = (cam.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()
        view_tilt = math.degrees(math.acos(abs(cam_dir.z)))

        vidx = idx + v
        ae = random.Random(seed * 7919 + v)  # own stream: does not shift the scene's other draws
        target_ae = None
        if CLEAR:
            target_ae = 0.82
        elif HANDHELD and ae.random() < 0.85:  # phones auto-expose; keep some badly exposed shots
            target_ae = ae.uniform(0.62, 0.9)
        t0 = time.time()
        render_and_save(sc, out_dir / f"{vidx:07d}.jpg", H_vis, poly, out_dir, target_ae)
        label = dict(
            seed=seed, family=fam.name, bitting=bitting, flipped=flipped, wear=wear,
            blade_len=meta["blade_len"], head_style=meta["head_style"], tip_style=meta["tip_style"],
            H_vis=H_vis, H_hid=H_hid, H_mid=H_mid, width=W, height=Hh, px_per_mm=px_per_mm,
            view_tilt=view_tilt, bg=bg_mode, distractors=len(distractors), fingers=fingers, finger_back=finger_back, lift=lift, plated=plated,
            tweezers=tweezers, touch_key=touch, finish=finish,
            laminate=laminate, lens=cam_data.lens, render_s=time.time() - t0,
            outline=[list(map(float, p)) for p in poly.exterior.coords],
            spec=dict(stop=fam.stop, pins=fam.pins, first_cut=fam.first_cut, spacing=fam.spacing, root0=fam.root0,
                      increment=fam.increment, depths=list(fam.depths), cutter_angle=fam.cutter_angle,
                      flat=fam.flat, blade_h=fam.blade_h, thickness=fam.thickness),
            landmarks=landmarks(fam, meta["blade_len"], meta["tip"]), real_shape=meta["real"],
            roots=[(fam.cut_x(i, meta["blade_len"]), fam.root_height(c)) for i, c in enumerate(bitting)],
        stop=fam.stop,
        )
        label["scene_idx"] = idx
        (out_dir / f"{vidx:07d}.json").write_text(json.dumps(label))
        labels.append(label)
        cleanup()
    return labels


def camera_projection(sc, cam, W, Hh):
    """4x4 world -> clip matrix of the scene camera, for projecting many points at once."""
    dg = bpy.context.evaluated_depsgraph_get()
    P = np.array(cam.calc_matrix_camera(dg, x=W, y=Hh, scale_x=sc.render.pixel_aspect_x,
                                        scale_y=sc.render.pixel_aspect_y))
    return P @ np.array(cam.matrix_world.inverted())


def project(Mp, pts, W, Hh):
    """World points (N, 3) to image pixels (N, 2); points behind the camera are dropped."""
    h = np.c_[np.asarray(pts, np.float64), np.ones(len(pts))] @ Mp.T
    h = h[h[:, 3] > 1e-9]
    ndc = h[:, :2] / h[:, 3:4]
    return np.c_[(ndc[:, 0] + 1) / 2 * W, (1 - (ndc[:, 1] + 1) / 2) * Hh]


def mesh_silhouette(obj, Mp, W, Hh):
    """Convex hull of an object's projected mesh (fingers, tweezer prongs, rings are near convex)."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    pts = np.c_[co.reshape(-1, 3), np.ones(len(me.vertices))] @ m.T
    px = project(Mp, pts[:, :3], W, Hh)
    return MultiPoint([tuple(p) for p in px]).convex_hull if len(px) >= 3 else None


def outline_silhouette(obj, local_poly, Mp, W, Hh):
    """A key's outline (key-frame mm, mid-plane) projected to the image."""
    m = obj.matrix_world
    pts = [tuple(m @ Vector((x, y, 0))) for x, y in local_poly.exterior.coords]
    px = project(Mp, pts, W, Hh)
    return Polygon(px).buffer(0) if len(px) >= 3 else None


def pose_view(key, side, rng):
    """Direction from the key to the camera for a roll about the blade and a yaw of up to 35 degrees, mostly under 20."""
    roll, yaw = (max(-35.0, min(35.0, rng.gauss(0, s) if rng.random() < 0.75 else rng.uniform(-35, 35))) for s in (11, 9))
    return (key.matrix_world.to_3x3() @ Vector((math.tan(math.radians(yaw)), math.tan(math.radians(roll)), side))).normalized()


def key_pose(cam, key, k, side, fam):
    """Roll and yaw (degrees) of a blanks.Key against the line from the middle of its cuts to the camera."""
    xs = [fam.cut_x(i, k.L) for i in range(fam.pins)]
    e = key.matrix_world.inverted() @ cam.matrix_world.translation
    x, y, z = e.x - (min(xs) + max(xs)) / 2, e.y - k.y_cut, e.z * side - (k.t / 2 - k.cut_depth(side))
    return math.degrees(math.atan2(y, z)), math.degrees(math.atan2(x, z))


def surface_labels(sc, cam, key, k, side, fam, W, Hh):
    """Labels of a blanks.Key: where its edges are on the surface turned to the camera (near) and on the other one
    (far), and its pose. near_px and far_px outline the blade, closed across the shoulder; near_key_px and far_key_px
    the whole key. roll and yaw are the angles, at the middle of the cuts, between the normal of the face and the line to
    the camera: roll > 0 shows the walls of the cuts, yaw > 0 is a camera towards the tip."""
    m, Mp = np.array(key.matrix_world), camera_projection(sc, cam, W, Hh)

    def px(q):
        return [[round(float(u), 2), round(float(v), 2)] for u, v in project(Mp, (np.c_[q, np.ones(len(q))] @ m.T)[:, :3], W, Hh)]

    blade, whole = blanks.blade_part(k), Polygon(k.P.exterior)
    near, far = side * (k.t / 2 - k.cut_depth(side)), -side * (k.t / 2 - k.cut_depth(-side))
    roll, yaw = key_pose(cam, key, k, side, fam)
    marks = blanks.landmarks(k)
    at = np.array([(x, y, float(k.z(side, x, min(max(y, 0.01), k.H - 0.01)))) for x, y in marks.values()])
    return dict(
        near_px=px(blanks.edge_curve(k, blade, side)), far_px=px(blanks.edge_curve(k, blade, -side)),
        near_key_px=px(blanks.edge_curve(k, whole, side)), far_key_px=px(blanks.edge_curve(k, whole, -side)),
        landmarks_px=dict(zip(marks, px(at))),
        H_cut=face_homography(sc, cam, key, near)[0], H_cut_far=face_homography(sc, cam, key, far)[0], roll=roll, yaw=yaw,
        profile=k.profile, side="front" if side > 0 else "back", cut_thickness=k.thickness_at_cuts,
        setback_near=k.cut_depth(side), setback_far=k.cut_depth(-side), tip_x=k.tip_x)


def slab_labels(sc, cam, key, poly, side, fam, meta, W, Hh):
    """The fields of surface_labels for a key drawn as a plate of one thickness, for sets that mix both kinds."""
    m, Mp, t, L = np.array(key.matrix_world), camera_projection(sc, cam, W, Hh), fam.thickness, meta["blade_len"]

    def px(q, z):
        q = np.asarray(q, float)[:, :2]
        return [[round(float(u), 2), round(float(v), 2)] for u, v in project(Mp, (np.c_[q, np.full(len(q), z), np.ones(len(q))] @ m.T)[:, :3], W, Hh)]

    blade = poly.intersection(box(0, -99, 999, 99))
    blade = blade if blade.geom_type == "Polygon" else max(blade.geoms, key=lambda g: g.area)
    blade, whole = blade.exterior.coords[:-1], poly.exterior.coords[:-1]
    xs = [fam.cut_x(i, L) for i in range(fam.pins)]
    eye = np.array(key.matrix_world.inverted() @ cam.location) - ((min(xs) + max(xs)) / 2, fam.blade_h * 0.8, side * t / 2)
    marks = landmarks(fam, L, meta["tip"])
    z = side * t / 2
    return dict(
        near_px=px(blade, z), far_px=px(blade, -z), near_key_px=px(whole, z), far_key_px=px(whole, -z),
        landmarks_px=dict(zip(marks, px(list(marks.values()), z))),
        H_cut=face_homography(sc, cam, key, z)[0], H_cut_far=face_homography(sc, cam, key, -z)[0],
        roll=math.degrees(math.atan2(eye[1], eye[2] * side)), yaw=math.degrees(math.atan2(eye[0], eye[2] * side)),
        profile="slab", side="front" if side > 0 else "back", cut_thickness=t, setback_near=0.0, setback_far=0.0, tip_x=L)


def add_finger(key, fam, meta, rng, lift, kind, modelled=REAL_SHAPE > 0):
    """A fingertip (ellipsoid with skin shading). head: across the head, clear of the shoulder; back: a
    thumb against the blade back in the key's plane; free: anywhere above the key, rejected up front if
    it would cover much of the blade or the cuts seen from straight above."""
    from shapely.affinity import rotate, translate as shp_translate
    from shapely.geometry import Point
    H, L = fam.blade_h, meta["blade_len"]
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=48, ring_count=24)
    fo = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    rz = key.rotation_euler.z
    if kind == "head":
        fo.scale = (rng.uniform(7, 9) * MM, rng.uniform(30, 45) * MM, rng.uniform(6, 8) * MM)
        local = (-(fo.scale.x / MM + rng.uniform(4, 12)), H / 2 + rng.uniform(-8, 8))
        z, rot = lift + rng.uniform(4, 7) * MM, rz + rng.uniform(-0.35, 0.35)
    elif kind == "back":
        fo.scale = (rng.uniform(6, 8) * MM, rng.uniform(25, 40) * MM, rng.uniform(3.0, 3.5) * MM)
        local = (rng.uniform(2, L * 0.6), -(fo.scale.x / MM - rng.uniform(0, 1.8)))
        z, rot = lift + rng.uniform(-1, 1) * MM, rz + math.pi / 2 + rng.uniform(-0.25, 0.25)
    else:
        sx, sy = rng.uniform(6.5, 9), rng.uniform(25, 45)
        fo.scale = (sx * MM, sy * MM, rng.uniform(5, 8) * MM)
        xs = [fam.cut_x(i, L) for i in range(fam.pins)]
        band = box(min(xs) - fam.spacing / 2, max(0.0, min(fam.root_height(c) for c in fam.depths) - 0.3),
                   max(xs) + fam.spacing / 2, H)
        blade = box(0, 0, L, H)
        for _ in range(12):
            local, ang = (rng.uniform(-15, L + 12), rng.uniform(-14, H + 14)), rng.uniform(0, math.pi)
            foot = shp_translate(rotate(shp_scale(Point(0, 0).buffer(1, 32), sx, sy), ang, use_radians=True), *local)
            if foot.intersection(band).area <= 0.1 * band.area and foot.intersection(blade).area <= 0.2 * blade.area:
                break
        else:
            bpy.data.objects.remove(fo)
            return None
        d = key.matrix_world.to_3x3() @ Vector((math.cos(ang), math.sin(ang), 0))
        z, rot = lift + rng.uniform(3, 8) * MM, math.atan2(d.y, d.x)
    fo.location = key.matrix_world @ Vector((local[0], local[1], 0))
    fo.location.z = z
    fo.rotation_euler = (0, 0, rot)
    if modelled:
        # The same place and size, as a finger whose body leads away from the blade.
        loc, (sx, sy, sz) = fo.location.copy(), fo.scale
        bpy.data.objects.remove(fo)
        fo = finger_mesh(rng, sx, sy, sz)
        if kind == "back":
            rot += math.pi  # the thumb comes from the bow
        elif kind == "free":
            mid = key.matrix_world @ Vector((L / 2, H / 2, 0))
            if (mid.x - loc.x) * -math.sin(rot) + (mid.y - loc.y) * math.cos(rot) < 0:
                rot += math.pi
        elif rng.random() < 0.5:
            rot += math.pi
        fo.location = loc
        fo.rotation_euler = (rng.uniform(-0.08, 0.08), rng.uniform(-0.5, 0.5) + (math.pi if rng.random() < 0.35 else 0.0), rot)
        for mt in real_finger_materials(rng):
            fo.data.materials.append(mt)
        return fo
    fo.data.materials.append(skin_material(rng))
    return fo


WIDE_BG = EXTRA_BG + ("graph", "lined", "graph")


def render_wide(out_dir: Path, idx: int, seed: int, n_views: int = 2):
    """One scene with the widest plausible variation (WIDE=1); see the WIDE comment at the top."""
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    long_side = rng.choice([1280, 1440, 1600, 1920])
    short = int(round(long_side / rng.choice([4 / 3, 4 / 3, 16 / 9, 1.0]) / 8) * 8)
    res = (short, long_side) if rng.random() < 0.6 else (long_side, short)
    sc = setup_render(rng, res)
    W, Hh = res

    if FAMILY_CYCLE:
        fam = FAMILIES[CYCLE[(idx // n_views) % len(CYCLE)]]
    elif rng.random() < 0.6:  # every catalog type equally often
        fam = FAMILIES[rng.choice(FAMILY_NAMES)]
    else:
        fam = random_family(rng)
    real = REAL_BLANK > 0 and random.Random(seed * 89 + 31).random() < REAL_BLANK
    if real:
        chart_h, grooves_random = fam.blade_h, False
        wear = rng.choice([0.0, 0.0, rng.uniform(0.03, 0.12), rng.uniform(0.1, 0.3)])
        plated = rng.random() < PLATED
        finish = rng.choice(["printed", "worn", "worn", "patina", "grime"]) if (not plated and rng.random() < FINISH) else None
        flipped = rng.random() < 0.5
        key, blank, fam, bitting, metal = real_key(fam, rng, wear, -1 if flipped else 1, plated, finish)
        tall, poly = fam.blade_h / chart_h, blank.P
        meta = dict(blade_len=blank.L, head_style=blank.style, tip_style="real", hole=blank.hole, real=True, reach=max(blank.L, blank.tip_x))
        if rng.random() < 0.12:
            add_cap(key, poly, fam.thickness, rng)
    else:
        grooves_random = fam.name != "RANDOM" and rng.random() < 0.4
        if grooves_random:
            fam = replace(fam, grooves=random_grooves(rng, fam.blade_h))
        # Real blanks are often taller than the chart; the cut roots stay where they are.
        tall = rng.uniform(1.0, 1.10) if fam.name != "RANDOM" and rng.random() < 0.5 else 1.0
        fam = replace(fam, blade_h=fam.blade_h * tall)
        bitting = random_bitting(fam, rng)
        wear = rng.choice([0.0, 0.0, rng.uniform(0.03, 0.12), rng.uniform(0.1, 0.3)])
        if fam.name in ("AM", "AM5"):
            head_style = "american" if rng.random() < AMERICAN else None
        else:
            head_style = rng.choices([None, "schlage", "kwikset", "american"], [55, 20, 17, 8])[0]
        head_rng = random.Random(seed * 71 + 5)  # own stream: other draws unchanged
        if head_rng.random() < BRAND_HEADS:
            head_style = head_rng.choices([head_style, "schlage5", "kwikset3"],
                                          [15, 85, 0] if fam.name.startswith("SC") else [15, 0, 85] if fam.name.startswith("KW") else [70, 15, 15])[0]
        plated = rng.random() < PLATED
        key, poly, meta = make_key(fam, bitting, rng, metal_material(rng), wear, head_style, plated=plated)
        finish = apply_finish(key, fam, meta, rng) if (not plated and rng.random() < FINISH) else None
        flipped = rng.random() < 0.5
        meta["reach"] = meta["blade_len"]
    t = fam.thickness
    plane, bg_mode = background(rng)
    if rng.random() < BG_EXTRA:
        bg_mode = extra_background(plane, rng, WIDE_BG)
    world(rng)
    if real:
        balance_world(rng)
        phone_look(sc, rng)

    rock = (rng.gauss(0, 1.5), rng.gauss(0, 1.5)) if rng.random() < 0.5 else (0.0, 0.0)
    key.rotation_euler = Euler((math.pi * flipped + math.radians(rock[0]), math.radians(rock[1]),
                                rng.uniform(0, 2 * math.pi)))
    key.scale = (MM, MM, MM)
    lift = rng.uniform(0.03, 0.25) if rng.random() < 0.45 else 0.0
    use_tweezers = rng.random() < TWEEZERS
    if use_tweezers and lift == 0:
        lift = rng.uniform(0.02, 0.2)
    key.location = (0, 0, (t / 2 + 0.05) * MM + lift)
    bpy.context.view_layer.update()

    occluders = []  # objects above the key that can hide it
    if rng.random() < 0.3:  # key ring through the bow hole
        hx, hy, hr = meta["hole"]
        bpy.ops.mesh.primitive_torus_add(major_radius=rng.uniform(8, 14) * MM, minor_radius=rng.uniform(0.5, 0.9) * MM)
        ring = bpy.context.active_object
        major = ring.dimensions.x / 2
        ring.rotation_euler = (math.radians(rng.uniform(15, 40)), 0, key.rotation_euler.z + math.pi / 2)
        ring.location = key.matrix_world @ Vector((hx - hr * 0.3, hy, 0))
        ring.location += (key.matrix_world.to_3x3().normalized() @ Vector((-1, 0, 0))) * major * 0.9
        ring.location.z = lift + major * 0.35
        ring.data.materials.append(metal_material(rng, "ring"))
        occluders.append(ring)

    def world_poly(obj, local_poly):
        m = obj.matrix_world
        return Polygon([tuple((m @ Vector((x, y, 0)))[:2]) for x, y in local_poly.exterior.coords])

    bpy.context.view_layer.update()
    blade_zone = world_poly(key, box(-3, -3, meta["blade_len"] + 2, fam.blade_h + 3)).buffer(2 * MM)
    others = []  # (object, outline) of every other key
    for _ in range(rng.choices([0, 1, 2, 3], [40, 30, 20, 10])[0]):
        k2, poly2, f2 = other_key(rng, real)
        k2.scale = (MM, MM, MM)
        for _try in range(10):
            ang = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(15, 80) * MM
            k2.location = (r * math.cos(ang), r * math.sin(ang), (f2.thickness / 2 + 0.05) * MM)
            k2.rotation_euler = (math.pi * (rng.random() < 0.5), 0, rng.uniform(0, 2 * math.pi))
            bpy.context.view_layer.update()
            if not world_poly(k2, poly2).intersects(blade_zone):
                others.append((k2, poly2))
                break
        else:
            for ch in list(k2.children):
                bpy.data.objects.remove(ch)
            bpy.data.objects.remove(k2)

    tweezers = add_tweezers(key, fam, meta, poly, rng) if use_tweezers else None
    if tweezers:
        bpy.context.view_layer.update()  # the prong above the key (the other is under it)
        occluders += [o for o in key.children if o.name.startswith("tweezer")
                      and o.matrix_world.translation.z > key.location.z]
    touch = None
    if rng.random() < TOUCH_KEYS:
        r = add_touching_key(key, fam, meta, rng, lift, real)
        if r:
            k2, touch, raise_z, poly2 = r
            key.location.z += raise_z
            others.append((k2, poly2))
            bpy.context.view_layer.update()

    finger_kinds = []
    for _ in range(rng.choices([0, 1, 2, 3], [30, 35, 25, 10])[0]):
        kind = rng.choices(["head", "back", "free"], [45, 25, 30])[0]
        fo = add_finger(key, fam, meta, rng, lift, kind, REAL_SHAPE > 0 or real)
        if fo is not None:
            occluders.append(fo)
            finger_kinds.append(kind)

    laminate = rng.random() < 0.05
    if laminate:
        bpy.ops.mesh.primitive_plane_add(size=0.12, location=(0, 0, key.location.z + (t / 2 + 0.4) * MM))
        lam = bpy.context.active_object
        mat, nodes, links, b = node_mat("laminate")
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["Roughness"].default_value = rng.uniform(0.0, 0.15)
        b.inputs["IOR"].default_value = 1.5
        if real:
            clear_sheet(nodes, links, b.inputs["Roughness"].default_value)
        lam.data.materials.append(mat)
    bpy.context.view_layer.update()

    L, H = meta["blade_len"], fam.blade_h
    xs = [fam.cut_x(i, L) for i in range(fam.pins)]
    band_local = box(min(xs) - fam.spacing / 2, max(0.0, min(fam.root_height(c) for c in bitting) - 0.3),
                     max(xs) + fam.spacing / 2, H)
    z_vis = -t / 2 if flipped else t / 2
    labels, rejects = [], dict(frame=0, small=0, occluded=0, other_key=0)
    env_map = [n for n in bpy.context.scene.world.node_tree.nodes if n.bl_idname == "ShaderNodeMapping"][0]
    env_bg = bpy.context.scene.world.node_tree.nodes["Background"]
    for v in range(n_views):
        before = set(bpy.data.objects)

        def cleanup():
            for o in list(bpy.data.objects):
                if o not in before:
                    bpy.data.objects.remove(o)

        cam_data = bpy.data.cameras.new("cam")
        cam_data.sensor_width = 36
        cam_data.clip_start = 0.005
        cam = bpy.data.objects.new("cam", cam_data)
        bpy.context.collection.objects.link(cam)
        sc.camera = cam
        accepted = None
        for _attempt in range(1 + CAM_RETRY):
            lr = rng.random()  # phone main camera, ultrawide or telephoto (35 mm equivalent)
            cam_data.lens = rng.uniform(22, 30) if lr < 0.7 else rng.uniform(13, 16) if lr < 0.8 else rng.uniform(45, 120)
            tilt_deg = 40 * rng.random() ** 1.4
            target = key.matrix_world @ Vector((rng.uniform(-8, L * 0.8), H / 2 + rng.uniform(-4, 4), 0))
            target.z = key.location.z
            span = rng.triangular(0.2, 0.95, 0.55)
            dist = ((L + 25) * MM / span) * cam_data.lens / 36.0
            az = rng.uniform(0, 2 * math.pi)
            if rng.random() < 0.4:  # rolled about the key's long axis
                az = key.rotation_euler.z + math.pi / 2 + rng.choice([0.0, math.pi]) + rng.uniform(-0.3, 0.3)
            tilt = math.radians(tilt_deg)
            view = Vector((math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)))
            if real:
                view = pose_view(key, -1 if flipped else 1, rng)
            cam.location = target + view * dist
            look_at(cam, target)
            cam.rotation_euler.rotate_axis("Z", rng.uniform(0, 2 * math.pi))
            bpy.context.view_layer.update()
            H_vis, _ = face_homography(sc, cam, key, z_vis)
            corners = [apply_h(H_vis, x, y) for x in (-2.0, meta["reach"] + 0.5) for y in (-0.5, H + 0.5)]
            if not all(20 < u < W - 20 and 20 < vv < Hh - 20 for u, vv in corners):
                rejects["frame"] += 1
                continue
            a, b2 = apply_h(H_vis, 0, 0), apply_h(H_vis, L, 0)
            px_per_mm = float(np.linalg.norm(b2 - a) / L)
            if px_per_mm * H < 45:  # under about 45 px per blade height nobody could read the cuts
                rejects["small"] += 1
                continue
            if real and max(map(abs, key_pose(cam, key, blank, -1 if flipped else 1, fam))) > 36:  # seen at the cuts, not at the aim point
                rejects["frame"] += 1
                continue
            Mp = camera_projection(sc, cam, W, Hh)
            occ = [g for g in (mesh_silhouette(o, Mp, W, Hh) for o in occluders) if g is not None and not g.is_empty]
            for k2, poly2 in others:  # keys lying on top of the target hide it
                if k2.location.z > key.location.z:
                    g = outline_silhouette(k2, poly2, Mp, W, Hh)
                    if g is not None:
                        occ.append(g)
            occ_u = unary_union(occ) if occ else Polygon()
            blade_img = Polygon([tuple(apply_h(H_vis, x, y)) for x, y in box(0, 0, L, H).exterior.coords])
            band_img = Polygon([tuple(apply_h(H_vis, x, y)) for x, y in band_local.exterior.coords])
            occ_blade = blade_img.intersection(occ_u).area / max(blade_img.area, 1e-6)
            occ_cuts = band_img.intersection(occ_u).area / max(band_img.area, 1e-6)
            if occ_blade > MAX_OCC_BLADE or occ_cuts > MAX_OCC_CUTS:
                rejects["occluded"] += 1
                continue
            # Another key fully in view would make the photo ambiguous: reject when one lies wholly
            # inside the frame with less than 15% of it hidden (behind the target key or occluders).
            key_img = Polygon([tuple(apply_h(H_vis, x, y)) for x, y in poly.exterior.coords]).buffer(0)
            full_other = False
            for k2, poly2 in others:
                g = outline_silhouette(k2, poly2, Mp, W, Hh)
                if g is None or g.is_empty:
                    continue
                x0, y0, x1, y1 = g.bounds
                if x0 < 0 or y0 < 0 or x1 > W or y1 > Hh:
                    continue
                hidden = occ_u if k2.location.z > key.location.z else unary_union([occ_u, key_img])
                if g.difference(hidden).area >= 0.85 * g.area:
                    full_other = True
                    break
            if full_other:
                rejects["other_key"] += 1
                continue
            accepted = (H_vis, px_per_mm, dist, target, occ_blade, occ_cuts)
            break
        if accepted is None:
            cleanup()
            continue
        H_vis, px_per_mm, dist, target, occ_blade, occ_cuts = accepted
        H_hid, _ = face_homography(sc, cam, key, -z_vis)
        H_mid, _ = face_homography(sc, cam, key, 0.0)

        focus_miss = 0.0
        if lift > 0 or rng.random() < 0.5:  # phone depth of field, sometimes focused off the key
            cam_data.dof.use_dof = True
            focus_miss = rng.uniform(-0.012, 0.012) if rng.random() < 0.75 else rng.choice([-1, 1]) * rng.uniform(0.03, 0.15)
            cam_data.dof.focus_distance = dist * (1 + focus_miss)
            cam_data.dof.aperture_fstop = rng.uniform(4, 16)
        env_map.inputs["Rotation"].default_value[2] = rng.uniform(0, 2 * math.pi)
        env_bg.inputs["Strength"].default_value = rng.uniform(0.15, 1.5)
        sc.view_settings.exposure = rng.uniform(-1.0, 0.3)
        tint = None
        if rng.random() < 0.3:  # warm or cool artificial light
            tint = rng.choice([(1.0, 0.82, 0.62), (1.0, 0.9, 0.78), (0.82, 0.9, 1.0)])
        lights = []
        if rng.random() < 0.5:
            p = target + Vector((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0.3, 0.8)))
            lo = add_light(rng, "AREA", p, rng.uniform(3, 30), rng.uniform(0.05, 0.6))
            look_at(lo, target)
            lights.append(lo)
        r = rng.random()
        if r < 0.45:  # broad ceiling panel or window overhead
            ld = bpy.data.lights.new("panel", "AREA")
            ld.shape = "RECTANGLE"
            ld.size, ld.size_y = rng.uniform(0.3, 1.5), rng.uniform(0.2, 1.0)
            ld.energy = rng.uniform(8, 120)
            lo = bpy.data.objects.new("panel", ld)
            bpy.context.collection.objects.link(lo)
            lo.location = target + Vector((rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(1.0, 2.2)))
            lo.rotation_euler = (rng.gauss(0, 0.15), rng.gauss(0, 0.15), rng.uniform(0, math.pi))
            lights.append(lo)
        elif r < 0.75:  # small light near the mirror direction: highlight streaks
            p = cam.location + Vector((rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0.2, 1.2)))
            lo = add_light(rng, "AREA", p, rng.uniform(0.5, 12), rng.uniform(0.03, 0.4))
            look_at(lo, target)
            lights.append(lo)
        hard = rng.random() < 0.4
        if hard:  # a small bright source low over the key: crisp shadows next to the blade
            el, azl, d = math.radians(rng.uniform(15, 70)), rng.uniform(0, 2 * math.pi), rng.uniform(0.3, 1.5)
            p = target + Vector((math.cos(el) * math.cos(azl), math.cos(el) * math.sin(azl), math.sin(el))) * d
            lights.append(add_light(rng, "POINT", p, rng.uniform(2, 25) * d * d, rng.uniform(0.0005, 0.006)))
        if rng.random() < 0.12:  # phone flash next to the lens
            lights.append(add_light(rng, "POINT", cam.location + cam.matrix_world.to_3x3() @ Vector((0.01, 0.0, 0)),
                                    rng.uniform(0.05, 0.5), 0.002))
        if tint:
            for lo in lights:
                lo.data.color = tint
        if real:
            photographer(cam, target, rng)
        elif rng.random() < 0.35:  # the photographer and phone above the key, seen in reflections
            bpy.ops.mesh.primitive_circle_add(vertices=48, radius=rng.uniform(0.04, 0.25), fill_type="NGON")
            occ_o = bpy.context.active_object
            occ_o.location = cam.location + Vector((rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0.05, 0.3)))
            mat, nodes, links, b = node_mat("occluder")
            g = rng.uniform(0.01, 0.15)
            b.inputs["Base Color"].default_value = (g * rng.uniform(0.7, 1.3), g, g * rng.uniform(0.7, 1.3), 1)
            b.inputs["Roughness"].default_value = 0.9
            occ_o.data.materials.append(mat)
            occ_o.visible_camera = False
        bpy.context.view_layer.update()

        cam_dir = (cam.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()
        view_tilt = math.degrees(math.acos(abs(cam_dir.z)))
        vidx = idx + v
        target_ae = rng.uniform(0.5, 0.92) if rng.random() < 0.85 else None  # some shots badly exposed
        t0 = time.time()
        if real:
            side = -1 if flipped else 1
            seen = surface_labels(sc, cam, key, blank, side, fam, W, Hh)
            window = blade_window(sc, H_vis, L, H, W, Hh) if BLADE_ONLY else None
            render_metered(sc, out_dir / f"{vidx:07d}.jpg", seen["near_key_px"], out_dir, target_ae, window)
        else:
            render_and_save(sc, out_dir / f"{vidx:07d}.jpg", H_vis, poly, out_dir, target_ae)
        label = dict(
            seed=seed, family=fam.name, bitting=bitting, flipped=flipped, wear=wear,
            blade_len=L, head_style=meta["head_style"], tip_style=meta["tip_style"],
            H_vis=H_vis, H_hid=H_hid, H_mid=H_mid, width=W, height=Hh, px_per_mm=px_per_mm,
            view_tilt=view_tilt, bg=bg_mode, distractors=len(others), fingers=len(finger_kinds), finger_kinds=finger_kinds,
            finger_back="back" in finger_kinds, lift=lift, plated=plated, tweezers=tweezers, touch_key=touch, finish=finish,
            laminate=laminate, lens=cam_data.lens, samples=sc.cycles.samples, tall=tall, grooves_random=grooves_random,
            focus_miss=focus_miss, hard_light=hard, tint=tint is not None, exposure_target=target_ae,
            occ_blade=occ_blade, occ_cuts=occ_cuts, render_s=time.time() - t0,
            outline=[list(map(float, p)) for p in poly.exterior.coords],
            spec=dict(stop=fam.stop, pins=fam.pins, first_cut=fam.first_cut, spacing=fam.spacing, root0=fam.root0,
                      increment=fam.increment, depths=list(fam.depths), cutter_angle=fam.cutter_angle,
                      flat=fam.flat, blade_h=fam.blade_h, thickness=fam.thickness),
            landmarks=blanks.landmarks(blank) if real else landmarks(fam, L, meta["tip"]), real_shape=meta["real"],
            roots=[(fam.cut_x(i, L), fam.root_height(c)) for i, c in enumerate(bitting)],
            stop=fam.stop, scene_idx=idx, preset="wide",
        )
        if REAL_BLANK > 0:
            label.update(real_blank=real, metal=metal if real else None,
                         **(seen if real else slab_labels(sc, cam, key, poly, -1 if flipped else 1, fam, meta, W, Hh)))
        if BLADE_ONLY and real:
            shift_labels(label, *window[:2])
            label.update(width=window[2] - window[0], height=window[3] - window[1], frame=[W, Hh], window=window)
        (out_dir / f"{vidx:07d}.json").write_text(json.dumps(label))
        labels.append(label)
        cleanup()
    print(f"rejects {idx} {json.dumps(rejects)}", flush=True)
    return labels


_libc = None


def release_heap():
    """Return freed heap to the OS. Blender's multithreaded mesh operations (booleans, bevel) leave
    freed memory in glibc's per-thread arenas; without this RSS grows by 10-20 MB per scene (measured:
    a key-building loop grew 296 MB in 150 iterations, 32 MB with malloc_trim, 21 MB with
    MALLOC_ARENA_MAX=1). Python-level allocations do not grow."""
    global _libc
    try:
        import ctypes
        _libc = _libc or ctypes.CDLL("libc.so.6")
        _libc.malloc_trim(0)
    except OSError:
        pass


def main():
    out_dir = Path(sys.argv[1])
    start, count = int(sys.argv[2]), int(sys.argv[3])
    n_views = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = start
    # Memory: see release_heap(). As a backstop, with MAX_SCENES set the process exits with code 3
    # after that many scenes; engine/render_worker.sh restarts it and rendered scenes are skipped.
    max_scenes = int(os.environ.get("MAX_SCENES", 0))
    rendered = 0
    while idx < start + count:
        if max_scenes and rendered >= max_scenes:
            sys.exit(3)
        if any((out_dir / f"{i:07d}.json").exists() for i in range(idx, idx + n_views)):
            idx += n_views
            continue
        t0 = time.time()
        render = render_wide if WIDE else render_one
        labels = render(out_dir, idx, seed=idx * 1000, n_views=n_views)
        release_heap()
        # Single-view benchmarks: a scene whose random framing cuts off the blade is re-drawn with the
        # next seed rather than dropped, so every family keeps its share (longer keys were dropped more).
        tries = 1
        while n_views == 1 and not labels and tries < 8:
            labels = render(out_dir, idx, seed=idx * 1000 + tries, n_views=n_views)
            tries += 1
        for lab in labels:
            print(f"{idx} {lab['family']} {lab['bitting']} {lab['render_s']:.2f}s", flush=True)
        print(f"scene {idx}: {len(labels)} views in {time.time() - t0:.1f}s", flush=True)
        rendered += 1
        idx += n_views


if __name__ == "__main__":
    main()
