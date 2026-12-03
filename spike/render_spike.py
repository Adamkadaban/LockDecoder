"""Feasibility spike: render a spec-driven Schlage SC1 key with Cycles and exact projected labels."""
import json, math, random, sys, time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union

IN = 25.4
SC1 = dict(
    blade_h=0.343 * IN, first_cut=0.231 * IN, spacing=0.156 * IN,
    depth0=0.335 * IN, inc=0.015 * IN, angle=100.0, flat=0.031 * IN,
    pins=5, blade_len=1.03 * IN, thickness=0.085 * IN,
)

OUT = Path(__file__).parent / "out"
ASSETS = Path(__file__).parent / "assets"


def root_heights(spec, bitting):
    return [spec["depth0"] - d * spec["inc"] for d in bitting]


def top_edge(spec, bitting, x):
    """Height of bitting edge above the blade bottom at position x (mm from shoulder)."""
    slope = 1.0 / math.tan(math.radians(spec["angle"] / 2))
    y = spec["blade_h"]
    for i, r in enumerate(root_heights(spec, bitting)):
        cx = spec["first_cut"] + i * spec["spacing"]
        y = min(y, r + max(0.0, abs(x - cx) - spec["flat"] / 2) * slope)
    return y


def key_outline(spec, bitting):
    H, L = spec["blade_h"], spec["blade_len"]
    tip_start = spec["first_cut"] + (spec["pins"] - 1) * spec["spacing"] + spec["spacing"] * 0.55
    xs = np.linspace(0.0, tip_start, 600)
    top = [(x, top_edge(spec, bitting, x)) for x in xs]
    tip_y_top = 0.40 * H
    blade = Polygon([(0, 0)] + top + [(L, tip_y_top), (L, 0.12 * H), (L - 1.2, 0.0)])
    neck = box(-3.0, -0.6, 0.0, H + 1.3)
    head = box(-18.0, -6.0, -3.0, H + 6.0).buffer(1.2, join_style=1)
    wings = box(-13.5, -7.6, -9.0, H + 7.6).buffer(0.4, join_style=1)
    bow = Point(-21.5, H / 2).buffer(6.0, 64)
    shape = unary_union([blade, neck, head, wings, bow])
    hole = Point(-22.0, H / 2).buffer(2.4, 48)
    return shape.difference(hole)


def make_key(spec, bitting, mat):
    poly = key_outline(spec, bitting)
    cu = bpy.data.curves.new("key", "CURVE")
    cu.dimensions = "2D"
    cu.fill_mode = "BOTH"
    cu.extrude = spec["thickness"] / 2
    for ring in [poly.exterior, *poly.interiors]:
        pts = list(ring.coords)[:-1]
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for p, (x, y) in zip(sp.points, pts):
            p.co = (x, y, 0, 1)
        sp.use_cyclic_u = True
    obj = bpy.data.objects.new("key", cu)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.active_object
    t = spec["thickness"]
    # Milled keyway grooves on both faces (approximate Schlage C warding).
    for (y0, y1, face) in [(1.6, 3.0, 1), (4.6, 6.0, -1), (6.8, 7.6, 1)]:
        bpy.ops.mesh.primitive_cube_add(size=1)
        c = bpy.context.active_object
        c.scale = (spec["blade_len"] + 4, y1 - y0, t * 0.5)
        c.location = (spec["blade_len"] / 2 + 1.5, (y0 + y1) / 2, face * t / 2)
        mod = obj.modifiers.new("groove", "BOOLEAN")
        mod.object = c
        mod.operation = "DIFFERENCE"
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(c)
    bev = obj.modifiers.new("bevel", "BEVEL")
    bev.width = 0.12
    bev.segments = 2
    bev.limit_method = "ANGLE"
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    obj.scale = (0.001, 0.001, 0.001)  # mm -> m
    return obj


def metal_material(rng):
    mat = bpy.data.materials.new("metal")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    palette = [(0.85, 0.62, 0.30), (0.78, 0.78, 0.76), (0.72, 0.52, 0.28), (0.88, 0.80, 0.55)]
    b.inputs["Base Color"].default_value = (*rng.choice(palette), 1)
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Roughness"].default_value = rng.uniform(0.18, 0.45)
    return mat


def background(rng):
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0, 0, -0.0012))
    plane = bpy.context.active_object
    mat = bpy.data.materials.new("bg")
    mat.use_nodes = True
    nt = mat.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(20, 400)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*[rng.random() for _ in range(3)], 1)
    ramp.color_ramp.elements[1].color = (*[rng.random() for _ in range(3)], 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    bsdf = nt.nodes["Principled BSDF"]
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rng.uniform(0.4, 1.0)
    plane.data.materials.append(mat)


def world(rng):
    hdris = sorted(ASSETS.glob("*.hdr"))
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    env = w.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(rng.choice(hdris)))
    mapping = w.node_tree.nodes.new("ShaderNodeMapping")
    coord = w.node_tree.nodes.new("ShaderNodeTexCoord")
    mapping.inputs["Rotation"].default_value[2] = rng.uniform(0, 2 * math.pi)
    w.node_tree.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    w.node_tree.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    bgn = w.node_tree.nodes["Background"]
    bgn.inputs["Strength"].default_value = rng.uniform(0.6, 1.6)
    w.node_tree.links.new(env.outputs["Color"], bgn.inputs["Color"])


def camera(rng, key_center):
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = rng.uniform(24, 45)
    cam_data.clip_start = 0.005
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    tilt = math.radians(rng.uniform(0, 25))
    az = rng.uniform(0, 2 * math.pi)
    # Key (~62 mm) spans 45-85% of the 36 mm-wide sensor view.
    dist = 0.062 / rng.uniform(0.45, 0.85) * cam_data.lens / 36
    target = Vector(key_center) + Vector((rng.uniform(-0.004, 0.004), rng.uniform(-0.004, 0.004), 0))
    cam.location = target + Vector((math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt))) * dist
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.rotation_euler.rotate_axis("Z", rng.uniform(0, 2 * math.pi))
    return cam


def render(idx, seed):
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
    sc.cycles.samples = 64
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX"
    sc.render.resolution_x, sc.render.resolution_y = 1280, 960
    sc.render.image_settings.file_format = "JPEG"
    sc.view_settings.view_transform = "AgX"

    bitting = [rng.randint(0, 9) for _ in range(5)]
    for i in range(1, 5):  # Schlage MACS 7
        while abs(bitting[i] - bitting[i - 1]) > 7:
            bitting[i] = rng.randint(0, 9)
    key = make_key(SC1, bitting, metal_material(rng))
    flipped = rng.random() < 0.5
    key.rotation_euler = (math.pi if flipped else 0.0, 0, rng.uniform(0, 2 * math.pi))
    key.location = (0, 0, SC1["thickness"] / 2 * 0.001)
    background(rng)
    world(rng)
    bpy.context.view_layer.update()
    center = key.matrix_world @ Vector((-4.0, SC1["blade_h"] / 2, 0))
    cam = camera(rng, center)
    bpy.context.view_layer.update()

    def proj(x, y, z):
        co = world_to_camera_view(sc, cam, key.matrix_world @ Vector((x, y, z)))
        return [co.x * sc.render.resolution_x, (1 - co.y) * sc.render.resolution_y]

    zf = SC1["thickness"] / 2 * (-1 if flipped else 1)
    roots = root_heights(SC1, bitting)
    labels = {
        "bitting": bitting,
        "roots": [proj(SC1["first_cut"] + i * SC1["spacing"], r, zf) for i, r in enumerate(roots)],
        "shoulder_top": proj(0, SC1["blade_h"], zf),
        "shoulder_bottom": proj(0, 0, zf),
        "tip": proj(SC1["blade_len"], 0.25 * SC1["blade_h"], zf),
        "bottom_line": [proj(x, 0, zf) for x in (0, SC1["blade_len"] - 2)],
    }
    path = OUT / f"spike_{idx:03d}.jpg"
    sc.render.filepath = str(path)
    t = time.time()
    bpy.ops.render.render(write_still=True)
    labels["render_s"] = time.time() - t
    (OUT / f"spike_{idx:03d}.json").write_text(json.dumps(labels))
    print(idx, bitting, f"{labels['render_s']:.2f}s", flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for i in range(n):
        render(i, 1000 + i)
