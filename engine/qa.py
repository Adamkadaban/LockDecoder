"""QA contact sheets: render label overlays on synthetic images for visual inspection.

usage: python engine/qa.py DATA_DIR [N] [--zoom]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))


def apply_h(H, pts):
    pts = np.asarray(pts, float)
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H).T
    return p[:, :2] / p[:, 2:3]


def overlay(img_path, zoom=False):
    lab = json.loads(img_path.with_suffix(".json").read_text())
    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    if "near_px" in lab:  # REAL_BLANK sets: the edges on the far surface (blue) and on the near one
        for key, color in (("far_key_px", (0, 160, 255)), ("near_key_px", (0, 255, 0))):
            d.line([tuple(p) for p in lab[key] + lab[key][:1]], fill=color, width=1)
        marks = lab["landmarks_px"].values()
    else:
        out = apply_h(lab["H_vis"], lab["outline"])
        d.line([tuple(p) for p in out] + [tuple(out[0])], fill=(0, 255, 0), width=1)
        marks = [apply_h(lab["H_vis"], [p])[0] for p in lab.get("landmarks", {}).values()]
    for u, v in marks:
        d.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(255, 0, 255), width=2)
    for x, y in lab.get("roots", []):
        u, v = apply_h(lab.get("H_cut", lab["H_vis"]), [(x, y)])[0]
        d.ellipse([u - 3, v - 3, u + 3, v + 3], outline=(255, 0, 0), width=2)
    txt = f"{lab['family']} {lab['bitting']} tilt={lab['view_tilt']:.0f} ppm={lab['px_per_mm']:.1f} flip={lab['flipped']}"
    if zoom:
        blade = apply_h(lab["H_vis"], [(-3, -2), (lab["blade_len"] + 1, -2), (-3, 11), (lab["blade_len"] + 1, 11)])
        x0, y0 = blade.min(0) - 10
        x1, y1 = blade.max(0) + 10
        im = im.crop((int(x0), int(y0), int(x1), int(y1)))
        s = 640 / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
    else:
        im.thumbnail((640, 640))
        d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 14], fill=(0, 0, 0))
    d.text((3, 1), txt, fill=(255, 255, 255))
    return im


def sheet(data_dir, n=12, zoom=False, start=0):
    imgs = sorted(Path(data_dir).glob("*.jpg"))[start:start + n]
    tiles = [overlay(p, zoom) for p in imgs]
    cols = 3
    w = max(t.width for t in tiles)
    h = max(t.height for t in tiles)
    out = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * h), (40, 40, 40))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * w, (i // cols) * h))
    return out


if __name__ == "__main__":
    d = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    zoom = "--zoom" in sys.argv
    sheet(d, n, zoom).save(Path(d) / ("qa_zoom.jpg" if zoom else "qa.jpg"), quality=90)
