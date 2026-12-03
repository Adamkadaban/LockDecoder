import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
out = Path(__file__).parent / "out"
tiles = []
for j in sorted(out.glob("spike_*.json")):
    L = json.loads(j.read_text()); im = Image.open(j.with_suffix(".jpg")).convert("RGB"); d = ImageDraw.Draw(im)
    for (x, y), b in zip(L["roots"], L["bitting"]):
        d.ellipse([x-4, y-4, x+4, y+4], outline=(255, 0, 0), width=2); d.text((x+6, y-6), str(b), fill=(255, 0, 0))
    for k, c in [("shoulder_top", (0, 255, 0)), ("shoulder_bottom", (0, 255, 255)), ("tip", (255, 0, 255))]:
        x, y = L[k]; d.ellipse([x-5, y-5, x+5, y+5], outline=c, width=2)
    d.line([tuple(p) for p in L["bottom_line"]], fill=(0, 128, 255), width=1)
    im.save(j.with_name(j.stem + "_ov.jpg")); tiles.append(im.resize((640, 480)))
sheet = Image.new("RGB", (1280, 480 * ((len(tiles) + 1) // 2)))
for i, t in enumerate(tiles): sheet.paste(t, ((i % 2) * 640, (i // 2) * 480))
sheet.save(out / "sheet.jpg")
