"""Offline inventory pilot on manually annotated head markings. No decoder or private photo inputs.

python train/marking_audit.py --commons DIR   (originals, credits and names in data/markings/pilot.json)
"""
import argparse
import csv
import hashlib
import io
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
BRANDS = {"SCHLAGE", "KWIKSET"}
KNOWN = {"SC1", "SC4", "KW1"}
VIEWS = ("visible", "masked", "background")


def evidence(words):
    tokens = set(words)
    matches = tokens & KNOWN
    return tokens & BRANDS, next(iter(matches)) if len(matches) == 1 else None


def read_words(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode lettering patch")
    proc = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "7", "tsv"],
                          input=encoded.tobytes(), capture_output=True, timeout=15)
    if proc.returncode:
        raise RuntimeError(f"Tesseract failed: {proc.stderr.decode(errors='replace')}")
    records = csv.DictReader(io.StringIO(proc.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE)
    if not {"level", "conf", "text"}.issubset(records.fieldnames or []):
        raise ValueError("Tesseract did not produce word-level TSV")
    # Do not log, retain or return other inscriptions.
    words = set()
    for row in records:
        if row["level"] == "5" and float(row["conf"]) >= 50:
            words.add(row["text"].strip().upper().strip(".,:;()[]"))
    return evidence(words)


def views(gray, source, line):
    h, w = gray.shape
    sw, sh = source["reference_size"]
    if abs(w / h - sw / sh) > 0.005:
        raise ValueError("Source aspect ratio differs from annotation")
    scale = np.array([w / sw, h / sh])
    start, end = np.array(line[:4]).reshape(2, 2) * scale
    vec = end - start
    normal = np.array([-vec[1], vec[0]]) / np.linalg.norm(vec) * line[4] * scale.mean()
    # The annotated line runs left-to-right in reading order. Give it a margin
    # so masking removes the lettering but not the entire input.
    corners = np.float32([start - .1 * vec - normal, end + .1 * vec - normal, start - .1 * vec + normal])
    width = round(64 * 1.2 * np.linalg.norm(vec) / np.linalg.norm(normal))
    target = np.float32([[0, 0], [width, 0], [0, 128]])
    panel = cv2.warpAffine(gray, cv2.getAffineTransform(corners, target), (width, 128), flags=cv2.INTER_CUBIC)
    masked = panel.copy()
    masked[28:100, int(width / 12):int(np.ceil(width * 11 / 12))] = np.median(panel)
    x0, y0, x1, y1 = np.rint(np.array(source["background"]) * np.tile(scale, 2)).astype(int)
    background = cv2.resize(gray[y0:y1, x0:x1], (width, 128), interpolation=cv2.INTER_CUBIC)
    return dict(zip(VIEWS, (panel, masked, background), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commons", type=Path, required=True, help="directory with the two licensed Commons originals")
    parser.add_argument("--keynet", type=Path, default=ROOT / "data/keynet/png", help="prepared KeyNet PNG directory")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/markings/pilot.json")
    parser.add_argument("--brand-probe", action="store_true", help="also fit the synthetic brand-word baseline")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    counts = {v: Counter() for v in VIEWS}
    cv2.setNumThreads(1)
    brand = None
    if args.brand_probe:
        from brand_probe import train
        brand = train()
    for item in manifest["items"]:
        src = manifest["sources"][item["source"]]
        if "file" in src:
            path = args.commons / src["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"]:
                raise ValueError(f"{path}: expected the annotated original")
        else:
            path = args.keynet / (item["item"] + "_obverse.png")
        with Image.open(path) as im:
            patches = views(np.asarray(ImageOps.exif_transpose(im).convert("L")), src, item["line"])
        for variant, patch in patches.items():
            brands, family = read_words(patch)
            c = counts[variant]
            c["items"] += 1
            c["readable"] += item["legend"] is not None
            c["brand returned"] += bool(brands)
            c["legend matched"] += item["legend"] is not None and brands == {item["legend"]}
            c["family returned"] += family is not None
            c["family correct"] += family == item["family"]
            c["unknown items"] += item["family"] not in KNOWN
            c["unknown accepted"] += item["family"] not in KNOWN and family is not None
            if brand:
                word = brand(patch)
                c["probe returned"] += word is not None
                c["probe correct"] += word is not None and word == item["legend"]
    for view, c in counts.items():
        print(f"{view}: brand returned {c['brand returned']}/{c['items']}; "
              f"matched original brand legend {c['legend matched']}/{c['readable']}; "
              f"literal family returned {c['family returned']}/{c['items']} ({c['family correct']} correct); "
              f"unknown accepted {c['unknown accepted']}/{c['unknown items']}")
        if brand:
            print(f"  brand probe returned {c['probe returned']}/{c['items']}; "
                  f"matched original brand legend {c['probe correct']}/{c['readable']}")


if __name__ == "__main__":
    main()
