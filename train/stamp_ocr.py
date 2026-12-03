"""Stamped-code candidates from a key head crop with an off-the-shelf OCR (RapidOCR, PP-OCR ONNX).

usage: python stamp_ocr.py HEAD_DIR OUT.json  (run with the OCR environment's python)
For every head crop, reads text in four orientations and keeps digit strings of 4 to 7 digits with
the recogniser's confidence. Nothing here knows the key type; candidates are checked against the
traced edge by stamp_check.py.
"""
import json
import re
import sys
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR

ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def candidates(ocr, img):
    big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    out = {}
    for deg, rot in ROTATIONS.items():
        res, _ = ocr(big if rot is None else cv2.rotate(big, rot))
        for _, text, conf in res or []:
            for run in re.findall(r"\d{4,7}", re.sub(r"\s", "", text)):
                if conf > out.get(run, 0.0):
                    out[run] = float(conf)
    return sorted(out.items(), key=lambda kv: -kv[1])


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    ocr = RapidOCR()
    result = {p.stem: candidates(ocr, cv2.imread(str(p))) for p in sorted(src.glob("*.png"))}
    dst.write_text(json.dumps(result))
    print("read", len(result))


if __name__ == "__main__":
    main()
