"""Small synthetic-lettering baseline for the marking audit. Predicts brands, not families."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BRAND_NAMES = ("SCHLAGE", "KWIKSET")
W, H = 96, 32


def features(gray):
    a = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx, gy = (cv2.Sobel(a, cv2.CV_32F, dx, 1-dx, ksize=3) for dx in (1, 0))
    angle = np.floor(np.mod(np.arctan2(gy, gx), np.pi) * (8 / np.pi)).astype(int) % 8
    mag = np.hypot(gx, gy)
    y, x = np.indices(a.shape)
    bins = ((y // 8) * (W // 8) + x // 8) * 8 + angle
    hist = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=(H // 8)*(W // 8)*8)
    cells = hist.reshape(-1, 8)
    cells /= np.linalg.norm(cells, axis=1, keepdims=True) + 1
    return hist


@lru_cache(maxsize=64)
def glyph(font, text):
    face = ImageFont.truetype(str(font), 48)
    l, t, r, b = face.getbbox(text)
    mask = Image.new("L", (r-l, b-t))
    ImageDraw.Draw(mask).text((-l, -t), text, font=face, fill=255)
    return np.asarray(mask)


def example(rng, fonts, text):
    plane = np.zeros((H, W), np.float32)
    if text:
        word = (text.upper(), text.title(), text.lower())[int(rng.integers(3))]
        ink = glyph(fonts[int(rng.integers(len(fonts)))], word)
        w, h = int(rng.integers(75, 96)), int(rng.integers(19, 32))
        ox, oy = int(rng.integers(W-w+1)), int(rng.integers(H-h+1))
        plane[oy:oy+h, ox:ox+w] = cv2.resize(ink, (w, h), interpolation=cv2.INTER_AREA) / 255.
        if rng.random() < 0.5:
            plane -= np.roll(plane, 1, axis=int(rng.integers(2)))  # relief instead of printed ink
    plane *= rng.choice([-1., 1.]) * rng.uniform(35, 100)
    plane += rng.uniform(65, 180) + rng.normal(0, rng.uniform(0, 12), plane.shape)
    return features(np.clip(plane, 0, 255))


def train():
    root = Path("/usr/share/fonts/truetype")
    train_fonts = sorted((root / "dejavu").glob("DejaVuSans*.ttf"))
    val_fonts = sorted(root.glob("liberation*/Liberation*.ttf"))
    if not train_fonts or not val_fonts:
        raise ValueError("Brand probe requires the DejaVu Sans and Liberation font sets")
    rng = np.random.default_rng(42)
    def batch(fonts, distractors, n):
        labels = np.repeat(np.arange(3), n)
        x = [example(rng, fonts, BRAND_NAMES[i] if i < 2 else rng.choice(distractors)) for i in labels]
        return np.asarray(x), labels
    x, y = batch(train_fonts, ("", "ILLINOIS", "SAMPLE", "HARDWARE", "FRONT", "BRASS", "CATALOG"), 256)
    center = x.mean(axis=0)
    x -= center
    target = np.eye(3)[y]
    weights = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ (target - target.mean(axis=0)))

    def scores(x):
        logits = (x - center) @ weights
        return logits[..., :2] - logits[..., 2, None]

    v, labels = batch(val_fonts, ("", "RETIRED", "DISPLAY", "EXAMPLE", "SPARE", "ITEM"), 128)
    s = scores(v)
    # Choose the rejection threshold on synthetic negatives only, never on a photographed head.
    threshold = max(0., s[labels == 2].max())
    ok = (s.max(axis=1) > threshold) & (s.argmax(axis=1) == labels)
    print(f"Synthetic held-font brand labels returned correctly: {ok.sum()}/{(labels != 2).sum()} "
          f"(threshold set using {(labels == 2).sum()} synthetic non-brand examples)")

    def read(panel):
        h, w = panel.shape
        mark = panel[h//4:3*h//4, w//12:11*w//12]
        s = scores(features(mark))
        return BRAND_NAMES[s.argmax()] if s.max() > threshold else None
    return read
