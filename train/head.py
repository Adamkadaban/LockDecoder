"""Recognise a key's head: Kwikset-style (three spokes), Schlage-style (stepped), American Lock (trapezoid) or other.

usage: python head.py train OUT_DIR --data DIR[:N],... [--steps 4000] [--seed 0]
       python head.py predict CKPT CACHE_DIR=PHOTO_DIR ... --out HEADS.npz
       python head.py export CKPT OUT.onnx

Trained on renders (their head_style; `BRAND_HEADS` in engine/render.py draws the real shapes) and on KeyNet
landmarks (pseudo_locator.py), all Schlage. rank.py weighs the log-probabilities when it compares key types.
The crop is mirrored in web/src/lib/stamp.ts (headCrop).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import PX, X0, Y1, crop_affine, degrade, label_landmarks, photometric  # noqa: E402

CLASSES = ("kwikset", "schlage", "american", "other")
STYLES = {"kwikset3": 0, "schlage5": 1, "american": 2, "round": 3, "rect": 3, "blob": 3}
HX, HY, SIZE = (-3.3, 0.2), (-1.25, 2.25), 224  # window in blade heights around the shoulder; pixels
RES = SIZE / (HX[1] - HX[0])
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
ENCODER = os.environ.get("HEAD_ENCODER", "convnext_atto.d2_in1k")


def head_crop(img, M, pad=0):
    """The head upright and un-mirrored, with `pad` extra pixels on every side."""
    s = PX / RES
    T = np.array([[s, 0, (HX[0] - X0) * PX + (0.5 - pad) * s - 0.5], [0, s, (Y1 - HY[1]) * PX + (0.5 - pad) * s - 0.5], [0, 0, 1]])
    A = (np.vstack([M, [0, 0, 1]]) @ T)[:2]
    scale = np.sqrt(abs(np.linalg.det(A[:, :2])))
    if scale > 1.2:
        img = cv2.resize(img, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        A = A / scale
    out = cv2.warpAffine(img, A, (SIZE + 2 * pad, SIZE + 2 * pad), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return out[::-1].copy() if np.linalg.det(A[:, :2]) < 0 else out


def tensor(bgr):
    return ((bgr[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def model(ckpt=None):
    import timm
    m = timm.create_model(ENCODER, pretrained=ckpt is None, num_classes=len(CLASSES), drop_path_rate=0.0 if ckpt else 0.1)
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m


PAD = 48  # extra pixels around the cached crop, for the jitter


def _cache(item):
    """The head with a margin and small landmark errors, as JPEG bytes."""
    f, k = item
    rng = random.Random(f"{f}{k}")
    img = cv2.imread(str(next(p for p in (f.with_suffix(".jpg"), f.with_suffix(".png")) if p.exists())))
    sh, sb, bt = label_landmarks(json.loads(f.read_text()))[:3]
    bh = np.linalg.norm(sh - sb)
    n = lambda: np.array([rng.gauss(0, 0.05), rng.gauss(0, 0.05)]) * bh  # noqa: E731
    M = crop_affine(sb + n(), sh + n(), bt + n(), ortho=True)
    return cv2.imencode(".jpg", head_crop(img, M, pad=PAD), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]


WORDS = ("KW1", "USA", "SC1", "ILCO", "Kwikset", "SCHLAGE", "AMERICAN", "LOCK", "MASTER", "DO NOT", "DUPLICATE", "C", "5", "H", "TOUGH GUARD",
         "HOUSE", "LOWES", "AXXESS", "HILLMAN")
BRAND_WORDS = (("Kwikset", "KW1", "KWIKSET"), ("SCHLAGE", "SC1"), ("AMERICAN", "LOCK", "AMERICAN LOCK"), WORDS)


def relief(img, c, rng):
    """Raised lettering, codes, knurling and ridges that rendered heads lack: a light and a dark copy side by side."""
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.float32)
    x0, y0 = PAD + 30, PAD + 30
    if rng.random() < 0.7:  # words or digits, along or across the head
        for _ in range(rng.randint(1, 3)):
            t = rng.choice(BRAND_WORDS[c] if rng.random() < 0.6 else WORDS) if rng.random() < 0.65 else "".join(rng.choice("0123456789") for _ in range(rng.randint(4, 7)))
            tile = np.zeros((h, w), np.uint8)
            cv2.putText(tile, t, (rng.randint(x0, x0 + 60), rng.randint(y0 + 20, h - y0)), rng.choice([0, 2, 3, 4]), rng.uniform(0.5, 1.3), 255,
                        rng.randint(1, 3), cv2.LINE_AA)
            if rng.random() < 0.8:
                tile = cv2.warpAffine(tile, cv2.getRotationMatrix2D((x0 + 90, h / 2), rng.choice([90, -90]) + rng.gauss(0, 3), 1), (w, h))
            m = np.maximum(m, tile / np.float32(255))
    if rng.random() < 0.4:  # a knurled band
        yy, xx = np.mgrid[:h, :w]
        p = rng.uniform(4, 9)
        k = (np.maximum(np.sin(2 * np.pi * (xx + yy) / p), np.sin(2 * np.pi * (xx - yy) / p)) > 0.6).astype(np.float32)
        x, wd = rng.randint(x0, w - PAD - 60), rng.randint(20, 90)
        k[:, :x] = 0
        k[:, x + wd:] = 0
        m = np.maximum(m, k * rng.uniform(0.4, 1))
    if rng.random() < (0.8 if c == 1 else 0.12):  # ridges across the head, as on Schlage-style blanks
        x = PAD + SIZE - 0.2 * RES - rng.uniform(1.0, 1.35) * RES
        for d in np.cumsum([rng.uniform(5, 14) for _ in range(rng.randint(2, 5))]):
            cv2.line(m, (int(x - d), y0), (int(x - d) + rng.randint(-2, 2), h - y0), 1.0, rng.randint(1, 3), cv2.LINE_AA)
    if not m.any():
        return img
    d = rng.uniform(0.7, 2.0)
    a = rng.uniform(0, 2 * np.pi)
    T = np.float32([[1, 0, d * np.cos(a)], [0, 1, d * np.sin(a)]])
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.4, 1.2))
    s = (m - cv2.warpAffine(m, T, (w, h))) * rng.uniform(40, 200) + m * rng.gauss(0, 25)
    return np.clip(img + s[..., None], 0, 255).astype(np.uint8)


class Heads(torch.utils.data.Dataset):
    """Class-balanced random head crops."""

    def __init__(self, dirs, steps, seed, workers=4):
        from multiprocessing import Pool
        items, self.n, self.seed = [], steps, seed
        for d in dirs:
            path, _, cap = d.partition(":")
            files = sorted(Path(path).glob("*.json"))
            random.Random(0).shuffle(files)
            for f in files[: int(cap) if cap else None]:
                lab = json.loads(f.read_text())
                c = STYLES.get(lab["head_style"]) if "head_style" in lab else 1  # KeyNet: Schlage
                if c is not None:
                    items.append((c, "head_style" not in lab, f))
        with Pool(workers) as p:
            crops = p.map(_cache, [(f, 0) for _, _, f in items], chunksize=16)
        self.items = [[b for (k, _, _), b in zip(items, crops) if k == c] for c in range(len(CLASSES))]
        self.real = [b for (_, r, _), b in zip(items, crops) if r]  # real photos: 40% of the Schlage heads

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(self.seed * 10**7 + i)
        c = rng.randrange(len(CLASSES))
        real = c == 1 and self.real and rng.random() < 0.4
        out = cv2.imdecode(rng.choice(self.real if real else self.items[c]), cv2.IMREAD_COLOR)
        if not real:
            out = relief(out, c, rng)
        a, s = np.radians(rng.gauss(0, 5)), rng.uniform(0.85, 1.18)
        J = np.array([[s * np.cos(a), -s * np.sin(a) + rng.gauss(0, 0.06)], [s * np.sin(a), s * np.cos(a)]])
        p = np.array([-HX[0] * RES, SIZE / 2])
        t = p + PAD - J @ p + [rng.gauss(0, 6), rng.gauss(0, 6)]
        out = cv2.warpAffine(out, np.c_[J, t], (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < 0.5:
            out = out[::-1].copy()
        if rng.random() < 0.35:  # something in front of part of the head
            x, y = rng.randrange(SIZE - 40), rng.randrange(SIZE - 40)
            out[y:y + rng.randrange(30, 120), x:x + rng.randrange(30, 110)] = [rng.randrange(256) for _ in range(3)]
        if rng.random() < 0.3:
            out = degrade(out, rng)
        return tensor(photometric(out, rng)), c


@torch.no_grad()
def probs(m, crops, device="cuda"):
    """Class probabilities, averaged over the crop and its upside-down copy."""
    out = []
    for i in range(0, len(crops), 32):
        x = [torch.from_numpy(np.stack([tensor(v) for v in b])).to(device) for b in (crops[i:i + 32], [c[::-1] for c in crops[i:i + 32]])]
        out.append(sum(torch.softmax(m(v).float(), 1) for v in x) / 2)
    return torch.cat(out).cpu().numpy()


def train(a):
    torch.manual_seed(a.seed)
    ds = Heads(a.data.split(","), a.steps * a.bs, a.seed)
    print({c: len(v) for c, v in zip(CLASSES, ds.items)}, "real", len(ds.real), flush=True)
    dl = torch.utils.data.DataLoader(ds, a.bs, num_workers=a.workers, pin_memory=True)
    m = model().cuda()
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.1)
    for t, (x, y) in enumerate(dl):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(m(x.cuda(non_blocking=True)).float(), y.cuda(), label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if t % 250 == 249:
            print(t + 1, round(loss.item(), 3), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), Path(a.out) / "last.pt")


def predict(a):
    m = model(a.ckpt).cuda().eval()
    names, crops = [], []
    for spec in a.sets:
        cache, _, photos = spec.partition("=")
        at = {p.stem: p for p in Path(photos).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")}
        for f in sorted(Path(cache).glob("*.npz")):
            if f.stem in at:
                from PIL import Image, ImageOps
                img = np.array(ImageOps.exif_transpose(Image.open(at[f.stem])).convert("RGB"))[..., ::-1].copy()
                names.append(f.stem)
                crops.append(head_crop(img, np.load(f)["M"]))
    np.savez(a.out, n=names, P=probs(m, crops))
    print(a.out, len(names))


def export(a):
    from export_onnx import export as to_onnx, fp16_storage
    to_onnx(model(a.ckpt), (1, 3, SIZE, SIZE), Path(a.out), fp16_storage)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("train")
    p.add_argument("out")
    p.add_argument("--data", required=True)
    for k, v in (("steps", 4000), ("bs", 48), ("seed", 0), ("workers", 2), ("lr", 3e-4)):
        p.add_argument(f"--{k}", type=type(v), default=v)
    p = sub.add_parser("predict")
    p.add_argument("ckpt")
    p.add_argument("sets", nargs="+")
    p.add_argument("--out", required=True)
    p = sub.add_parser("export")
    p.add_argument("ckpt")
    p.add_argument("out")
    a = ap.parse_args()
    dict(train=train, predict=predict, export=export)[a.mode](a)
