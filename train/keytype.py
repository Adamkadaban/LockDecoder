"""Name a key's maker from its head, and its type from its blade with the keyway and the proportions.

usage: python keytype.py train OUT_DIR --data DIR[:N],... [--blades DIR[:N],...] [--steps 24000] [--init CKPT [--photos DIR,...]]
       python keytype.py predict CKPT CACHE_DIR=PHOTO_DIR ... --out TYPES.npz
       python keytype.py export CKPT OUT.onnx

One network answers both questions, but never sees both parts at once. In the renders it learns from, the grooves always are
those of the type, so if it sees everything it trusts them blindly and overlooks a perfectly clear Kwikset head. On real keys
grooves vary and heads can be a copy's. rank.py weighs the log-probabilities of both answers, with weights from real photos
(LOOKS is the order of the outputs).

Trained on renders only. Those with real blanks (REAL_BLANK in engine/render.py) have each type's own keyway and length. Older
ones have the heads of Kwikset, Schlage and American Lock but grooves that mean nothing, so of them only the head is shown. In the
sets given with --blades the smaller makers' keys too often have a Kwikset or Schlage bow, so the heads of their keys without a
maker's own bow are not used. The browser cuts the same windows (KEY_VIEWS in web/src/lib/stamp.ts).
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
from decode import FAMILIES  # noqa: E402
from rank import LOOKS, blank, maker  # noqa: E402

# The windows, in blade heights: along the key from the shoulder (the head with its neck, and the blade), and up from the blade's
# back; pixels per blade height.
ALONG, HY, RES = ((-4.7, 0.3), (-0.8, 4.2)), (-1.25, 2.25), 64
WIDTH, HEIGHT = round(5.0 * RES), round((HY[1] - HY[0]) * RES)
GREY = (114, 114, 114)  # beyond the photo
TIP_STOP = {f.id for f in FAMILIES if f.stop == "tip"}
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
ENCODER = os.environ.get("KEYTYPE_ENCODER", "convnext_atto.d2_in1k")


def key_views(img, M, pad=0):
    """The key's head and its blade, both as in the blade's crop with the cuts up and the tip to the right, so a key seen from the
    back is mirrored. `pad`: extra pixels on every side. M: crop to photo (common.crop_affine)."""
    s, out = PX / RES, []
    scale = s * np.sqrt(abs(np.linalg.det(M[:2, :2])))
    if scale > 1.2:
        img = cv2.resize(img, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
    for x0, _ in ALONG:
        T = np.array([[s, 0, (x0 - X0) * PX + (0.5 - pad) * s - 0.5], [0, s, (Y1 - HY[1]) * PX + (0.5 - pad) * s - 0.5], [0, 0, 1]])
        A = (np.vstack([M[:2], [0, 0, 1]]) @ T)[:2] / (scale if scale > 1.2 else 1)
        out.append(cv2.warpAffine(img, A, (WIDTH + 2 * pad, HEIGHT + 2 * pad), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=GREY))
    return out


def tensor(bgr):
    return ((bgr[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def widened(ckpt, m):
    """The weights of a network that knew only the first of LOOKS, for m, with the outputs of the new types at the mean of the others."""
    w = torch.load(ckpt, map_location="cpu")
    for k, v in m.state_dict().items():
        if w[k].shape != v.shape:
            w[k] = torch.cat([w[k], w[k].mean(0, keepdim=True).expand(len(v) - len(w[k]), *v.shape[1:])])
    return w


def model(ckpt=None, types=len(LOOKS), drop=0.0):
    import timm
    m = timm.create_model(ENCODER, pretrained=ckpt is None, num_classes=types, drop_path_rate=drop)
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m


KEEP = 8.0  # weight of staying with the old network's answers when more types are learned
PAD = 28  # extra pixels around the cached crop, for the jitter
OLD_HEADS = 0.3  # share of older renders among the heads
# Share of keys centred on the shoulder of the cut edge, as crops are at first (pipeline.refine). On the other side of a KW10 it lies
# a cut further back, and once such a key is read its crop is centred there (pipeline.placed_by).
AT_STEP = 0.7
# BEST keys have no shoulder, so their crops start anywhere between the bow and the first deep cut: the share of them moved along
# the blade in training, and how far at most (blade heights).
ADRIFT = 0.6, 2.2
# When more types are learned: the share of photos without labels, on which it has to answer as before, and among the rest that of the new types.
PHOTOS, NEW = 0.3, 0.2
COPIES = 0.1  # share of heads that are those of some copy, on top of the copies rendered
STYLE_OF = {"kwikset3": "KW", "schlage5": "SC", "american": "AM"}  # heads of the older renders that are their maker's
WORDS = ("KW1", "USA", "SC1", "ILCO", "Kwikset", "SCHLAGE", "AMERICAN", "LOCK", "MASTER", "DO NOT", "DUPLICATE", "C", "5", "H", "TOUGH GUARD",
         "HOUSE", "LOWES", "AXXESS", "HILLMAN")
BRAND_WORDS = {"KW": ("Kwikset", "KW1", "KWIKSET"), "SC": ("SCHLAGE", "SC1"), "AM": ("AMERICAN", "LOCK", "AMERICAN LOCK")}


def _jpgs(img, M):
    return [cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 92])[1] for v in key_views(img, M, pad=PAD)]


def _cache(item):
    """What a render teaches, or None if nothing: its type, both views with a margin and small landmark errors as JPEG bytes, for
    each 1 for every type it may be, whether its blade is real, whether its head is, and whether that is no maker's own."""
    f, blades = item
    lab = json.loads(f.read_text())
    t, real = lab.get("family"), bool(lab.get("real_blank"))
    if t not in LOOKS or not (real or STYLE_OF.get(lab.get("head_style")) == t[:2]):
        return None
    cv2.setNumThreads(1)
    rng = random.Random(str(f))
    img = cv2.imread(str(f.with_suffix(".jpg")))
    sh, sb, bt = label_landmarks(lab)[:3]
    if rng.random() < AT_STEP:
        d = (bt - sb) / np.linalg.norm(bt - sb)
        sb = sb + d * np.dot(sh - sb, d)
    if t in TIP_STOP and rng.random() < ADRIFT[0]:
        d = (bt - sb) / np.linalg.norm(bt - sb) * rng.uniform(0, ADRIFT[1]) * np.linalg.norm(sh - sb)
        sb, sh = sb + d, sh + d
    n = lambda: np.array([rng.gauss(0, 0.03), rng.gauss(0, 0.03)]) * np.linalg.norm(sh - sb)  # noqa: E731
    M = crop_affine(sb + n(), sh + n(), bt + n(), ortho=True)
    may = [np.array([same(k) == same(t) for k in LOOKS], np.float32) for same in (maker, blank)]
    plain = lab.get("head_style") == "generic"
    return dict(type=t, views=_jpgs(img, M), may=may, blade=real, head=not (blades and plain), plain=plain)


def _photo(f):
    """The views of a photo of which only the place of the blade is known (`M` in NAME.npz beside NAME.png, as in common.RealOutlines)."""
    cv2.setNumThreads(1)
    return dict(type="", views=_jpgs(cv2.imread(str(f.with_suffix(".png"))), np.load(f)["M"]), may=[np.zeros(len(LOOKS), np.float32)] * 2)


def relief(img, maker, rng):
    """Raised lettering, codes, knurling and ridges on the head that rendered ones lack: a light and a dark copy side by side."""
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.float32)
    x1 = PAD + int(-ALONG[0][0] * RES)  # the head lies between x0 and x1
    x0, y0 = x1 - 180, PAD + 30
    if rng.random() < 0.7:  # words or digits, along or across the head
        for _ in range(rng.randint(1, 3)):
            t = rng.choice(BRAND_WORDS.get(maker, WORDS) if rng.random() < 0.6 else WORDS) if rng.random() < 0.65 else "".join(rng.choice("0123456789") for _ in range(rng.randint(4, 7)))
            tile = np.zeros((h, w), np.uint8)
            cv2.putText(tile, t, (rng.randint(x0, x0 + 60), rng.randint(y0 + 20, h - y0)), rng.choice([0, 2, 3, 4]), rng.uniform(0.5, 1.3), 255,
                        rng.randint(1, 3), cv2.LINE_AA)
            if rng.random() < 0.8:
                tile = cv2.warpAffine(tile, cv2.getRotationMatrix2D((x0 + 90, h / 2), rng.choice([90, -90]) + rng.gauss(0, 3), 1), (w, h))
            m[:, :x1] = np.maximum(m[:, :x1], tile[:, :x1] / np.float32(255))
    if rng.random() < 0.4:  # a knurled band
        yy, xx = np.mgrid[:h, :x1]
        p = rng.uniform(4, 9)
        k = (np.maximum(np.sin(2 * np.pi * (xx + yy) / p), np.sin(2 * np.pi * (xx - yy) / p)) > 0.6).astype(np.float32)
        x, wd = rng.randint(x0, x1 - 60), rng.randint(20, 90)
        k[:, :x] = 0
        k[:, x + wd:] = 0
        m[:, :x1] = np.maximum(m[:, :x1], k * rng.uniform(0.4, 1))
    if rng.random() < (0.8 if maker == "SC" else 0.12):  # ridges across the head, as on Schlage-style blanks
        x = x1 - rng.uniform(1.0, 1.35) * RES
        for d in np.cumsum([rng.uniform(5, 14) for _ in range(rng.randint(2, 5))]):
            cv2.line(m, (int(x - d), y0), (int(x - d) + rng.randint(-2, 2), h - y0), 1.0, rng.randint(1, 3), cv2.LINE_AA)
    if not m.any():
        return img
    d, a = rng.uniform(0.7, 2.0), rng.uniform(0, 2 * np.pi)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.4, 1.2))
    s = (m - cv2.warpAffine(m, np.float32([[1, 0, d * np.cos(a)], [0, 1, d * np.sin(a)]]), (w, h))) * rng.uniform(40, 200) + m * rng.gauss(0, 25)
    return np.clip(img + s[..., None], 0, 255).astype(np.uint8)


class Keys(torch.utils.data.Dataset):
    """Random views of heads and blades, every type equally often."""

    def __init__(self, dirs, blades, steps, seed, workers=4, photos=(), known=0):
        from multiprocessing import Pool
        files, self.n, self.seed, self.known = [], steps, seed, known
        for d, only in [(d, False) for d in dirs] + [(d, True) for d in blades]:
            path, _, cap = d.partition(":")
            found = sorted(Path(path).glob("*.json"))
            random.Random(0).shuffle(found)
            files += [(f, only) for f in found[: int(cap) if cap else None]]
        with Pool(workers) as p:
            self.items = [c for c in p.map(_cache, files, chunksize=16) if c]
            self.photos = p.map(_photo, [f for d in photos for f in sorted(Path(d).glob("*.npz"))], chunksize=8)
        self.blades = [[c for c in self.items if c["type"] == k and c["blade"]] for k in LOOKS]
        self.heads = [[c for c in v if c["head"]] for v in self.blades]
        self.old = [c for c in self.items if not c["blade"]]
        self.plain = [c for c in self.items if c["head"] and c["plain"]]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        rng, r = random.Random(self.seed * 10**7 + i), np.random.default_rng(self.seed * 10**7 + i)
        head = rng.random() < 0.5
        if self.photos and rng.random() < PHOTOS:
            key = rng.choice(self.photos)
        elif self.known and rng.random() < NEW:
            key = rng.choice(rng.choice((self.heads if head else self.blades)[self.known:]))
        elif head and self.old and rng.random() < OLD_HEADS:
            key = rng.choice(self.old)
        else:
            key = rng.choice(rng.choice([v for v in (self.heads if head else self.blades) if v]))  # there may be no renders of a type
        img = cv2.imdecode((rng.choice(self.plain) if head and key["type"] and rng.random() < COPIES else key)["views"][0 if head else 1], cv2.IMREAD_COLOR)
        if head and key["type"] and rng.random() < 0.5:
            img = relief(img, key["type"][:2], rng)
        a, s = np.radians(rng.gauss(0, 1.6)), np.exp(rng.gauss(0, 0.05))
        J = np.array([[s * np.cos(a), -s * np.sin(a) + rng.gauss(0, 0.03)], [s * np.sin(a), s * np.exp(rng.gauss(0, 0.03)) * np.cos(a)]])
        p = np.array([-ALONG[0 if head else 1][0] * RES, HEIGHT * 0.64])
        along = rng.gauss(0, 3) + (rng.uniform(-28, 28) if rng.random() < 0.08 else 0)  # the shoulder is sometimes found elsewhere
        img = cv2.warpAffine(img, np.c_[J, p + PAD - J @ p + [along, rng.gauss(0, 3)]], (WIDTH, HEIGHT),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < 0.35:  # something in front of part of the key
            u, v = rng.randrange(WIDTH - 40), rng.randrange(HEIGHT - 30)
            img[v:v + rng.randrange(20, 110), u:u + rng.randrange(25, 120)] = r.integers(0, 256, 3)
        if rng.random() < 0.4:
            img = degrade(img, rng)
        return tensor(photometric(img, rng)), key["may"][0 if head else 1]


@torch.no_grad()
def probs(m, keys, device="cuda"):
    """How likely each of LOOKS is by the head (which tells makers apart) and by the blade, for the key_views of several keys."""
    out = []
    for i in range(0, len(keys), 32):
        x = torch.from_numpy(np.stack([tensor(v) for k in keys[i:i + 32] for v in k])).to(device)
        out.append(torch.softmax(m(x).float(), 1).unflatten(0, (-1, 2)))
    return torch.cat(out).cpu().numpy()


def train(a):
    torch.manual_seed(a.seed)
    torch.multiprocessing.set_sharing_strategy("file_system")
    known = len(torch.load(a.init, map_location="cpu")["head.fc.bias"]) if a.init else 0
    ds = Keys(a.data.split(","), a.blades.split(",") if a.blades else [], a.steps * a.bs, a.seed, a.workers, a.photos.split(",") if a.photos else [], known)
    print({k: (len(h), len(b)) for k, h, b in zip(LOOKS, ds.heads, ds.blades)}, "older heads", len(ds.old), flush=True)
    dl = torch.utils.data.DataLoader(ds, a.bs, num_workers=a.workers, pin_memory=True)
    m = model(drop=0.0 if a.init else 0.1)
    if a.init:
        m.load_state_dict(widened(a.init, m))
        old = model(a.init, known).cuda().eval()
    m = m.cuda()
    mean = {k: v.detach().clone() for k, v in m.state_dict().items()}  # weights averaged over the last steps
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.1)
    right = 0
    for t, (x, y) in enumerate(dl):
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = m(x.cuda(non_blocking=True)).float().log_softmax(1)
        # Of a key that may be of several types only the sum of their probabilities counts. A tenth of the answer is shared by all.
        new = y[:, known:].sum(1) > 0
        loss = -(0.9 * (z[new] + y[new].log()).logsumexp(1) + 0.1 * z[new].mean(1)).sum()
        if known:  # what the old network knows is answered as it does, with next to nothing for the new types
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                was = old(x.cuda(non_blocking=True)).float().softmax(1)
            was = torch.cat([was * 0.995, was.new_full((len(was), len(LOOKS) - known), 0.005 / (len(LOOKS) - known))], 1)
            loss = loss + KEEP * (was * (was.log() - z))[~new].sum()
        loss = loss / len(y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        for k, v in m.state_dict().items():
            mean[k].lerp_(v.detach(), 0.002) if v.is_floating_point() else mean[k].copy_(v)
        right += (y.gather(1, z.argmax(1)[:, None]) > 0).float().mean().item()
        if t % 500 == 499:
            print(t + 1, f"loss {loss.item():.3f}, right {right / 500:.1%}", flush=True)
            right = 0
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save(mean, Path(a.out) / "last.pt")


def predict(a):
    from PIL import Image, ImageOps
    m = model(a.ckpt).cuda().eval()
    names, crops = [], []
    for spec in a.sets:
        cache, _, photos = spec.partition("=")
        at = {p.stem: p for p in Path(photos).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")}
        for f in sorted(Path(cache).glob("*.npz")):
            if f.stem in at:
                img = np.array(ImageOps.exif_transpose(Image.open(at[f.stem])).convert("RGB"))[..., ::-1].copy()
                names.append(f.stem)
                crops.append(key_views(img, np.load(f)["M"]))
    np.savez(a.out, n=names, P=probs(m, crops))
    print(a.out, len(names))


def export(a):
    from export_onnx import export as to_onnx, fp16_storage, int8_storage
    to_onnx(model(a.ckpt), (2, 3, HEIGHT, WIDTH), Path(a.out), int8_storage if a.int8 else fp16_storage)  # both views at once


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("train")
    p.add_argument("out")
    p.add_argument("--data", required=True)
    p.add_argument("--blades", default="", help="sets of whose keys with no maker's bow only the blade is used")
    p.add_argument("--init", default="", help="start from this network and learn only the types it does not know")
    p.add_argument("--photos", default="", help="photos without labels on which it has to answer as before")
    for k, v in (("steps", 24000), ("bs", 48), ("seed", 0), ("workers", 5), ("lr", 4e-4)):
        p.add_argument(f"--{k}", type=type(v), default=v)
    p = sub.add_parser("predict")
    p.add_argument("ckpt")
    p.add_argument("sets", nargs="+")
    p.add_argument("--out", required=True)
    p = sub.add_parser("export")
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--int8", action="store_true", help="store the weights in 8 bits instead of 16")
    a = ap.parse_args()
    dict(train=train, predict=predict, export=export)[a.mode](a)
