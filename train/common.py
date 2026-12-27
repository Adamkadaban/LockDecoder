"""Shared geometry, augmentation and datasets for the locator and reader models."""
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

LANDMARKS = ("shoulder_bit", "shoulder_back", "back_tip", "tip")

# Canonical rectified blade frame, in blade-height units (bh): x along the back toward the tip,
# y from the blade back (0) to the uncut bitting edge (1).
PX = 180.0
CW, CH = 768, 320
X0 = -0.3
Y1 = 1.428          # top of the crop
Y0 = Y1 - CH / PX   # bottom of the crop (about -0.35)


def apply_h(H, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, np.float64).T
    return p[:, :2] / p[:, 2:3]


def label_landmarks(lab):
    """Image-pixel landmarks from a render label: as drawn on the camera-side surface, or, in the older sets
    whose blades are plain slabs, key-frame mm landmarks through H_vis."""
    if "landmarks_px" in lab:
        return np.array([lab["landmarks_px"][k] for k in LANDMARKS], np.float64)
    pts = np.array([lab["landmarks"][k] for k in LANDMARKS], np.float64)
    return apply_h(lab["H_vis"], pts)


def crop_affine(sb, sh, bt, ortho=False):
    """2x3 matrix mapping canonical crop pixels (u, v) to image pixels.

    sb: shoulder_back, sh: shoulder_bit, bt: back_tip (image px).
    ortho: make the crop's vertical axis perpendicular to the blade back (sb -> bt), keeping only
    the height of sh above the back. A flat key has no shear; the shoulder_back landmark is the
    least certain one, and taking the vertical axis from it sheared real-photo crops by 5-25
    degrees, which the edge-based refinement then preserved.
    """
    sb, sh, bt = (np.asarray(p, np.float64) for p in (sb, sh, bt))
    ey = sh - sb
    d = bt - sb
    if ortho:
        n = np.array([d[1], -d[0]]) / (np.linalg.norm(d) + 1e-9)
        ey = n * float(np.dot(ey, n))
    ex = d / (np.linalg.norm(d) + 1e-9) * np.linalg.norm(ey)
    # img = sb + x*ex + y*ey with x = X0 + u/PX, y = Y1 - v/PX
    M = np.zeros((2, 3))
    M[:, 0] = ex / PX
    M[:, 1] = -ey / PX
    M[:, 2] = sb + X0 * ex + Y1 * ey
    return M


def invert_affine(M):
    A = np.vstack([M, [0, 0, 1]])
    return np.linalg.inv(A)[:2]


def warp_crop(img, M, size=(CW, CH), target=None):
    """Sample the canonical crop from img. Sources much finer than the crop are area-downsampled
    first so the crop matches the training distribution (about 0.4 to 1.2 source px per crop px)."""
    scale = np.sqrt(abs(np.linalg.det(M[:, :2])))  # source px per crop px
    target = target or 1.2
    if scale > target * 1.1:
        f = target / scale
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        M = M * f
    return cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def outline_mask(outline_mm, H_vis, M, size=(CW, CH)):
    """Anti-aliased amodal face-plane outline mask in crop coordinates (float 0..1)."""
    return polygon_mask(apply_h(H_vis, outline_mm), M, size)


def polygon_mask(img_pts, M, size=(CW, CH)):
    """Anti-aliased mask in crop coordinates (float 0..1) of a polygon in image pixels."""
    img_pts = np.asarray(img_pts, np.float64)
    Minv = invert_affine(M)
    crop_pts = img_pts @ Minv[:, :2].T + Minv[:, 2]
    mask = np.zeros((size[1], size[0]), np.uint8)
    shift = 4
    pts = np.round(crop_pts * (1 << shift)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA, shift=shift)
    return mask.astype(np.float32) / 255.0


def face_mask(lab, M, far=False):
    """The key's outline on the camera-side surface of the blade, or on its far side. Real blanks are thinner
    and set back where the cuts are, so the newer renders carry both outlines as image polygons."""
    k = "far_key_px" if far else "near_key_px"
    if k in lab:
        return polygon_mask(lab[k], M)
    return outline_mask(lab["outline"], lab["H_hid" if far else "H_vis"], M)


def mislabelled(lab):
    """Renders made before the fix of the plastic sheet some keys lie under: it shifted the key by 4 to 5 px."""
    return bool(lab.get("laminate")) and "near_key_px" not in lab


# ----------------------------------------------------------------- augmentation
def photometric(img, rng: random.Random, strong=True):
    img = img.astype(np.float32)
    if rng.random() < 0.8:
        a = rng.uniform(0.6, 1.4)
        b = rng.uniform(-30, 30)
        img = img * a + b
    if rng.random() < 0.5:
        g = rng.uniform(0.7, 1.4)
        img = 255.0 * np.clip(img / 255.0, 0, 1) ** g
    if rng.random() < 0.5:  # white balance
        img = img * np.array([rng.uniform(0.8, 1.2) for _ in range(3)], np.float32)
    if rng.random() < 0.3:  # saturation
        gray = img.mean(-1, keepdims=True)
        img = gray + (img - gray) * rng.uniform(0.0, 1.5)
    img = np.clip(img, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    if strong and rng.random() < 0.5:  # low source resolution
        f = rng.uniform(0.12, 0.8) if rng.random() < 0.4 else rng.uniform(0.22, 0.8)
        small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if rng.random() < 0.4:
        s = rng.uniform(0.3, 2.0)
        img = cv2.GaussianBlur(img, (0, 0), s)
    if rng.random() < 0.15:  # motion blur
        k = rng.randint(3, 9)
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1.0 / k
        R = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kern = cv2.warpAffine(kern, R, (k, k))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
    if rng.random() < 0.5:
        n = rng.uniform(1, 10)
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, n, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        q = rng.randint(35, 95)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if rng.random() < 0.05:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return img


def degrade(img, rng: random.Random, f=None):
    """A photo that went through a phone's or a video site's processing: optional motion blur, then
    downscaled (by f, default 0.25 to 0.7), sharpened (bright and dark halos along edges), chroma
    subsampled, and compressed as JPEG or WebP (VP8 intra frames, like video), then scaled back up so
    labels keep their pixel coordinates."""
    h, w = img.shape[:2]
    if rng.random() < 0.3:
        k = rng.randint(3, 7)
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1.0 / k
        R = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kern = cv2.warpAffine(kern, R, (k, k))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
    f = f or rng.uniform(0.25, 0.7)
    small = cv2.resize(img, (max(16, int(w * f)), max(16, int(h * f))), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.6:
        x = small.astype(np.float32)
        a = rng.uniform(0.4, 2.0)
        small = np.clip(x * (1 + a) - cv2.GaussianBlur(x, (0, 0), rng.uniform(0.6, 1.6)) * a, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        sh, sw = ycc.shape[:2]
        c = cv2.resize(cv2.resize(ycc[..., 1:], (max(1, sw // 2), max(1, sh // 2)), interpolation=cv2.INTER_AREA),
                       (sw, sh), interpolation=cv2.INTER_LINEAR)
        ycc[..., 1:] = c
        small = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode(".webp", small, [cv2.IMWRITE_WEBP_QUALITY, rng.randint(5, 55)])
    else:
        ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(12, 60)])
    if ok:
        small = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.resize(small, (w, h), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))


def overexpose(img, rng: random.Random):
    """A blown-out photo. Light spreads in the lens before the sensor clips it, so a bright key looks larger than
    it is: online, keys with over a fifth of the blade white read about a quarter of a depth step too shallow."""
    x = (img.astype(np.float32) / 255) ** 2.2
    x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.6, 3.0))
    if rng.random() < 0.4:  # veiling glare
        x = x + rng.uniform(0.02, 0.15) * cv2.GaussianBlur(x, (0, 0), rng.uniform(8, 30))
    level = float(np.percentile(x.max(-1), rng.uniform(40, 90)))
    x = np.clip(x * np.clip(rng.uniform(1.0, 3.0) / max(level, 1e-3), 1, 12), 0, 1)
    return (x ** (1 / 2.2) * 255).astype(np.uint8)


def edge_bands(img, mask, rng: random.Random):
    """Shade a strip of the blade along its bottom or cut edge, as a bevel, a burr or a reflection does. The strip
    is still blade: the reader used to leave it out and place the bottom edge up to a tenth of a blade height high."""
    out = img.astype(np.float32)
    rows = np.arange(mask.shape[0], dtype=np.float32)[:, None]
    solid = mask > 0.5
    has = solid.any(0)
    if has.sum() < 50:
        return img
    bottom = rng.random() < 0.75
    edge = np.where(has, mask.shape[0] - solid[::-1].argmax(0) if bottom else solid.argmax(0), -999).astype(np.float32)
    w = PX * rng.uniform(0.02, 0.11 if bottom else 0.05)
    d = (edge[None] - rows if bottom else rows - edge[None])  # px inside the blade
    a = np.clip((w - d) / max(w * rng.uniform(0.1, 0.6), 1.0) + 0.5, 0, 1) * mask * has[None]
    if rng.random() < 0.5:
        to = out * rng.uniform(0.35, 0.8)
    elif rng.random() < 0.6:
        to = out + (255 - out) * rng.uniform(0.2, 0.8)
    else:  # the colour of what lies beside the key
        side = (rows > edge[None] + 4) & (rows < edge[None] + 40) if bottom else (rows < edge[None] - 4) & (rows > edge[None] - 40)
        side = side & has[None]
        to = out * 0.4 + 0.6 * (np.median(img[side], 0) if side.sum() > 50 else 128)
    return np.clip(out + (to - out) * a[..., None], 0, 255).astype(np.uint8)


def _tops(mask):
    """Sub-pixel row of the mask's upper edge in every column (NaN where the column is empty)."""
    solid = mask >= 0.5
    has = solid.any(0)
    v = solid.argmax(0)
    u = np.arange(mask.shape[1])
    a, b = mask[np.maximum(v - 1, 0), u], mask[v, u]
    return np.where(has, np.where(v > 0, v - (b - 0.5) / np.maximum(b - a, 1e-6), 0.0), np.nan)


def recut(img, masks, rng: random.Random, shoulder, bh):
    """Cut the key in a crop to another, arbitrary shape: ridges between cuts taken off, further cuts anywhere, at any
    depth, width and angle. The edge, the wall behind it and the background slide down together, so the metal looks
    as sharp or blurred as before; the face below stays. Trained on regular cuts only, the reader drew a ridge between
    any two of them, also on keys where neighbouring cuts share one flat.

    `masks` are the near face's outline and optionally the far one's; `shoulder` (column) and `bh` are in px."""
    near = masks[0]
    H, W = near.shape
    top = _tops(near)
    solid = near >= 0.5
    has = np.nonzero(solid.any(0))[0]
    if not len(has):
        return img, masks
    x0, x1 = max(1, int(shoulder + 0.22 * bh)), min(W - 1, int(has[-1] - 0.3 * bh))
    if x1 - x0 < 0.8 * bh or np.isnan(top[x0:x1]).any() or not 2 < np.min(top[x0:x1]):
        return img, masks
    x = np.arange(x0, x1, dtype=np.float64)
    y = top[x0:x1]
    bottom = np.median(H - solid[::-1, x0:x1].argmax(0))
    floor = bottom - rng.uniform(0.45, 0.6) * bh  # never cut deeper than this row
    new = y.copy()
    r = rng.random()
    if r < 0.65:  # ridges
        ys = cv2.GaussianBlur(y[None].astype(np.float32), (0, 0), 0.02 * bh)[0]
        low = [i for i in range(1, len(ys) - 1) if ys[i] >= ys[max(0, i - int(0.12 * bh)):i + int(0.12 * bh) + 1].max()]
        low = [i for k, i in enumerate(low) if k == 0 or i - low[k - 1] > 0.12 * bh]
        every = rng.random() < 0.25
        for a, b in zip(low, low[1:]):
            if every or rng.random() < 0.5:
                line = np.interp(x, [x[a], x[b]], [ys[a], ys[b]])
                lift = (rng.random() ** 2 * max(0.0, float(np.max(line[a:b + 1] - y[a:b + 1])))) if rng.random() < 0.5 else 0.0
                new[a:b + 1] = np.maximum(new[a:b + 1], line[a:b + 1] - lift)
    if r > 0.4:  # further cuts
        for _ in range(rng.choice((1, 1, 2, 3))):
            c, flat = rng.uniform(x0, x1), bh * rng.uniform(0.04, 0.35)
            root = rng.uniform(np.interp(c, x, y), floor)
            new = np.maximum(new, root - math.tan(math.radians(rng.uniform(33, 62))) * np.maximum(np.abs(x - c) - flat / 2, 0))
    if rng.random() < 0.25:  # rough, worn or filed
        n = cv2.GaussianBlur(np.random.default_rng(rng.randint(0, 2**31)).normal(size=(1, len(x))).astype(np.float32), (0, 0), bh * rng.uniform(0.01, 0.06))[0]
        new = new + np.abs(n) / max(float(np.abs(n).max()), 1e-6) * bh * rng.uniform(0.005, 0.03)
    new = np.maximum(np.minimum(new, np.maximum(floor, y)), y)
    ramp = np.clip(np.minimum(x - x0, x1 - 1 - x) / (0.05 * bh), 0, 1)
    d = np.zeros(W)
    d[x0:x1] = (new - y) * ramp
    d = np.maximum(cv2.GaussianBlur(d[None].astype(np.float32), (0, 0), max(0.6, 0.006 * bh))[0], 0)
    if d.max() < 2:
        return img, masks
    rows = np.arange(H, dtype=np.float32)[:, None]
    edge = np.where(np.isnan(top), 0, top).astype(np.float32) + d
    back = edge if len(masks) < 2 else np.fmin(edge, np.nan_to_num(_tops(masks[1]), nan=1e6).astype(np.float32) + d)
    keep = np.maximum(back - 0.06 * bh, 1)  # the wall and a margin above it move as one; the background is stretched
    src = rows - d[None] * np.clip(rows / keep[None], 0, 1)
    cols = np.broadcast_to(np.arange(W, dtype=np.float32)[None], src.shape)
    moved = cv2.remap(img, cols, src.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m, f = bh * rng.uniform(0.01, 0.035), bh * rng.uniform(0.01, 0.03)
    a = (np.clip((rows - edge[None] - m) / f, 0, 1) * 1.0)[..., None]
    a = np.where(d[None, :, None] > 0, a, 1.0)
    out = np.clip(moved * (1 - a) + img * a, 0, 255).astype(np.uint8)
    down = [cv2.remap(k.astype(np.float32), cols, (rows - d[None]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for k in masks]
    return out, [np.minimum(k, v) for k, v in zip(masks, down)]


def shoulder_in(M0, M):
    """Column of the shoulder and blade height (px) in crop M, for a key whose canonical crop is M0."""
    T = np.linalg.inv(np.vstack([M, [0, 0, 1]])) @ np.vstack([M0, [0, 0, 1]])
    return float((T @ np.array([-X0 * PX, (Y1 - 1) * PX, 1]))[0]), PX * float(np.sqrt(abs(np.linalg.det(T[:2, :2]))))


MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def to_tensor(img_bgr):
    rgb = img_bgr[..., ::-1].astype(np.float32)
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


def wide_affine(M, rng, k=1.0):
    """Crop M placed carelessly, as on photos where the locator is off: moved by up to a third of a blade
    height, scaled by up to a quarter and turned by a few degrees (all times k). With crops that always sit
    right, the reader learned where edges usually are and drew them there: on 4 in 10 online photos its
    bottom edge followed the crop instead of the photo."""
    s = math.exp(k * max(-0.28, min(0.28, rng.gauss(0, 0.12))))
    a = math.radians(k * max(-8.0, min(8.0, rng.gauss(0, 3.0))))
    x, y = k * rng.uniform(-0.35, 0.35), k * rng.uniform(-0.25, 0.25)
    c, n = s * math.cos(a), s * math.sin(a)
    # Turn and scale about the middle of the blade, then move.
    u0, v0 = (1.6 - X0) * PX - 0.5, (Y1 - 0.5) * PX - 0.5
    A = np.array([[c, -n, u0 - c * u0 + n * v0 + x * PX], [n, c, v0 - n * u0 - c * v0 - y * PX], [0, 0, 1]])
    return (np.vstack([M, [0, 0, 1]]) @ A)[:2]


def is_val(idx):
    return (idx * 2654435761 % 1000) < 30


def list_samples(root, split):
    out = []
    for f in sorted(Path(root).glob("*.json")):
        if (split == "val") == is_val(int(f.stem)):
            out.append(f)
    return out


# ----------------------------------------------------------------- reader data
class ReaderDataset(Dataset):
    """Canonical blade crops with perturbed rectification; target = amodal outline mask."""

    def __init__(self, files, jitter=0.05, train=True, length=None, two_face=False, ortho=False, degrade=0.0, wide=0.0,
                 blow=0.0, bands=0.0, recut=0.0):
        self.files = files
        self.recut = recut  # probability of recut() on a training crop
        self.blow, self.bands = blow, bands  # probabilities of overexpose() and edge_bands() on a training crop
        self.wide = wide  # probability of wide_affine() on a training crop
        self.degrade = degrade  # probability of degrade() on a training crop
        self.jitter = jitter
        self.train = train
        self.length = length
        self.two_face = two_face  # second target channel: the far (hidden) face outline
        self.ortho = ortho  # straight crops, as the pipeline reads them (crop_affine ortho=True)

    def __len__(self):
        return self.length or len(self.files)

    def __getitem__(self, i):
        rng = random.Random() if self.train else random.Random(i)
        f = rng.choice(self.files) if self.train else self.files[i % len(self.files)]
        lab = json.loads(f.read_text())
        while self.train and mislabelled(lab):
            f = rng.choice(self.files)
            lab = json.loads(f.read_text())
        img = cv2.imread(str(f.with_suffix(".jpg")), cv2.IMREAD_COLOR)
        lm = label_landmarks(lab)
        sh, sb, bt = lm[0].copy(), lm[1].copy(), lm[2].copy()
        bh_px = np.linalg.norm(sh - sb)
        j = self.jitter * (rng.random() ** 0.5) * bh_px
        r = np.random.default_rng(rng.randint(0, 2**31))
        sh += r.normal(0, j, 2)
        sb += r.normal(0, j, 2)
        bt += r.normal(0, j * 3, 2)
        M0 = M = crop_affine(sb, sh, bt, ortho=self.ortho)
        if self.train and rng.random() < self.wide:
            M = wide_affine(M, rng)
        crop = warp_crop(img, M)
        masks = [face_mask(lab, M)] + ([face_mask(lab, M, far=True)] if self.two_face else [])
        if self.train and rng.random() < self.recut:
            crop, masks = recut(crop, masks, rng, *shoulder_in(M0, M))
        mask = masks[0]
        if self.train:
            if rng.random() < self.bands:
                crop = edge_bands(crop, mask, rng)
            if rng.random() < self.blow:
                crop = overexpose(crop, rng)
            if rng.random() < self.degrade:
                crop = degrade(crop, rng)
            crop = photometric(crop, rng)
        if self.two_face:
            return to_tensor(crop), torch.from_numpy(np.stack(masks))
        return to_tensor(crop), torch.from_numpy(mask)[None]


# ----------------------------------------------------------------- locator data
LOC_SIZE = 512
LOC_STRIDE = 4
MAX_OTHERS = 5


def letterbox_affine(w, h, rng=None, size=LOC_SIZE):
    """2x3 affine mapping image px -> network input px, with optional random augmentation."""
    s = size / max(w, h)
    ang = 0.0
    tx = ty = 0.0
    if rng is not None:
        s *= rng.uniform(0.5, 1.25)
        ang = rng.choice([0, 90, 180, 270]) + rng.uniform(-15, 15)
        tx, ty = rng.uniform(-0.15, 0.15) * size, rng.uniform(-0.15, 0.15) * size
    R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, s)
    R[:, 2] += np.array([size / 2 - w / 2, size / 2 - h / 2]) + [tx, ty]
    return R


def letterbox_image(img, A, size=LOC_SIZE):
    """Apply a letterbox affine, area-downsampling first so large photos do not alias."""
    s = np.sqrt(abs(np.linalg.det(A[:, :2])))
    if s < 0.8:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        A = A.copy()
        A[:, :2] = A[:, :2] / s
    return cv2.warpAffine(img, A, (size, size), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))


def tight_crop(img, lm, rng, close=False):
    """Random sub-image that keeps the blade landmarks but may cut off the bow or most of the
    background: close-ups, screenshots and narrow frames from real photos. `close` keeps little else,
    for photos with further keys nobody marked."""
    h, w = img.shape[:2]
    bh = float(np.linalg.norm(lm[0] - lm[1]))
    lo, hi = lm.min(0), lm.max(0)
    ext = []
    for _ in range(4):
        ext.append(bh * rng.uniform(0.35, 1.5) if close else 1e9 if rng.random() < 0.3 else bh * rng.uniform(0.35, 4.0))
    x0 = int(max(0, lo[0] - ext[0])); x1 = int(min(w, hi[0] + ext[1]))
    y0 = int(max(0, lo[1] - ext[2])); y1 = int(min(h, hi[1] + ext[3]))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return img, lm
    return img[y0:y1, x0:x1], lm - np.array([x0, y0], np.float64)


def occlude_bow(img, lm, rng):
    """Cover the bow side up to just behind the shoulder (paper, card, sleeve or thumb hiding the bow)."""
    sh, sb, bt = lm[0], lm[1], lm[2]
    d = bt - sb
    dn = float(np.linalg.norm(d))
    bh = float(np.linalg.norm(sh - sb))
    if dn < 8 or bh < 4:
        return img
    d = d / dn
    n = np.array([-d[1], d[0]])
    # Slightly angled occluder edge just behind the shoulder so the shoulder step itself stays visible.
    ang = rng.uniform(-0.22, 0.22)
    ca, sa = math.cos(ang), math.sin(ang)
    n2 = np.array([ca * n[0] - sa * n[1], sa * n[0] + ca * n[1]])
    d2 = np.array([ca * d[0] - sa * d[1], sa * d[0] + ca * d[1]])
    p0 = 0.5 * (sh + sb) - d * (bh * rng.uniform(0.05, 0.35))
    L = max(img.shape[0], img.shape[1]) * 2.0
    poly = np.array([p0 - n2 * L, p0 + n2 * L, p0 + n2 * L - d2 * L, p0 - n2 * L - d2 * L], np.int32)
    out = img.copy()
    if rng.random() < 0.5:
        v = rng.randint(180, 250)  # white/light paper or card
        col = (v + rng.randint(-8, 8), v + rng.randint(-8, 8), v + rng.randint(-8, 8))
    else:
        col = (rng.randint(20, 220), rng.randint(20, 220), rng.randint(20, 220))
    col = tuple(int(np.clip(c, 0, 255)) for c in col)
    cv2.fillPoly(out, [poly], col)
    return out


class LocatorDataset(Dataset):
    def __init__(self, files, train=True, length=None, crop_p=0.0, degrade=0.0):
        self.files = files
        self.degrade = degrade  # probability of degrade() on a training photo
        self.train = train
        self.length = length
        self.crop_p = crop_p  # probability of a tight_crop augmentation

    def __len__(self):
        return self.length or len(self.files)

    def __getitem__(self, i):
        rng = random.Random() if self.train else random.Random(i)
        f = rng.choice(self.files) if self.train else self.files[i % len(self.files)]
        lab = json.loads(f.read_text())
        while self.train and mislabelled(lab):
            f = rng.choice(self.files)
            lab = json.loads(f.read_text())
        img = cv2.imread(str(f.with_suffix(".jpg")), cv2.IMREAD_COLOR)
        lm = label_landmarks(lab)
        # Other marked keys in the photo travel along as further points, so that they are not taught as background.
        others = lab.get("others", [])[:MAX_OTHERS]
        close = self.train and lab.get("n_keys", 1) > 1 + len(others)
        if self.train and (close or rng.random() < self.crop_p):
            lm0 = lm
            img, lm = tight_crop(img, lm, rng, close)
            others = [np.asarray(o) + (lm - lm0)[0] for o in others]
        if self.train and self.crop_p > 0 and rng.random() < 0.15:
            img = occlude_bow(img, lm, rng)
        if self.train and rng.random() < self.degrade:  # long side 200 to 800 px before processing
            img = degrade(img, rng, f=min(1.0, rng.uniform(200, 800) / max(img.shape[:2])))
        h, w = img.shape[:2]
        A = letterbox_affine(w, h, rng if self.train else None)
        x = letterbox_image(img, A)
        if self.train:
            x = photometric(x, rng, strong=False)
        put = lambda p: ((np.asarray(p, np.float64) @ A[:, :2].T + A[:, 2]) / LOC_STRIDE).astype(np.float32)
        if not self.train:
            return to_tensor(x), torch.from_numpy(put(lm))
        rest = np.full((MAX_OTHERS, 4, 2), -999, np.float32)
        for k, o in enumerate(others):
            rest[k] = put(o)
        return to_tensor(x), torch.from_numpy(put(lm)), torch.from_numpy(rest)


def heatmaps(points, size, sigma=1.5):
    """points: (B, K, 2) in heatmap px -> (B, K, size, size) gaussians."""
    B, K, _ = points.shape
    ys = torch.arange(size, device=points.device).view(1, 1, size, 1).float()
    xs = torch.arange(size, device=points.device).view(1, 1, 1, size).float()
    px = points[..., 0].view(B, K, 1, 1)
    py = points[..., 1].view(B, K, 1, 1)
    return torch.exp(-((xs - px) ** 2 + (ys - py) ** 2) / (2 * sigma ** 2))


class RealOutlines(Dataset):
    """Real photos with known outlines (KeyNet fits, hand-marked openly licensed photos), cropped afresh each time.

    NAME.npz beside NAME.png holds `M` (canonical crop of the PNG) and, on the canvas CANVAS at PX px per blade
    height, the masks `near` and `far` with their loss weights `near_w` and `far_w` (0 where nothing is known)."""

    CANVAS = (-1.5, 2.1, 1260, 540)  # left x and top y (blade heights), width and height (px)

    def __init__(self, roots, length, two_face=False, degrade=0.0, wide=0.5, blow=0.0, recut=0.0):
        self.items = [f for r in roots for f in sorted(Path(r).glob("*.npz"))]
        self.recut = recut
        self.length = length
        self.faces = ("near", "far") if two_face else ("near",)
        self.degrade = degrade
        self.wide = wide
        self.blow = blow

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random()
        f = rng.choice(self.items)
        d = np.load(f)
        img = cv2.imread(str(f.with_suffix(".png")), cv2.IMREAD_COLOR)
        M = d["M"].astype(np.float64)
        M2 = wide_affine(M, rng, 1.0 if rng.random() < self.wide else 0.2)
        crop = warp_crop(img, M2, target=rng.choice((0.55, 1.2)))
        cx, cy = self.CANVAS[:2]
        T = np.array([[1, 0, (cx - X0) * PX], [0, 1, (Y1 - cy) * PX], [0, 0, 1]])  # canvas px to crop px of M
        A = (np.linalg.inv(np.vstack([M, [0, 0, 1]]) @ T) @ np.vstack([M2, [0, 0, 1]]))[:2]

        def warp(key, mode):
            return cv2.warpAffine(d[key], A, (CW, CH), flags=mode | cv2.WARP_INVERSE_MAP, borderValue=0).astype(np.float32) / 255

        masks = [warp(k, cv2.INTER_LINEAR) for k in self.faces]
        if rng.random() < self.recut:
            crop, masks = recut(crop, masks, rng, *shoulder_in(M, M2))
        if rng.random() < self.blow:
            crop = overexpose(crop, rng)
        if rng.random() < self.degrade:
            crop = degrade(crop, rng)
        crop = photometric(crop, rng)
        mask = np.stack(masks)
        weight = np.stack([warp(k + "_w", cv2.INTER_NEAREST) for k in self.faces])
        return to_tensor(crop), torch.from_numpy(mask), torch.from_numpy(weight)
