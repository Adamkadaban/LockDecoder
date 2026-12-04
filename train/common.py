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
    """Image-pixel landmarks from a render label (key-frame mm landmarks through H_vis)."""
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
    img_pts = apply_h(H_vis, outline_mm)
    Minv = invert_affine(M)
    crop_pts = img_pts @ Minv[:, :2].T + Minv[:, 2]
    mask = np.zeros((size[1], size[0]), np.uint8)
    shift = 4
    pts = np.round(crop_pts * (1 << shift)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA, shift=shift)
    return mask.astype(np.float32) / 255.0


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


MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def to_tensor(img_bgr):
    rgb = img_bgr[..., ::-1].astype(np.float32)
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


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

    def __init__(self, files, jitter=0.05, train=True, length=None, two_face=False, ortho=False, degrade=0.0):
        self.files = files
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
        img = cv2.imread(str(f.with_suffix(".jpg")), cv2.IMREAD_COLOR)
        lm = label_landmarks(lab)
        sh, sb, bt = lm[0].copy(), lm[1].copy(), lm[2].copy()
        bh_px = np.linalg.norm(sh - sb)
        j = self.jitter * (rng.random() ** 0.5) * bh_px
        r = np.random.default_rng(rng.randint(0, 2**31))
        sh += r.normal(0, j, 2)
        sb += r.normal(0, j, 2)
        bt += r.normal(0, j * 3, 2)
        M = crop_affine(sb, sh, bt, ortho=self.ortho)
        crop = warp_crop(img, M)
        mask = outline_mask(lab["outline"], lab["H_vis"], M)
        if self.train:
            if rng.random() < self.degrade:
                crop = degrade(crop, rng)
            crop = photometric(crop, rng)
        if self.two_face:
            far = outline_mask(lab["outline"], lab["H_hid"], M)
            return to_tensor(crop), torch.from_numpy(np.stack([mask, far]))
        return to_tensor(crop), torch.from_numpy(mask)[None]


# ----------------------------------------------------------------- locator data
LOC_SIZE = 512
LOC_STRIDE = 4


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


def tight_crop(img, lm, rng):
    """Random sub-image that keeps the blade landmarks but may cut off the bow or most of the
    background: close-ups, screenshots and narrow frames from real photos."""
    h, w = img.shape[:2]
    bh = float(np.linalg.norm(lm[0] - lm[1]))
    lo, hi = lm.min(0), lm.max(0)
    ext = []
    for _ in range(4):
        ext.append(1e9 if rng.random() < 0.3 else bh * rng.uniform(0.35, 4.0))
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
        img = cv2.imread(str(f.with_suffix(".jpg")), cv2.IMREAD_COLOR)
        lm = label_landmarks(lab)
        if self.train and rng.random() < self.crop_p:
            img, lm = tight_crop(img, lm, rng)
        if self.train and self.crop_p > 0 and rng.random() < 0.15:
            img = occlude_bow(img, lm, rng)
        if self.train and rng.random() < self.degrade:  # long side 200 to 800 px before processing
            img = degrade(img, rng, f=min(1.0, rng.uniform(200, 800) / max(img.shape[:2])))
        h, w = img.shape[:2]
        A = letterbox_affine(w, h, rng if self.train else None)
        x = letterbox_image(img, A)
        if self.train:
            x = photometric(x, rng, strong=False)
        lm = lm @ A[:, :2].T + A[:, 2]
        return to_tensor(x), torch.from_numpy((lm / LOC_STRIDE).astype(np.float32))


def heatmaps(points, size, sigma=1.5):
    """points: (B, K, 2) in heatmap px -> (B, K, size, size) gaussians."""
    B, K, _ = points.shape
    ys = torch.arange(size, device=points.device).view(1, 1, size, 1).float()
    xs = torch.arange(size, device=points.device).view(1, 1, 1, size).float()
    px = points[..., 0].view(B, K, 1, 1)
    py = points[..., 1].view(B, K, 1, 1)
    return torch.exp(-((xs - px) ** 2 + (ys - py) ** 2) / (2 * sigma ** 2))


class RealPseudoDataset(Dataset):
    """KeyNet crops with spec-fitted outline masks and per-pixel loss weights (0 = ignore)."""

    def __init__(self, root, length, two_face=False, degrade=0.0):
        self.items = sorted(Path(root).glob("*_crop.png"))
        self.degrade = degrade
        self.length = length
        self.two_face = two_face  # far-face channel unlabelled for real crops (weight 0)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random()
        f = rng.choice(self.items)
        crop = cv2.imread(str(f))
        d = np.load(str(f).replace("_crop.png", ".npz"))
        mask, weight = d["mask"], d["weight"]
        # Small similarity jitter so the reader does not rely on exact rectification.
        ang = rng.uniform(-2.5, 2.5)
        sc = rng.uniform(0.93, 1.07)
        A = cv2.getRotationMatrix2D((CW / 2 + rng.uniform(-40, 40), CH / 2), ang, sc)
        A[:, 2] += [rng.uniform(-20, 20), rng.uniform(-10, 10)]
        crop = cv2.warpAffine(crop, A, (CW, CH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, A, (CW, CH), flags=cv2.INTER_LINEAR, borderValue=0)
        weight = cv2.warpAffine(weight, A, (CW, CH), flags=cv2.INTER_NEAREST, borderValue=0)
        if rng.random() < self.degrade:
            crop = degrade(crop, rng)
        crop = photometric(crop, rng)
        if self.two_face:
            return (to_tensor(crop), torch.from_numpy(np.stack([mask, np.zeros_like(mask)])),
                    torch.from_numpy(np.stack([weight, np.zeros_like(weight)])))
        return to_tensor(crop), torch.from_numpy(mask)[None], torch.from_numpy(weight)[None]
