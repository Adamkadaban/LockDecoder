"""End-to-end inference: photo -> landmarks -> rectified blade -> outline mask -> decoded bitting."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import letterbox_image, CH, CW, LOC_SIZE, LOC_STRIDE, PX, X0, Y1, crop_affine, letterbox_affine, to_tensor, warp_crop  # noqa
from decode import blade_frame, decode, tilt_from_faces, XS  # noqa
from keyprofile import edges  # noqa
from models import Locator, UNet, load_locator, load_reader  # noqa
from train_locator import decode_heatmaps  # noqa

ROOT = Path(__file__).resolve().parent.parent
# The shipped pair (docs/TRAINING.md); override with LD_LOCATOR / LD_READER.
DEFAULT_LOCATOR = os.environ.get("LD_LOCATOR", str(ROOT / "runs/locator_v8/last.pt"))
DEFAULT_HEAD = Path(os.environ.get("LD_HEAD", str(ROOT / "runs/head_v1/last.pt")))  # key type hints; optional
DEFAULT_READER = os.environ.get("LD_READER", str(ROOT / "runs/reader_s5/last.pt"))
# Crop sampling scales (source px per crop px) for the final read. A single 0.55 (about 99 source px
# per blade height) reads sharp real photos more reliably than full resolution, and matched or beat it
# on renders; several values re-enable the old test-time multi-scale choice.
SCALES = tuple(float(x) for x in os.environ.get("LD_SCALES", "0.55").split(","))
# Test-time sub-pixel shifts, averaged: LD_TTA=1 on every read, LD_TTA=final on the final read only
# (the one the decoder measures; the earlier reads only re-centre the crop).
TTA_SHIFTS = ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5))
TTA = TTA_SHIFTS if os.environ.get("LD_TTA") == "1" else None
TTA_FINAL = TTA_SHIFTS if os.environ.get("LD_TTA") in ("1", "final") else None
CACHE_ONLY = os.environ.get("LD_CACHE_ONLY") == "1"  # skip decoding (caching edges for offline decoder runs)
USE_TILT = os.environ.get("LD_TILT", "1") == "1"  # use the far-face outline (two-face reader) to correct long-axis tilt
ORTHO = os.environ.get("LD_ORTHO", "1") == "1"  # unsheared crops (common.crop_affine)
ITERS = int(os.environ.get("LD_ITERS", "2"))  # straightening passes (a reader run each) before the final read
MIN_LANDMARK_SCORE = 0.52  # locator peak score below this: no key blade in the photo


def crop_to_img(M, u, v):
    return M[:, 0] * u + M[:, 1] * v + M[:, 2]


def bh_to_crop(x, y):
    return (x - X0) * PX - 0.5, (Y1 - y) * PX - 0.5


class Pipeline:
    def __init__(self, locator_ckpt=None, reader_ckpt=None, device="cuda",
                 locator_encoder="convnext_tiny.fb_in22k", reader_encoder="convnext_tiny.fb_in22k"):
        self.device = device
        if locator_ckpt and "atto" in str(locator_ckpt):
            locator_encoder = "convnext_atto.d2_in1k"
        if reader_ckpt and "atto" in str(reader_ckpt):
            reader_encoder = "convnext_atto.d2_in1k"
        self.loc = load_locator(locator_ckpt or DEFAULT_LOCATOR, device).to(device).eval()
        # Encoder and decoder width come from the checkpoint's config.json when it has one (students).
        self.reader = load_reader(reader_ckpt or DEFAULT_READER, device).to(device).eval()
        self.two_face = self.reader.head.out_channels == 2  # second channel: far-face outline (tilt)
        self.far = None  # far-face probability of the last read
        self.head = None
        if DEFAULT_HEAD.exists():
            import head
            self.head = head.model(DEFAULT_HEAD).to(device).eval()

    @torch.no_grad()
    def _locate_once(self, img):
        h, w = img.shape[:2]
        A = letterbox_affine(w, h)
        x = letterbox_image(img, A)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hm = self.loc(to_tensor(x)[None].to(self.device)).float()
        pts, score = decode_heatmaps(hm)
        pts = pts[0].cpu().numpy() * LOC_STRIDE
        Ainv = cv2.invertAffineTransform(A)
        img_pts = pts @ Ainv[:, :2].T + Ainv[:, 2]
        return img_pts, score[0].cpu().numpy()

    @torch.no_grad()
    def locate(self, img):
        lm, score = self._locate_once(img)
        h, w = img.shape[:2]
        s = LOC_SIZE / max(h, w)
        span = max(float(np.linalg.norm(lm[0] - lm[2])), float(np.linalg.norm(lm[1] - lm[3])))
        if float(score.max()) >= 0.35 and (float(min(score[:3])) < 0.75 or span * s < 180.0):
            good = lm[score >= 0.35]
            cx, cy = float(good[:, 0].mean()), float(good[:, 1].mean())
            half = int(max(1.4 * max(span, float(np.linalg.norm(lm[0] - lm[3]))), 0.25 * min(h, w)))
            x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
            x1, y1 = min(w, int(cx + half)), min(h, int(cy + half))
            if (x1 - x0 >= 64 and y1 - y0 >= 64) and ((x1 - x0) < 0.85 * w or (y1 - y0) < 0.85 * h):
                lm2, score2 = self._locate_once(img[y0:y1, x0:x1])
                if float(min(score2[:3])) > float(min(score[:3])):
                    return lm2 + np.array([x0, y0], np.float64), score2
        return lm, score

    @torch.no_grad()
    def read(self, img, M, target=1.0, tta=None):
        tta = TTA if tta is None else tta
        if tta:
            # Average outlines over sub-pixel crop shifts (shift the sampling, then undo it); both
            # faces of a two-face reader are averaged.
            probs = []
            for du, dv in tta:
                Ms = M.copy()
                Ms[:, 2] += M[:, 0] * du + M[:, 1] * dv
                crop = warp_crop(img, Ms, target=target)
                back = np.float32([[1, 0, du], [0, 1, dv]])
                probs.append(np.stack([cv2.warpAffine(c, back, (CW, CH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                                       for c in self._infer(crop)]))
            crop = warp_crop(img, M, target=target)
            p = np.mean(probs, 0)
            self.far = p[1] if self.two_face else None
            return crop, p[0]
        crop = warp_crop(img, M, target=target)
        p = self._infer(crop)
        self.far = p[1] if self.two_face else None
        return crop, p[0]

    def _infer(self, crop):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.sigmoid(self.reader(to_tensor(crop)[None].to(self.device)).float())[0].cpu().numpy()

    def far_offset(self, top, bot):
        """Far-face offset (bh) from the last read, or None (one-face reader / not measurable)."""
        if self.far is None or not USE_TILT:
            return None
        ft, fb = edges(self.far)
        _, off = tilt_from_faces(top, bot, ft, fb)
        return off

    def refine(self, M, prob):
        """New crop affine from the predicted mask: back line, shoulder and uncut height."""
        top, bot = edges(prob)
        fr = blade_frame(top, bot)
        if fr is None:
            return None
        _, xsh, (a, b), H0 = fr
        d = np.array([1.0, a]) / np.hypot(1.0, a)    # back direction (bh units, crop frame)
        n = np.array([-d[1], d[0]])                  # normal pointing up
        sb = np.array([xsh, a * xsh + b])
        sh = sb + H0 * n
        bt = sb + 2.5 * d
        pts = [crop_to_img(M, *bh_to_crop(*p)) for p in (sb, sh, bt)]
        return crop_affine(*pts, ortho=ORTHO)

    def run(self, img, iters=None, family=None):
        iters = ITERS if iters is None else iters
        lm, score = self.locate(img)
        if min(score[:3]) < MIN_LANDMARK_SCORE:
            M = crop_affine(lm[1], lm[0], lm[2])
            empty = np.full(CW, np.nan)
            return dict(landmarks=lm, scores=score, M=M, crop=np.zeros((CH, CW, 3), np.uint8),
                        prob=np.zeros((CH, CW), np.float32), top=empty, bot=empty, results=[], target=None)
        sh, sb, bt = lm[0], lm[1], lm[2]
        M = crop_affine(sb, sh, bt, ortho=ORTHO)
        crop, prob = self.read(img, M)
        for _ in range(iters):
            M2 = self.refine(M, prob)
            if M2 is None:
                break
            M = M2
            crop, prob = self.read(img, M)
        # Final read at each scale in SCALES (by default one); with several, the scale whose fast decode
        # fits best is kept and the exact search runs once on it.
        head = None
        if self.head is not None:
            from head import head_crop, probs
            head = probs(self.head, [head_crop(img, M)], self.device)[0]
        best = None
        src_scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
        for target in SCALES:
            if target != SCALES[0] and src_scale < target * 1.1:
                continue
            if target != 1.0 or TTA_FINAL != TTA:
                crop, prob = self.read(img, M, target, tta=TTA_FINAL or ())
            top, bot = edges(prob)
            off = self.far_offset(top, bot)
            far = None if self.far is None else edges(self.far)
            ppb = 180.0 * min(src_scale, target)  # effective source px per blade height
            if CACHE_ONLY and len(SCALES) == 1:
                return dict(landmarks=lm, scores=score, M=M, crop=crop, prob=prob, top=top, bot=bot, results=[],
                            target=target, px_per_bh=ppb, far_offset=off, far=far, head=head)
            res = decode(top, bot, fixed=family, joint=False, px_per_bh=ppb, far_offset=off)
            cand = dict(landmarks=lm, scores=score, M=M, crop=crop, prob=prob, top=top, bot=bot, results=res,
                        target=target, px_per_bh=ppb, far_offset=off, far=far, head=head)
            if best is None or (res and (not best["results"] or res[0]["score"] < best["results"][0]["score"])):
                best = cand
        if best["results"]:
            best["results"] = decode(best["top"], best["bot"], fixed=family, joint=True, px_per_bh=best["px_per_bh"],
                                     far_offset=best["far_offset"], head=head)
        return best


def draw_result(out, path):
    crop = out["crop"].copy()
    prob = out["prob"]
    edge = cv2.Canny((prob * 255).astype(np.uint8), 60, 160) > 0
    crop[edge] = (0, 255, 0)
    if out["results"]:
        r = out["results"][0]
        for x, m in zip(r["stations"], r["measured"]):
            u, v = bh_to_crop(x, m)
            cv2.circle(crop, (int(u), int(v)), 4, (0, 0, 255), -1)
        cv2.putText(crop, f"{r['family']} {''.join(map(str, r['codes']))} err={r['err']:.3f}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(path), crop)
