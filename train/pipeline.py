"""End-to-end inference: photo -> landmarks -> rectified blade -> outline -> ruler -> decoded bitting.

The networks: the locator finds the blade, the reader traces it, the ruler (calib.py) says where everything in the crop
sits on the key, and a small one names its type from the looks of its head and its blade (keytype.py). decode.py turns the traced edge into a code."""
import itertools
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import keytype  # noqa
from common import letterbox_image, CH, CW, LOC_SIZE, LOC_STRIDE, PX, X0, Y1, crop_affine, letterbox_affine, to_tensor, warp_crop  # noqa
from decode import FAMILIES, XS, blade_frame, blurred, decode, in_crop, probability, tilt_from_faces, tip_x  # noqa
from keyprofile import blur, edges  # noqa
from models import Locator, UNet, load_locator, load_reader  # noqa

ROOT = Path(__file__).resolve().parent.parent
TIP_STOP = {f.id: f.stop == "tip" for f in FAMILIES}
# The shipped pair (docs/TRAINING.md); override with LD_LOCATOR / LD_READER.
DEFAULT_LOCATOR = os.environ.get("LD_LOCATOR", str(ROOT / "runs/locator_v8/last.pt"))
DEFAULT_KEYTYPE = os.environ.get("LD_KEYTYPE", str(ROOT / "runs/keytype_v2/last.pt"))
DEFAULT_READER = os.environ.get("LD_READER", str(ROOT / "runs/reader_s6/last.pt"))
DEFAULT_RULER = Path(os.environ.get("LD_RULER", str(ROOT / "runs/ruler_v2/last.pt")))
# Source px per crop px of the final read. 0.55 (about 99 source px per blade height) reads sharp real photos more
# reliably than full resolution, and matched or beat it on renders.
TARGET = 0.55
# Test-time sub-pixel shifts, averaged: LD_TTA=1 on every read, LD_TTA=final on the final read only
# (the one the decoder measures; the earlier reads only re-centre the crop).
TTA_SHIFTS = ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5))
TTA = TTA_SHIFTS if os.environ.get("LD_TTA") == "1" else None
TTA_FINAL = TTA_SHIFTS if os.environ.get("LD_TTA") in ("1", "final") else None
USE_TILT = os.environ.get("LD_TILT", "1") == "1"  # use the far-face outline (two-face reader) to correct long-axis tilt
ORTHO = os.environ.get("LD_ORTHO", "1") == "1"  # unsheared crops (common.crop_affine)
ITERS = int(os.environ.get("LD_ITERS", "2"))  # straightening passes (a reader run each) before the final read
# Long blades whose cuts are placed from the tip (BEST) get a second crop with the tip at x = TAIL_TIP, once the tip of
# the first one lies past TAIL_MIN (blade heights).
TAIL_TIP, TAIL_MIN = 3.8, 3.6
# A reading that puts the key's size or shoulder this far from where the crop put them (log scale, blade heights) is
# taken again from a crop placed by it: the networks do best on keys that fill the crop the way they do in training.
AGAIN_SIZE, AGAIN_SHOULDER = 0.09, 0.16
MIN_LANDMARK_SCORE = 0.52  # locator peak score below this: no key blade in the photo
# A reading less likely than DOUBT may come from the wrong place: overlapping keys, a padlock's shackle, a box's edge. Up to
# OTHERS other places that look like a blade are then read as well, and the one that scores best is taken if it leads by
# OTHER_LEAD (a log-probability). A place scores what its reading does, less OTHER_BLUR for every unit its edge is blurred (what
# is no key has no sharp edge), plus OTHER_LIKE times its view_quality.
# How well its code fits (without what the looks and the type say) counts for OTHER_FIT more than between types.
DOUBT, OTHERS, OTHER_LEAD, OTHER_BLUR, OTHER_LIKE, OTHER_FIT = 0.6, 4, 3.0, 2.0, 6.0, 0.53
OTHER_QUALITY = 0.2  # view_quality of a place worth reading


# Landmarks. Each of the four heatmaps may peak in several places, on another key or on anything with a similar corner,
# and the highest peaks need not belong together. The combination that looks most like a blade is taken instead.
PEAKS, PEAK_MIN = 5, 0.12
# Combinations no camera makes of a blade, or weak peaks: look again at parts of the photo, upright and turned.
VIEW_SCORE = 0.6
VIEW_PARTS = (0.6, 0.4)  # sides of the parts, relative to the photo's long side
VIEW_MAX = 1800          # long side the photo is reduced to for this (px)


def heat_peaks(p, n=PEAKS, low=PEAK_MIN):
    """Up to n separate maxima of one probability map, best first: (score, x, y), sub-pixel, in heatmap pixels."""
    top = cv2.dilate(p, np.ones((9, 9), np.uint8))
    ys, xs = np.nonzero((p >= top - 1e-7) & (p > low))
    order = np.argsort(-p[ys, xs], kind="stable")[:n]
    at = list(zip(ys[order], xs[order])) or [np.unravel_index(int(p.argmax()), p.shape)]
    out = []
    for y, x in at:
        y0, x0 = max(y - 2, 0), max(x - 2, 0)
        w = p[y0:y + 3, x0:x + 3]
        gy, gx = np.mgrid[y0:y0 + w.shape[0], x0:x0 + w.shape[1]]
        t = w.sum() + 1e-9
        out.append((float(p[y, x]), float((w * gx).sum() / t), float((w * gy).sum() / t)))
    return out


def blade_shape(lm):
    """Shape of the landmarks: cosine of the angle at the shoulder, blade length over height, and the tip along the
    blade (in lengths) and above its back (in heights)."""
    sh, sb, bt, tip = (np.asarray(v, float) for v in lm)
    a, d = sh - sb, bt - sb
    A, L = np.linalg.norm(a) + 1e-9, np.linalg.norm(d) + 1e-9
    u = d / L
    n = np.array([-u[1], u[0]])
    side = 1.0 if a @ n >= 0 else -1.0
    return a @ d / (A * L), L / A, (tip - sb) @ u / L, (tip - sb) @ n * side / A


def oddness(lm):
    """How unlike a blade the landmarks are (a negative log-likelihood), 0 for the usual range of real photos."""
    c, r, x, y = blade_shape(lm)

    def out(v, a, b, s):
        return (max(a - v, v - b, 0) / s) ** 2 / 2
    return (out(c, -0.45, 0.45, 0.12) + out(np.log(max(r, 1e-3)), np.log(1.9), np.log(5.6), 0.12)
            + out(x, 1.02, 1.35, 0.06) + out(y, -0.05, 0.8, 0.15))


def impossible(lm):
    c, r, x, y = blade_shape(lm)
    return abs(c) > 0.7 or not 1.5 < r < 6.2 or not 0.93 < x < 2.5 or not -0.6 < y < 1.3


def view_quality(lm, score):
    """Ranks what different views of a photo found."""
    c, r, _, _ = blade_shape(lm)
    return (float(min(score[:3])) - (1.0 if impossible(lm) else 0.0) - 0.25 * max(abs(c) - 0.35, 0)
            - 0.05 * max(2.0 - r, 0) - 0.05 * max(r - 4.6, 0))


def view_parts(w, h):
    """The whole photo, then overlapping parts of it: (x, y, width, height)."""
    out = [(0, 0, w, h)]
    for f in VIEW_PARTS:
        s = int(max(w, h) * f)
        xs, ys = ([int((n - s) * i / k) for i in range(k + 1)] if n > s and (k := int(np.ceil((n - s) / (0.5 * s)))) else [0] for n in (w, h))
        out += [(x, y, min(s, w), min(s, h)) for x in xs for y in ys]
    return out


def crop_to_img(M, u, v):
    return M[:, 0] * u + M[:, 1] * v + M[:, 2]


def bh_to_crop(x, y):
    return (x - X0) * PX - 0.5, (Y1 - y) * PX - 0.5


def inside(img, M, *curves):
    """The curves without the columns whose blade would lie beyond the photo: the crop mirrors the photo at its border, and
    the reader takes the mirror image for more key."""
    h, w = img.shape[:2]
    p = np.array([crop_to_img(M, *bh_to_crop(x, 0.45)) for x in XS])
    out = (p[:, 0] < -1) | (p[:, 1] < -1) | (p[:, 0] > w) | (p[:, 1] > h)
    return [np.where(out, np.nan, c) for c in curves]


def placed_by(M, top, bot, r):
    """The crop where reading r puts the key, or None if M is close enough."""
    shift, scale = r["view"]
    x, size = shift + scale * r["dx"], scale * r["sx"]
    if TIP_STOP[r["family"]] or (abs(np.log(size)) <= AGAIN_SIZE and abs(x) <= AGAIN_SHOULDER):
        return None
    a, b = blade_frame(top, bot)[2]
    d = np.array([1.0, a]) / np.hypot(1.0, a)
    n = np.array([-d[1], d[0]])
    sb = np.array([x, a * x + b])
    return crop_affine(*[crop_to_img(M, *bh_to_crop(*p)) for p in (sb, sb + size * n, sb + 2.5 * size * d)], ortho=True)


# What decode() is given of a read photo, and what a cache of read photos keeps (evaluate.py --out).
MEASURED = ("top", "bot", "px_per_bh", "far_offset", "blur", "looks", "ruler", "tail", "tail_ruler", "front")


def seen_from_front(M):
    """Whether a crop shows the key as it is: crops of the other side are mirrored, to have the tip on the right."""
    return bool(np.linalg.det(M[:, :2]) > 0)


def save_cache(path, out, truth, family):
    """One read photo, for decoding it again offline (cached)."""
    d = {k: out[k] for k in MEASURED if out.get(k) is not None and k not in ("tail", "front")}
    if out.get("tail") is not None:
        d["ttop"], d["tbot"] = out["tail"]
    for k in ("ruler", "tail_ruler"):
        if d.get(k) is not None:
            d[k] = np.stack(d[k])
    np.savez_compressed(path, truth=np.array(truth), family=family, M=out["M"], landmarks=out["landmarks"], scores=out["scores"], **d)


def cached(z):
    """decode()'s arguments from a cached photo."""
    d = {k: z[k] for k in MEASURED if k in z}
    for k in ("px_per_bh", "far_offset", "blur"):
        if k in d:
            d[k] = float(d[k])
    for k in ("ruler", "tail_ruler"):
        if k in d:
            d[k] = tuple(d[k].astype(float))
    if "ttop" in z:
        d["tail"] = (z["ttop"].astype(float), z["tbot"].astype(float))
    return dict(d, top=d["top"].astype(float), bot=d["bot"].astype(float), front=seen_from_front(z["M"]))


class Pipeline:
    def __init__(self, locator_ckpt=None, reader_ckpt=None, device="cuda", ruler_ckpt=None, keytype_ckpt=None):
        self.device = device
        self.loc = load_locator(locator_ckpt or DEFAULT_LOCATOR, device).to(device).eval()
        # Encoder and decoder width come from the checkpoint's config.json when it has one (students).
        self.reader = load_reader(reader_ckpt or DEFAULT_READER, device).to(device).eval()
        self.two_face = self.reader.head.out_channels == 2  # second channel: far-face outline (tilt)
        self.far = None  # far-face probability of the last read
        self.keytype = keytype.model(keytype_ckpt or DEFAULT_KEYTYPE).to(device).eval()
        self.ruler = None
        if Path(ruler_ckpt or DEFAULT_RULER).exists():
            import calib
            self.ruler = calib.load(ruler_ckpt or DEFAULT_RULER, device)

    @torch.no_grad()
    def _locate_once(self, img):
        """Landmarks (image px) and their scores, chosen together, and whether the highest peaks already agreed."""
        h, w = img.shape[:2]
        A = letterbox_affine(w, h)
        x = letterbox_image(img, A)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hm = torch.sigmoid(self.loc(to_tensor(x)[None].to(self.device)).float())[0].cpu().numpy()
        found = [heat_peaks(p) for p in hm]
        best = None
        for c in itertools.product(*found):
            pts = np.array([q[1:] for q in c])
            v = sum(np.log(q[0]) for q in c[:3]) + 0.5 * np.log(c[3][0]) - min(oddness(pts), 12.0)
            if best is None or v > best[0]:
                best = v, pts, np.array([q[0] for q in c])
        Ainv = cv2.invertAffineTransform(A)
        first = np.array([f[0][1:] for f in found])
        agreed = not impossible(first) and min(f[0][0] for f in found[:3]) >= VIEW_SCORE and min(best[2][:3]) >= VIEW_SCORE
        return (best[1] * LOC_STRIDE) @ Ainv[:, :2].T + Ainv[:, 2], best[2], agreed

    def _part(self, img, x0, y0, x1, y1):
        lm, score, _ = self._locate_once(img[y0:y1, x0:x1])
        return lm + np.array([x0, y0], np.float64), score

    def views(self, img):
        """[(quality, landmarks, scores)] found in views of the photo: whole and in parts, upright and turned."""
        k = min(1.0, VIEW_MAX / max(img.shape[:2]))
        g = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
        out = []
        for x, y, w, h in view_parts(g.shape[1], g.shape[0]):
            v = g[y:y + h, x:x + w]
            for turned in (False, True):
                lm, score, _ = self._locate_once(np.ascontiguousarray(np.rot90(v)) if turned else v)
                if turned:
                    lm = np.c_[w - 1 - lm[:, 1], lm[:, 0]]
                out.append((view_quality(lm, score), (lm + [x, y]) / k, score))
        return out

    def _search(self, img, views):
        """The best answer among views of the photo."""
        q, lm, score = max(views, key=lambda v: v[0])
        c, r = lm.mean(0), 1.5 * np.ptp(lm, axis=0).max()  # and a closer look at it
        h, w = img.shape[:2]
        x0, y0, x1, y1 = max(0, int(c[0] - r)), max(0, int(c[1] - r)), min(w, int(c[0] + r)), min(h, int(c[1] + r))
        if min(x1 - x0, y1 - y0) >= 64:
            lm2, score2 = self._part(img, x0, y0, x1, y1)
            if view_quality(lm2, score2) > q:
                return lm2, score2
        return lm, score

    def locate(self, img):
        """Landmarks and their scores, and what was found in views of the photo if it had to be searched."""
        lm, score, agreed = self._locate_once(img)
        if not agreed:
            views = self.views(img)
            return *self._search(img, views), views
        h, w = img.shape[:2]
        s = LOC_SIZE / max(h, w)
        span = max(float(np.linalg.norm(lm[0] - lm[2])), float(np.linalg.norm(lm[1] - lm[3])))
        if float(min(score[:3])) < 0.75 or span * s < 180.0:
            cx, cy = lm.mean(0)
            half = int(max(1.4 * max(span, float(np.linalg.norm(lm[0] - lm[3]))), 0.25 * min(h, w)))
            x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
            x1, y1 = min(w, int(cx + half)), min(h, int(cy + half))
            if (x1 - x0 >= 64 and y1 - y0 >= 64) and ((x1 - x0) < 0.85 * w or (y1 - y0) < 0.85 * h):
                lm2, score2 = self._part(img, x0, y0, x1, y1)
                if min(score2[:3]) > min(score[:3]) and oddness(lm2) <= oddness(lm) + 0.5:
                    return lm2, score2, None
        return lm, score, None

    @staticmethod
    def others(views, lm):
        """[(quality, landmarks)] of up to OTHERS more places that look like a blade, likeliest first."""
        out = [(0, lm)]
        for q, v, _ in sorted(views, key=lambda v: -v[0]):
            if q > OTHER_QUALITY and len(out) <= OTHERS and all(np.linalg.norm(v[:3] - w[:3], axis=1).max() > 0.2 * np.linalg.norm(w[0] - w[2]) for _, w in out):
                out.append((q, v))
        return out[1:]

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

    def tail_view(self, img, M, top, bot, target, wanted=False):
        """((top, bot), M) of a crop that ends just past the tip, for types whose cuts are placed from the tip: their
        blades are too long for one crop. Only when the blade nearly fills the first crop, or if wanted; else (None, None)."""
        fr = blade_frame(top, bot)
        tip = np.nan if fr is None else tip_x(fr[0])
        if np.isnan(tip) or (tip < TAIL_MIN and not wanted):
            return None, None
        far, edge = self.far, XS[-1] - 0.12
        moved = 0.0
        for _ in range(3):  # a blade that runs out is followed until its tip shows
            step = 1.0 if tip > edge else tip - TAIL_TIP
            if tip <= edge and abs(step) < 0.08:
                break
            a, b = fr[2]
            d = np.array([1.0, a]) / np.hypot(1.0, a)
            n = np.array([-d[1], d[0]])
            sb = np.array([step, a * step + b])
            M = crop_affine(*[crop_to_img(M, *bh_to_crop(*p)) for p in (sb, sb + n, sb + 2.5 * d)], ortho=ORTHO)
            top, bot = edges(self.read(img, M, target, tta=TTA_FINAL or ())[1])
            moved += step
            fr = blade_frame(top, bot)
            tip = np.nan if fr is None else tip_x(fr[0])
            if np.isnan(tip):
                moved = 0.0
                break
        self.far = far
        return ((top, bot), M) if moved else (None, None)

    def measure(self, img, M, family=None):
        """The final read of crop M: everything decode() takes (MEASURED), the crop and the outline."""
        crop, prob = self.read(img, M, TARGET, tta=TTA_FINAL or ())
        top, bot = inside(img, M, *edges(prob))
        out = dict(M=M, crop=crop, prob=prob, top=top, bot=bot, far_offset=self.far_offset(top, bot), far=None if self.far is None else edges(self.far),
                   px_per_bh=PX * min(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), TARGET), blur=blur(prob), ruler=None, front=seen_from_front(M))
        out["looks"] = keytype.probs(self.keytype, [keytype.key_views(img, M)], self.device)[0]
        if self.ruler is not None:
            import calib
            out["ruler"] = calib.measure(self.ruler, crop, top, bot, XS)
        out["tail"], out["tail_M"] = self.tail_view(img, M, top, bot, TARGET, wanted=TIP_STOP.get(family, False))
        out["tail_ruler"] = None
        if out["tail"] is not None and self.ruler is not None:
            out["tail_ruler"] = calib.measure(self.ruler, warp_crop(img, out["tail_M"], target=TARGET), *out["tail"], XS)
        return out

    def straighten(self, img, lm):
        """The crop for the final read of the blade at landmarks lm."""
        M = crop_affine(lm[1], lm[0], lm[2], ortho=ORTHO)
        for _ in range(ITERS):
            M2 = self.refine(M, self.read(img, M)[1])
            if M2 is None:
                break
            M = M2
        return M

    def _full(self, img, lm, family):
        """The reading of one place (steps), taken again if it puts the key somewhere else than the crop did."""
        out = self.measure(img, self.straighten(img, lm), family)
        out["results"] = yield out
        M = placed_by(out["M"], out["top"], out["bot"], out["results"][0]) if out["results"] else None
        if M is not None:
            again = self.measure(img, M, family)
            again["results"] = yield again
            if again["results"]:
                out = again
        return dict(out, landmarks=lm)

    def steps(self, img, family=None):
        """run() as a generator that yields what decode() is to be given and wants its readings back, for evaluate.py to
        decode many photos at once."""
        lm, score, views = self.locate(img)
        if min(score[:3]) < MIN_LANDMARK_SCORE:
            empty = np.full(CW, np.nan)
            return dict(landmarks=lm, scores=score, M=crop_affine(lm[1], lm[0], lm[2], ortho=ORTHO), crop=np.zeros((CH, CW, 3), np.uint8),
                        prob=np.zeros((CH, CW), np.float32), top=empty, bot=empty, results=[])
        out = yield from self._full(img, lm, family)
        if probability(out["results"]) < DOUBT:
            def worth(o, quality):
                if not o["results"]:
                    return -np.inf
                r = o["results"][0]
                return r["util"] + OTHER_FIT * r["fit"] - OTHER_BLUR * max(blurred(o["blur"]), 0) + OTHER_LIKE * quality
            best = worth(out, view_quality(lm, score)) + OTHER_LEAD
            for quality, place in self.others(views or self.views(img), lm):
                other = yield from self._full(img, place, family)
                if worth(other, quality) > best:
                    out, best = other, worth(other, quality)
        return dict(out, scores=score)

    def run(self, img, family=None):
        """Read a photo; `family` fixes the key type."""
        steps, results = self.steps(img, family), None
        while True:
            try:
                results = self.decode(steps.send(results), family)
            except StopIteration as end:
                return end.value

    @staticmethod
    def decode(out, family=None):
        return decode(**{k: out[k] for k in MEASURED}, fixed=family)


def draw_result(out, path):
    crop = out["crop"].copy()
    prob = out["prob"]
    edge = cv2.Canny((prob * 255).astype(np.uint8), 60, 160) > 0
    crop[edge] = (0, 255, 0)
    if out["results"]:
        r = out["results"][0]
        line = blade_frame(out["top"], out["bot"])[2]
        for x, m in zip(r["stations"], r["measured"]):
            u, v = bh_to_crop(*in_crop(r, line, x, r["beta"] + r["gamma"] * m))
            cv2.circle(crop, (int(u), int(v)), 4, (0, 0, 255), -1)
        cv2.putText(crop, f"{r['family']} {''.join(map(str, r['codes']))} err={r['err']:.3f}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(path), crop)
