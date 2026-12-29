"""Train the coarse landmark locator (whole photo -> shoulder/back/tip heatmaps)."""
import argparse
import json
import random
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import LOC_SIZE, LOC_STRIDE, LocatorDataset, degrade, heatmaps, letterbox_affine, letterbox_image, list_samples, photometric, to_tensor
from models import Locator, load_locator

ROOT = Path(__file__).resolve().parent.parent
HM = LOC_SIZE // LOC_STRIDE


class Photos(Dataset):
    """Real photos without labels for the teacher to mark, and parts of them, turned and degraded as the renders are."""

    def __init__(self, dirs, length, worse):
        self.files = [f for d in dirs for q in ("*.jpg", "*.png") for f in sorted(Path(d).rglob(q))]
        self.length = length
        self.worse = worse

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random()
        img = None
        while img is None:
            img = cv2.imread(str(rng.choice(self.files)), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        if rng.random() < 0.6:
            f = rng.uniform(0.35, 0.95)
            cw, ch = max(64, int(w * f)), max(64, int(h * f))
            x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
            img = img[y0:y0 + ch, x0:x0 + cw]
        if rng.random() < self.worse:
            img = degrade(img, rng, f=min(1.0, rng.uniform(200, 800) / max(img.shape[:2])))
        h, w = img.shape[:2]
        return to_tensor(photometric(letterbox_image(img, letterbox_affine(w, h, rng)), rng, strong=False))


def decode_heatmaps(hm):
    """(B, K, H, W) logits -> (B, K, 2) subpixel peak coordinates (heatmap px) and peak scores."""
    B, K, H, W = hm.shape
    flat = hm.view(B, K, -1)
    idx = flat.argmax(-1)
    ys, xs = (idx // W).float(), (idx % W).float()
    # Soft-argmax in a 5x5 window around the peak.
    p = torch.sigmoid(hm)
    out = torch.zeros(B, K, 2, device=hm.device)
    for b in range(B):
        for k in range(K):
            y0, x0 = int(ys[b, k]), int(xs[b, k])
            ya, yb, xa, xb = max(y0 - 2, 0), min(y0 + 3, H), max(x0 - 2, 0), min(x0 + 3, W)
            w = p[b, k, ya:yb, xa:xb]
            gy, gx = torch.meshgrid(torch.arange(ya, yb, device=hm.device).float(),
                                    torch.arange(xa, xb, device=hm.device).float(), indexing="ij")
            s = w.sum() + 1e-9
            out[b, k, 0] = (w * gx).sum() / s
            out[b, k, 1] = (w * gy).sum() / s
    return out, p.view(B, K, -1).max(-1).values


@torch.no_grad()
def evaluate(model, files, device, n=300):
    model.eval()
    ds = LocatorDataset(files[:n], train=False)
    errs = []
    for i in range(min(n, len(files))):
        x, pts = ds[i]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hm = model(x[None].to(device)).float()
        pred, _ = decode_heatmaps(hm)
        pred = pred[0].cpu().numpy()
        pts = pts.numpy()
        bh = np.linalg.norm(pts[0] - pts[1])
        errs.append(np.linalg.norm(pred - pts, axis=1) / max(bh, 1e-6))
    model.train()
    e = np.array(errs)
    return dict(err_bh_mean=e.mean(0).round(3).tolist(), err_bh_p95=np.percentile(e, 95, axis=0).round(3).tolist(),
                within_0p15=float((e[:, :3] < 0.15).all(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/synth/v1"))
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default=str(ROOT / "runs/locator_v1"))
    ap.add_argument("--encoder", default="convnext_tiny.fb_in22k")
    ap.add_argument("--init", default="", help="initialise weights from a checkpoint (fresh optimiser)")
    ap.add_argument("--crop-p", type=float, default=0.0, help="probability of a tight-crop augmentation")
    ap.add_argument("--width", type=float, default=1.0, help="decoder channel multiplier (students)")
    ap.add_argument("--teacher", default="", help="locator checkpoint to distil from (its heatmaps on every image)")
    ap.add_argument("--distill", type=float, default=1.0, help="weight of the distillation loss")
    ap.add_argument("--photos", default="", help="folders of real photos without labels that the teacher marks")
    ap.add_argument("--photo-share", type=float, default=0.4, help="share of every batch taken from them")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (and teacher) for training steps")
    ap.add_argument("--degrade", type=float, default=0.0, help="probability of common.degrade on a training photo")
    args = ap.parse_args()
    cv2.setNumThreads(0)  # the loaders are forked: once OpenCV has opened its threads here, they wait for them for ever
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    model = Locator(encoder=args.encoder, width=args.width).to(device).to(memory_format=torch.channels_last)
    (out / "config.json").write_text(json.dumps(dict(encoder=args.encoder, width=args.width)))
    teacher = None
    if args.teacher:
        teacher = load_locator(args.teacher, device).to(device).to(memory_format=torch.channels_last).eval()
        for prm in teacher.parameters():
            prm.requires_grad_(False)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, fused=True)
    # Compiled copies share the parameters; evaluation and checkpoints use the plain modules.
    fwd = torch.compile(model) if args.compile else model
    tfwd = torch.compile(teacher) if (args.compile and teacher is not None) else teacher
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    step, best, t0 = 0, 1e9, time.time()
    n_photos = round(args.bs * args.photo_share) if args.photos and teacher is not None else 0
    log = open(out / "log.jsonl", "a")
    while step < args.steps:
        dirs = args.data.split(",")  # several render sets may be combined
        train_files = [f for d in dirs for f in list_samples(d, "train")]
        val_files = [f for d in dirs for f in list_samples(d, "val")]
        random.Random(0).shuffle(val_files)
        dl = DataLoader(LocatorDataset(train_files, length=1000 * args.bs, crop_p=args.crop_p, degrade=args.degrade), batch_size=args.bs - n_photos,
                        num_workers=max(1, args.workers * (args.bs - n_photos) // args.bs), drop_last=True, prefetch_factor=4, pin_memory=True)
        real = iter(DataLoader(Photos(args.photos.split(","), n_photos * (1000 * args.bs // (args.bs - n_photos) + 1), args.degrade), batch_size=n_photos,
                               num_workers=max(1, args.workers * n_photos // args.bs), drop_last=True, prefetch_factor=4, pin_memory=True)) if n_photos else None
        for x, pts, others in dl:
            marked = len(x)  # the photos behind them have no labels, only the teacher's
            if real is not None:
                x = torch.cat([x, next(real)])
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            pts = pts.to(device)
            target = heatmaps(pts, HM, sigma=2.0)
            for k in range(others.shape[1]):
                target = torch.maximum(target, heatmaps(others[:, k].to(device), HM, sigma=2.0))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hm = fwd(x)
            hm = hm.float()
            pos = target > 0.05
            loss = F.binary_cross_entropy_with_logits(hm[:marked], target, pos_weight=None, reduction="none")
            loss = (loss * (1 + 20 * target)).mean()
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    soft = torch.sigmoid(tfwd(x).float())
                dl_ = F.binary_cross_entropy_with_logits(hm, soft, reduction="none")
                loss = loss + args.distill * (dl_ * (1 + 20 * soft)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.5f} files {len(train_files)} {time.time() - t0:.0f}s", flush=True)
            if step % 2000 == 0 or step == args.steps:
                ev = evaluate(model, val_files, device)
                ev.update(step=step, n_train=len(train_files))
                print("EVAL", ev, flush=True)
                log.write(json.dumps(ev) + "\n")
                log.flush()
                torch.save(model.state_dict(), out / "last.pt")
                score = float(np.mean(ev["err_bh_mean"][:3]))
                if score < best:
                    best = score
                    torch.save(model.state_dict(), out / "best.pt")
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
