"""Train the reader (canonical blade crop -> amodal outline mask)."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import ReaderDataset, RealOutlines, label_landmarks, list_samples
from models import UNet, load_reader
from keyprofile import edges, root_heights

ROOT = Path(__file__).resolve().parent.parent


def loss_fn(logits, target, valid=None):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    edge = ((target > 0.02) & (target < 0.98)).float()
    edge = F.max_pool2d(edge, 7, 1, 3)
    # Extra weight around the blade tip termination (where column-wise blade presence drops to 0).
    col_has = (target.max(dim=2, keepdim=True).values > 0.5).float()
    tip_band = (F.max_pool2d(col_has, (1, 19), 1, (0, 9)) - (1.0 - F.max_pool2d(1.0 - col_has, (1, 19), 1, (0, 9)))).clamp_min(0.0)
    w = 1.0 + 6.0 * edge + 4.0 * tip_band
    if valid is not None:
        w = w * valid
    bce = (bce * w).sum() / w.sum().clamp_min(1.0)
    p = torch.sigmoid(logits)
    v = valid if valid is not None else torch.ones_like(target)
    inter = (p * target * v).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / ((p * v).sum((1, 2, 3)) + (target * v).sum((1, 2, 3)) + 1)
    return bce + 0.5 * dice.mean()


def edge_loss(logits, target, valid=None, band=4):
    """Position error (px) of the near face's top and bottom edges, column by column. The decoder
    reads only these two curves (keyprofile.edges), while BCE and Dice score pixels.

    Within a band of 2 * band rows around each true edge, the edge row is the band start plus the
    background rows (top edge) or blade rows (bottom edge) in the band: exact for a step, the ramp's
    centre for a soft one, and linear in the probabilities. The band keeps faint background
    probability elsewhere in the column from biasing the estimate; gross errors are left to BCE."""
    p = torch.sigmoid(logits[:, :1])
    g = target[:, :1]
    H = g.shape[2]
    rows = torch.arange(H, device=g.device, dtype=g.dtype).view(1, 1, H, 1)
    lq = torch.log((1 - g).clamp_min(1e-6))
    lead = torch.exp(torch.cumsum(lq, 2)).sum(2, keepdim=True)  # background rows above the blade
    trail = torch.exp(torch.cumsum(lq.flip(2), 2)).sum(2, keepdim=True)  # and below it
    t0 = lead.floor() - band
    b0 = (H - trail).floor() - band
    in_t = ((rows >= t0) & (rows < t0 + 2 * band)).to(p.dtype)
    in_b = ((rows >= b0) & (rows < b0 + 2 * band)).to(p.dtype)
    top_p, top_g = t0 + ((1 - p) * in_t).sum(2, keepdim=True), t0 + ((1 - g) * in_t).sum(2, keepdim=True)
    bot_p, bot_g = b0 + (p * in_b).sum(2, keepdim=True), b0 + (g * in_b).sum(2, keepdim=True)
    col = (g.amax(2, keepdim=True) > 0.5) & (lead >= band) & (trail >= band)
    if valid is not None:
        col = col & (valid[:, :1].amax(2, keepdim=True) > 0)
    col = col.to(p.dtype)
    e = F.smooth_l1_loss(top_p, top_g, reduction="none") + F.smooth_l1_loss(bot_p, bot_g, reduction="none")
    return (e * col).sum() / col.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate(model, files, device, n=200, ortho=False):
    model.eval()
    ds = ReaderDataset(files[:n], jitter=0.03, train=False, two_face=model.head.out_channels == 2, ortho=ortho)
    errs, errs_mm, codes_ok, total, far_errs = [], [], 0, 0, []
    for i in range(min(n, len(files))):
        x, m = ds[i]
        lab = json.loads(files[i].read_text())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = torch.sigmoid(model(x[None].to(device)).float())[0].cpu().numpy()
        p = out[0]
        if out.shape[0] == 2:  # far-face offset error along the blade back (bh)
            _, fb_t = edges(m[1].numpy()); _, fb_p = edges(out[1])
            _, nb_t = edges(m[0].numpy()); _, nb_p = edges(out[0])
            sel = ~np.isnan(fb_t) & ~np.isnan(fb_p) & ~np.isnan(nb_t) & ~np.isnan(nb_p)
            if sel.sum() > 30:
                far_errs.append(abs(np.median((fb_p - nb_p)[sel]) - np.median((fb_t - nb_t)[sel])))
        spec = lab["spec"]
        H = spec["blade_h"]
        st = [(spec["first_cut"] + k * spec["spacing"]) / H for k in range(spec["pins"])]
        # Rectification uses jittered landmarks, so measure in the crop's own frame via the target mask.
        tt, tb = edges(m[0].numpy())
        pt, pb = edges(p)
        true_r = root_heights(tt, tb, st, spec["flat"] / H)
        pred_r = root_heights(pt, pb, st, spec["flat"] / H)
        e = np.abs(pred_r - true_r)
        e = e[~np.isnan(e)]
        errs.extend(e.tolist())
        errs_mm.extend((e * H).tolist())
        inc = spec["increment"] / H
        codes_ok += int(np.sum(e < inc / 2))
        total += len(e)
    model.train()
    errs_mm = np.array(errs_mm)
    out = dict(root_mae_mm=float(errs_mm.mean()), root_p95_mm=float(np.percentile(errs_mm, 95)),
               within_half_step=codes_ok / max(total, 1))
    if far_errs:
        out["far_offset_mae_bh"] = float(np.mean(far_errs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/synth/v1"))
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--out", default=str(ROOT / "runs/reader_v1"))
    ap.add_argument("--resume", default="")
    ap.add_argument("--real-frac", type=float, default=0.25)
    ap.add_argument("--enc-lr", type=float, default=1.0, help="learning rate of the pretrained encoder, relative to --lr")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--encoder", default="convnext_tiny.fb_in22k")
    ap.add_argument("--init", default="", help="initialise weights from a checkpoint (fresh optimiser)")
    ap.add_argument("--two-face", action="store_true", help="second output channel: far-face outline")
    ap.add_argument("--ortho", action="store_true", help="straight training crops, as the pipeline reads them")
    ap.add_argument("--width", type=float, default=1.0, help="decoder channel multiplier (students)")
    ap.add_argument("--teacher", default="", help="reader checkpoint to distil from (its outlines on every crop)")
    ap.add_argument("--distill", type=float, default=1.0, help="weight of the distillation loss")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (and teacher) for training steps")
    ap.add_argument("--degrade", type=float, default=0.0, help="probability of common.degrade on a training crop")
    ap.add_argument("--wide", type=float, default=0.0, help="probability of common.wide_affine on a training crop")
    ap.add_argument("--blow", type=float, default=0.0, help="probability of common.overexpose on a training crop")
    ap.add_argument("--bands", type=float, default=0.0, help="probability of common.edge_bands on a rendered training crop")
    ap.add_argument("--recut", type=float, default=0.0, help="probability of common.recut on a training crop")
    ap.add_argument("--outlines", default="", help="folders of common.RealOutlines files: real photos with known outlines")
    ap.add_argument("--edge-w", type=float, default=0.0,
                    help="weight of edge_loss, the near face's top and bottom edge position error in pixels")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    model = UNet(encoder=args.encoder, out_ch=2 if args.two_face else 1, width=args.width).to(device).to(memory_format=torch.channels_last)
    (out / "config.json").write_text(json.dumps(dict(encoder=args.encoder, width=args.width)))
    teacher = None
    if args.teacher:
        teacher = load_reader(args.teacher, device).to(device).to(memory_format=torch.channels_last).eval()
        for prm in teacher.parameters():
            prm.requires_grad_(False)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
    if args.init:
        sd = torch.load(args.init, map_location=device)
        own = model.state_dict()
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v
            elif k.startswith("head.") and own[k].shape[0] == 2 and v.shape[0] == 1:
                own[k] = torch.cat([v, v])  # both faces start from the near-face head
        model.load_state_dict(own)
    enc = {id(p) for p in model.enc.parameters()}
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if id(p) not in enc], lr=args.lr),
                             dict(params=list(model.enc.parameters()), lr=args.lr * args.enc_lr)], weight_decay=0.02, fused=True)
    # Compiled copies share the parameters; evaluation and checkpoints use the plain modules.
    fwd = torch.compile(model) if args.compile else model
    tfwd = torch.compile(teacher) if (args.compile and teacher is not None) else teacher
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(args.warmup, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    step = 0
    log = open(out / "log.jsonl", "a")
    best = 1e9
    t0 = time.time()
    while step < args.steps:
        dirs = args.data.split(",")  # several render sets may be combined
        train_files = [f for d in dirs for f in list_samples(d, "train")]
        val_files = [f for d in dirs for f in list_samples(d, "val")]
        random.Random(0).shuffle(val_files)  # evaluation draws from every set
        n_real = int(round(args.bs * args.real_frac)) if args.outlines else 0
        n_syn = args.bs - n_real
        dl = DataLoader(ReaderDataset(train_files, length=2000 * n_syn, two_face=args.two_face, ortho=args.ortho, degrade=args.degrade, wide=args.wide,
                                      blow=args.blow, bands=args.bands, recut=args.recut), batch_size=n_syn,
                        num_workers=10, persistent_workers=False, drop_last=True, prefetch_factor=4, pin_memory=True)
        real_it = None
        if n_real:
            real = RealOutlines(args.outlines.split(","), 2000 * n_real, args.two_face, args.degrade, args.wide, args.blow, args.recut)
            real_it = iter(DataLoader(real, batch_size=n_real,
                                      num_workers=3, drop_last=True))
        for x, m in dl:
            v = torch.ones_like(m)
            if real_it is not None:
                xr, mr, vr = next(real_it)
                x, m, v = torch.cat([x, xr]), torch.cat([m, mr]), torch.cat([v, vr])
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            m = m.to(device, non_blocking=True)
            v = v.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fwd(x)
            loss = loss_fn(logits.float(), m, v)
            if args.edge_w > 0:
                loss = loss + args.edge_w * edge_loss(logits.float(), m, v)
            if teacher is not None:
                # The teacher's outline on every pixel, including those the real pseudo-labels leave
                # unlabelled and the far face of real crops.
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    soft = torch.sigmoid(tfwd(x).float())
                loss = loss + args.distill * loss_fn(logits.float(), soft)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"files {len(train_files)} {time.time() - t0:.0f}s", flush=True)
            if step % 2000 == 0 or step == args.steps:
                ev = evaluate(model, val_files, device, ortho=args.ortho)
                ev.update(step=step, n_train=len(train_files))
                print("EVAL", ev, flush=True)
                log.write(json.dumps(ev) + "\n")
                log.flush()
                torch.save(model.state_dict(), out / "last.pt")
                if ev["root_mae_mm"] < best:
                    best = ev["root_mae_mm"]
                    torch.save(model.state_dict(), out / "best.pt")
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
