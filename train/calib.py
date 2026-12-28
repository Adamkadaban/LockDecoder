"""The ruler: where every part of a blade crop sits on the key, in blade heights of the key's specification.

usage: python calib.py OUT_DIR --data DIR[*REPEAT],... [--keynet DIR] [--steps 16000] [--init CKPT]

The decoder reads cut depths against the uncut blade behind the shoulder, which many photos do not show and which
is easily off by half a depth step. Here a network lets every part of the crop (grooves, shoulder, head, tip, side walls)
vote on its own place on the key, with a confidence. A smooth map fitted to the votes turns the traced edge into
cut depths. Trained on renders, whose camera is known, and on KeyNet photos, whose codes are known
(keynet_outlines.py).

Mirrored in web/src/lib/ruler.ts.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from common import (CH, CW, PX, X0, Y1, crop_affine, degrade, face_mask, label_landmarks, list_samples,  # noqa: E402
                    edge_bands, mislabelled, overexpose, photometric, to_tensor, warp_crop, wide_affine)
from models import ConvBNAct, Up  # noqa: E402

STRIDE = 8
GW, GH = CW // STRIDE, CH // STRIDE
N_EDGE = 48  # points of the cut edge the loss is measured on
# Crop coordinates (blade heights) of the grid cells' centres.
GX = X0 + (np.arange(GW) + 0.5) * STRIDE / PX
GY = Y1 - (np.arange(GH) + 0.5) * STRIDE / PX


def grid_px():
    """Crop pixel positions of the grid cells' centres, (GH, GW, 2)."""
    u, v = np.meshgrid((np.arange(GW) + 0.5) * STRIDE - 0.5, (np.arange(GH) + 0.5) * STRIDE - 0.5)
    return np.stack([u, v], -1)


def basis(x, y):
    """Terms of the smooth map from crop to key coordinates: affine, plus the convergence of perspective."""
    return torch.stack([torch.ones_like(x), x - 1.4, y - 0.5, (x - 1.4) * (y - 0.5), (x - 1.4) ** 2], -1)


class Calibrator(nn.Module):
    def __init__(self, encoder="convnext_nano.in12k", pretrained=True, width=128, layers=2):
        super().__init__()
        self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        chs = self.enc.feature_info.channels()
        self.inp = nn.Conv2d(chs[3], 256, 1)
        self.pos = nn.Parameter(torch.zeros(1, 256, CH // 32, CW // 32))
        layer = nn.TransformerEncoderLayer(256, 8, 768, 0.0, "gelu", batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.up3 = Up(256, chs[2], width)
        self.up2 = Up(width, chs[1], width)
        self.head = nn.Sequential(ConvBNAct(width, width), nn.Conv2d(width, 4, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        """Votes (B, 4, GH, GW): offset of the key coordinates (x, y) from the crop's, and the log spread of both."""
        f = self.enc(x)
        t = self.inp(f[3]) + self.pos
        b, c, h, w = t.shape
        t = self.mix(t.flatten(2).transpose(1, 2))
        y = self.up2(self.up3(t.transpose(1, 2).reshape(b, c, h, w), f[2]), f[1])
        o = self.head(y)
        return torch.cat([o[:, :2], o[:, 2:].clamp(-4, 4)], 1)


def load(ckpt, device="cuda"):
    m = Calibrator(pretrained=False)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)  # that of v1.7.0 also names the maker
    return m.to(device).eval()


@torch.no_grad()
def measure(model, crop, top, bot, x):
    """The ruler laid on a crop: key coordinates (X, Y) of the traced edge (columns x with a finite `top`), or None."""
    v = np.arange(CH)[:, None]
    near = ((v > (Y1 - top) * PX - 0.5) & (v < (Y1 - bot) * PX - 0.5)).astype(np.float32)
    seen = cv2.resize(cv2.dilate(near, np.ones((25, 25), np.uint8)), (GW, GH), interpolation=cv2.INTER_AREA)
    g = np.isfinite(top)
    if g.sum() < 100:
        return None
    device = next(model.parameters()).device
    with torch.autocast(device.type, dtype=torch.bfloat16):
        out = model(to_tensor(crop)[None].to(device))
    maps = solve(out, torch.from_numpy(seen)[None].to(device), torch.float64)
    xy = apply(maps, torch.from_numpy(x[g])[None].to(device), torch.from_numpy(top[g])[None].to(device))[0]
    return tuple(xy.cpu().numpy())


def solve(out, seen=None, dtype=torch.float32):
    """Smooth maps (B, 2, 5) from the votes, weighted by their confidence; seen: (B, GH, GW) cells that may vote."""
    out = out.to(dtype)
    x = torch.as_tensor(GX, device=out.device, dtype=dtype).view(1, 1, GW).expand(out.shape[0], GH, GW)
    y = torch.as_tensor(GY, device=out.device, dtype=dtype).view(1, GH, 1).expand(out.shape[0], GH, GW)
    A = basis(x, y).flatten(1, 2)
    maps = []
    for k, c in enumerate((x, y)):
        w = torch.exp(-2 * out[:, 2 + k]).flatten(1)
        if seen is not None:
            w = w * seen.flatten(1)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
        t = (c + out[:, k]).flatten(1)
        Aw = A * w[..., None]
        # A weak pull towards the crop's own coordinates keeps the curved terms quiet where votes are few.
        p = torch.zeros(5, device=out.device, dtype=dtype)
        p[0] = 1.4 if k == 0 else 0.5
        p[1 + k] = 1.0
        R = torch.diag(torch.tensor([1e-5, 1e-4, 1e-4, 3e-3, 3e-3], device=out.device, dtype=dtype))
        maps.append(torch.linalg.solve(Aw.transpose(1, 2) @ A + R, (Aw.transpose(1, 2) @ t[..., None]) + (R @ p)[:, None])[..., 0])
    return torch.stack(maps, 1)


def apply(maps, x, y):
    """Key coordinates of crop points: maps (B, 2, 5), x and y (B, N)."""
    return torch.einsum("bkj,bnj->bkn", maps, basis(x, y))


class Renders(Dataset):
    def __init__(self, files, length, degrade_p=0.35, wide=0.5, train=True):
        self.files, self.length, self.degrade, self.wide, self.train = files, length, degrade_p, wide, train

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random() if self.train else random.Random(i)
        while True:
            f = rng.choice(self.files) if self.train else self.files[i % len(self.files)]
            lab = json.loads(f.read_text())
            if not self.train or not (lab.get("stop") == "tip" or mislabelled(lab)):
                break
        img = cv2.imread(str(f.with_suffix(".jpg")), cv2.IMREAD_COLOR)
        lm = label_landmarks(lab)
        r = np.random.default_rng(rng.randint(0, 2 ** 31))
        j = 0.05 * (rng.random() ** 0.5) * np.linalg.norm(lm[0] - lm[1])
        M = crop_affine(lm[1] + r.normal(0, j, 2), lm[0] + r.normal(0, j, 2), lm[2] + r.normal(0, 3 * j, 2), ortho=True)
        if rng.random() < self.wide:
            M = wide_affine(M, rng)
        crop = warp_crop(img, M, target=rng.choice((0.55, 1.2)))
        mask = face_mask(lab, M)
        if self.train:
            if rng.random() < 0.15:
                crop = edge_bands(crop, mask, rng)
            if rng.random() < 0.12:
                crop = overexpose(crop, rng)
            if rng.random() < self.degrade:
                crop = degrade(crop, rng)
            crop = photometric(crop, rng)
        # The cut edge's own plane: H_cut where the renderer knows the thinned blade, else the near face.
        H = np.asarray(lab.get("H_cut", lab["H_vis"]), np.float64)
        # In blade heights of the specification, as the decoder counts, not of this blank, which may be a few percent taller:
        # grooves and cuts keep their distance from the blade back in millimetres, the blade's top does not.
        unit = lab["spec"]["blade_h"] * (25.4 if lab["spec"]["blade_h"] < 2 else 1.0) / (lab.get("tall") or 1.0)
        to_key = np.diag([1 / unit, 1 / unit, 1.0]) @ np.linalg.inv(H) @ np.vstack([M, [0, 0, 1]])
        g = grid_px().reshape(-1, 2)
        k = np.c_[g, np.ones(len(g))] @ to_key.T
        key = (k[:, :2] / k[:, 2:]).reshape(GH, GW, 2)
        seen = cv2.resize(cv2.dilate(mask, np.ones((25, 25), np.uint8)), (GW, GH), interpolation=cv2.INTER_AREA)
        e = self.edge(lab, np.linalg.inv(to_key), unit)
        return to_tensor(crop), torch.from_numpy(key.transpose(2, 0, 1)).float(), torch.from_numpy(seen).float(), e

    @staticmethod
    def edge(lab, to_crop, unit):
        """Points in the cuts: crop x, crop y (blade heights), key x, key y, weight."""
        o = np.zeros((N_EDGE, 5), np.float32)
        P = np.array(lab["roots"], np.float64) / unit
        n = len(P)
        s = np.resize(np.array([-0.04, 0.0, 0.04]), (n, 3)).reshape(-1)
        P = np.repeat(P, 3, 0) + np.c_[s, np.zeros(3 * n)]
        q = np.c_[P, np.ones(len(P))] @ to_crop.T
        u, v = (q[:, :2] / q[:, 2:]).T
        ok = (u > 4) & (u < CW - 4) & (v > 4) & (v < CH - 4)
        o[:len(P)] = np.c_[X0 + (u + 0.5) / PX, Y1 - (v + 0.5) / PX, P, ok]
        return torch.from_numpy(o)


class KeyNet(Dataset):
    """KeyNet fine-tuning photos: the known code fitted to the trace gives the map from crop to key."""

    def __init__(self, root, length, degrade_p=0.35, wide=0.5, train=True):
        self.items = sorted(Path(root).glob("*.npz"))
        self.length, self.degrade, self.wide, self.train = length, degrade_p, wide, train

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random() if self.train else random.Random(i)
        f = rng.choice(self.items) if self.train else self.items[i % len(self.items)]
        d = np.load(f)
        img = cv2.imread(str(f.with_suffix(".png")))
        M = d["M"].astype(np.float64)
        M2 = wide_affine(M, rng, 1.0 if rng.random() < self.wide else 0.2)
        crop = warp_crop(img, M2, target=rng.choice((0.55, 1.2)))
        if self.train:
            if rng.random() < self.degrade:
                crop = degrade(crop, rng)
            crop = photometric(crop, rng)
        sx, dx, k, a, b, H0 = d["fit"]
        A = np.linalg.inv(np.vstack([M, [0, 0, 1]])) @ np.vstack([M2, [0, 0, 1]])  # new crop px to old crop px

        def key_of(p):
            q = np.c_[p, np.ones(len(p))] @ A.T
            x, y = X0 + (q[:, 0] + 0.5) / PX, Y1 - (q[:, 1] + 0.5) / PX
            X = (x - dx) / np.maximum(sx - k * (x - dx), 0.2)
            return np.stack([X, (y - (a * x + b)) / H0 * (1 + k * X)], 1)
        key = key_of(grid_px().reshape(-1, 2)).reshape(GH, GW, 2)
        seen = ((key[..., 0] > -0.1) & (key[..., 0] < 3.1) & (key[..., 1] > -0.06) & (key[..., 1] < 1.06)).astype(np.float32)
        o = np.zeros((N_EDGE, 5), np.float32)
        X, Y = np.repeat(d["stations"], 3) + np.tile([-0.03, 0.0, 0.03], 5), np.repeat(d["roots"], 3)
        x = dx + sx * X / (1 + k * X)
        y = a * x + b + H0 * Y / (1 + k * X)
        q = np.c_[(x - X0) * PX - 0.5, (Y1 - y) * PX - 0.5, np.ones(15)] @ np.linalg.inv(A).T
        ok = (q[:, 0] > 4) & (q[:, 0] < CW - 4) & (q[:, 1] > 4) & (q[:, 1] < CH - 4)
        o[:15] = np.c_[X0 + (q[:, 0] + 0.5) / PX, Y1 - (q[:, 1] + 0.5) / PX, X, Y, ok]
        return to_tensor(crop), torch.from_numpy(key.transpose(2, 0, 1)).float(), torch.from_numpy(seen), torch.from_numpy(o)


def losses(out, key, seen, edge):
    """Vote likelihood (Laplace) and the error of the solved map at the cuts, in blade heights."""
    x = torch.as_tensor(GX, device=out.device, dtype=torch.float32).view(1, 1, GW)
    y = torch.as_tensor(GY, device=out.device, dtype=torch.float32).view(1, GH, 1)
    out = out.float()
    e = torch.stack([(x + out[:, 0] - key[:, 0]).abs(), (y + out[:, 1] - key[:, 1]).abs()], 1).clamp_max(1.5)
    nll = e / (0.05 * torch.exp(out[:, 2:])) + out[:, 2:]
    vote = (nll * seen[:, None]).sum() / (2 * seen.sum()).clamp_min(1)
    maps = solve(out, seen)
    p = apply(maps, edge[..., 0], edge[..., 1])
    w = edge[..., 4]
    d = F.smooth_l1_loss(p[:, 1], edge[..., 3], reduction="none", beta=0.01)
    dx = F.smooth_l1_loss(p[:, 0], edge[..., 2], reduction="none", beta=0.02)
    return vote, (d * w).sum() / w.sum().clamp_min(1), (dx * w).sum() / w.sum().clamp_min(1), maps


@torch.no_grad()
def evaluate(model, loader):
    """Median whole-key depth error and the share of keys within half a Schlage step (0.022 blade heights)."""
    model.eval()
    e = []
    for x, key, seen, edge in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x.cuda(non_blocking=True))
        maps = solve(out, seen.cuda(non_blocking=True))
        p = apply(maps, edge[..., 0].cuda().float(), edge[..., 1].cuda().float())[:, 1].cpu()
        for i in range(len(p)):
            m = edge[i, :, 4] > 0
            if m.sum() >= 9:
                e.append(float((p[i] - edge[i, :, 3])[m].median()))
    model.train()
    e = np.array(e)
    return dict(median_abs=float(np.median(abs(e))), bias=float(np.median(e)), half_step=float(np.mean(abs(e) < 0.0219)), n=len(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--data", required=True)
    ap.add_argument("--keynet", default="")
    ap.add_argument("--keynet-frac", type=float, default=0.15)
    ap.add_argument("--init", default="")
    ap.add_argument("--encoder", default="convnext_nano.in12k")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--bs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(encoder=a.encoder)))
    files, val = [], []
    for spec in a.data.split(","):
        d, _, n = spec.partition("*")
        files += list_samples(d, "train") * int(n or 1)
        val += list_samples(d, "val")
    random.Random(0).shuffle(val)
    n_real = int(round(a.bs * a.keynet_frac)) if a.keynet else 0
    kw = dict(num_workers=2, pin_memory=True)
    vals = {"renders": DataLoader(Renders(val, min(len(val), 320), 0, 0.5, False), 16, **kw)}
    if a.keynet:
        vals["keynet"] = DataLoader(KeyNet(a.keynet, 160, 0, 0.5, False), 16, **kw)
    model = Calibrator(a.encoder).cuda().to(memory_format=torch.channels_last)
    if a.init:
        model.load_state_dict(torch.load(a.init), strict=False)  # see load
    dec = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=model.enc.parameters(), lr=a.lr * 0.4), dict(params=dec, lr=a.lr)], weight_decay=0.03, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    n_syn = a.bs - n_real
    syn = iter(DataLoader(Renders(files, (a.steps + 10) * n_syn), n_syn, num_workers=a.workers, prefetch_factor=4, pin_memory=True, drop_last=True))
    real = iter(DataLoader(KeyNet(a.keynet, (a.steps + 10) * n_real), n_real, num_workers=2, pin_memory=True, drop_last=True)) if n_real else None
    t0, avg = time.time(), None
    for step in range(1, a.steps + 1):
        b = next(syn)
        if real is not None:
            b = [torch.cat(v) for v in zip(b, next(real))]
        x, key, seen, edge = (v.cuda(non_blocking=True) for v in b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x.to(memory_format=torch.channels_last))
        vote, dy, dx, _ = losses(o, key, seen, edge)
        loss = vote + 30 * dy + 5 * dx
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        v = np.array([vote.item(), dy.item(), dx.item()])
        avg = v if avg is None else 0.98 * avg + 0.02 * v
        if step % 100 == 0:
            print(f"step {step} votes {avg[0]:.3f} depth {avg[1]:.4f} position {avg[2]:.4f} {time.time() - t0:.0f}s", flush=True)
        if step % 2000 == 0 or step == a.steps:
            print("EVAL", step, {k: evaluate(model, d) for k, d in vals.items()}, flush=True)
            torch.save(model.state_dict(), out / "last.pt")


if __name__ == "__main__":
    main()
