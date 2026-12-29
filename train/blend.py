"""Average two checkpoints of the same architecture, weight by weight (WiSE-FT, Wortsman et al. 2022): a
fine-tuned model blended with the one it started from keeps more of what the original did well.

usage: python blend.py BASE.pt TUNED.pt WEIGHT OUT_DIR   (WEIGHT: share of TUNED, 0 to 1)
Writes OUT_DIR/last.pt and copies the config.json beside TUNED.
"""
import shutil
import sys
from pathlib import Path

import torch


def main():
    base, tuned, w, out = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
    a, b = (torch.load(p, map_location="cpu") for p in (base, tuned))
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: a[k] * (1 - w) + v * w if v.is_floating_point() else v for k, v in b.items()}, out / "last.pt")
    cfg = tuned.with_name("config.json")
    if cfg.exists():
        shutil.copy(cfg, out / "config.json")


if __name__ == "__main__":
    main()
