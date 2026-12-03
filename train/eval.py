"""Evaluate the full pipeline on real KeyNet photos (split by physical key) and on held-out renders.

usage: python eval.py keynet [--split val] [--n 100] [--out DIR] [--locator CKPT] [--reader CKPT]
       python eval.py synth  [--n 200]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import list_samples  # noqa
from pipeline import Pipeline, draw_result  # noqa

ROOT = Path(__file__).resolve().parent.parent


def summarize(rows):
    n = len(rows)
    pins = sum(r["n_pins"] for r in rows)
    out = dict(n=n,
               pin_acc=sum(r["pins_ok"] for r in rows) / max(pins, 1),
               key_acc=sum(r["key_ok"] for r in rows) / max(n, 1),
               auto_family_acc=sum(r["family_ok"] for r in rows) / max(n, 1),
               auto_key_acc=sum(r["auto_key_ok"] for r in rows) / max(n, 1))
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def score(out, family, truth):
    res = out["results"]
    same = [r for r in res if r["family"] == family]
    codes = same[0]["codes"] if same else []
    top = res[0] if res else None
    sm = same[0] if same else None
    return dict(margins=sm["cut_margins"] if sm else [], fit_err=sm["err"] if sm else None,
                top_err=top["err"] if top else None, n_pins=len(truth),
                pins_ok=sum(int(a == b) for a, b in zip(codes, truth)),
                key_ok=int(codes == truth),
                family_ok=int(bool(top) and top["family"] == family),
                auto_key_ok=int(bool(top) and top["family"] == family and top["codes"] == truth),
                pred=codes, auto=(top["family"], top["codes"]) if top else None)


def eval_keynet(P, split, n, out_dir):
    meta = [m for m in json.load(open(ROOT / "data/keynet/meta.json")) if m["split"] == split][:n]
    rows = []
    for m in meta:
        for side in ("obverse", "reverse"):
            img = cv2.imread(str(ROOT / f"data/keynet/png/{m['id']:03d}_{side}.png"))
            out = P.run(img)
            r = score(out, "SC1", m["bitting"])
            r.update(id=m["id"], side=side, truth=m["bitting"])
            rows.append(r)
            if out_dir and not r["key_ok"]:
                draw_result(out, out_dir / f"kn_{m['id']:03d}_{side}.jpg")
    return rows


def eval_synth(P, n, out_dir):
    files = list_samples(ROOT / "data/synth/v1", "val")[:n]
    rows = []
    for f in files:
        lab = json.loads(f.read_text())
        if lab["family"] == "RANDOM":
            continue
        img = cv2.imread(str(f.with_suffix(".jpg")))
        out = P.run(img)
        r = score(out, lab["family"], lab["bitting"])
        r.update(id=f.stem, tilt=lab["view_tilt"], family=lab["family"],
                 px_per_step=lab["px_per_mm"] * lab["spec"]["increment"])
        rows.append(r)
        if out_dir and not r["key_ok"]:
            draw_result(out, out_dir / f"syn_{f.stem}.jpg")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["keynet", "synth"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="")
    ap.add_argument("--locator", default=None)
    ap.add_argument("--reader", default=None)
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    P = Pipeline(args.locator, args.reader)
    if args.what == "keynet":
        rows = eval_keynet(P, args.split, args.n, out_dir)
        print("KeyNet", args.split, summarize(rows))
        for side in ("obverse", "reverse"):
            print(" ", side, summarize([r for r in rows if r["side"] == side]))
    else:
        rows = eval_synth(P, args.n, out_dir)
        print("Synth", summarize(rows))
        bins = defaultdict(list)
        for r in rows:
            bins[min(int(r["tilt"] // 10) * 10, 30)].append(r)
        for b in sorted(bins):
            print(f"  tilt {b:2d}+", summarize(bins[b]))
        edges = [0, 1.5, 2.5, 4, 6, 100]
        for lo, hi in zip(edges, edges[1:]):
            sel = [r for r in rows if lo <= r["px_per_step"] < hi]
            if sel:
                print(f"  px/step {lo:>4}-{hi:<4}", summarize(sel))
    if out_dir:
        (out_dir / "rows.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
