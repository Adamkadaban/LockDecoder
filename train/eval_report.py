"""Real-photo accuracy with source-clustered uncertainty, paired model comparison and confidence tiers.

usage: python eval_report.py ROWS... [--vs ROWS...] [--kh-splits train,val] [--reps 10000]
                             [--by-type] [--tiers]

ROWS are per-photo row files (JSON lines from bench_decoder.py --rows or family_report.py), one
model's rows for one or more photo sets; --vs gives a second model's rows for the same photos.

Photos from one source (a video, post or listing; one KeyNet key's two faces) are not independent,
so every interval resamples whole sources (cluster bootstrap, 95% percentile intervals). Rows
of the unpublished labelled photos (kh_split.MANIFEST) are kept only for the splits in --kh-splits and when
their manifest `use` is not "exclude". The paired comparison counts photos only the second model
reads exactly (b) and only the first reads exactly (c); its interval for (b - c) / n resamples
sources with both models' outcomes together. Exact means the key type and every cut are right
(automatic), or every cut with the key type given.
"""
import argparse
import json
import re
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

import kh_split

ROOT = Path(__file__).resolve().parent.parent


def source_map():
    """Photo name (file stem) -> source id, for every labelled real-photo set in data/."""
    out = {}
    for r in kh_split.load():
        out[Path(r["image"]).stem] = ("kh:" + r["source"], r["split"], r.get("use", "train"))
    idx = ROOT / "data/real_web/index.json"
    if idx.exists():
        for w in json.loads(idx.read_text()):
            p = w["key"].split("_")
            src = "_".join(p[:2]) if p[0] in ("yt", "reddit", "rd") else w["key"].rsplit("_", 1)[0]
            out.setdefault(Path(w["file"]).stem, ("web:" + src, None, "eval"))
    for m in (ROOT / "data/real_web2").glob("*/manifest.jsonl"):
        for line in m.read_text().splitlines():
            if line.strip():
                w = json.loads(line)
                out.setdefault(Path(w["file"]).stem, ("web2:" + w["key_id"].rsplit("_", 1)[0], None, "eval"))
    return out


def cluster_of(name, smap):
    if name in smap:
        return smap[name][0]
    m = re.match(r"^(\d{3})_(obverse|reverse)$", name)  # KeyNet: both faces of one key
    return "keynet:" + m.group(1) if m else "photo:" + name


def load(paths, smap, kh_splits):
    rows = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            info = smap.get(r["name"])
            if info and info[1] is not None:  # a labelled online photo
                if info[2] == "exclude" or info[1] not in kh_splits:
                    continue
            r["cluster"] = cluster_of(r["name"], smap)
            if r["name"] in rows:
                raise SystemExit(f"{r['name']} appears twice in the row files")
            rows[r["name"]] = r
    return rows


def boot_ci(clusters, values, reps, seed=0):
    """Point estimate and 95% cluster-bootstrap interval of sum(values) / n photos."""
    ids = sorted(set(clusters))
    pos = {c: i for i, c in enumerate(ids)}
    s = np.zeros(len(ids))
    n = np.zeros(len(ids))
    for c, v in zip(clusters, values):
        s[pos[c]] += v
        n[pos[c]] += 1
    w = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=reps)
    est = (w @ s) / np.maximum(w @ n, 1)
    return float(s.sum() / n.sum()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def mcnemar_p(b, c):
    """Two-sided exact McNemar p-value (treats photos as independent; a reference only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def fmt(est):
    p, lo, hi = est
    return f"{100 * p:5.1f}% [{100 * lo:5.1f}, {100 * hi:5.1f}]"


def summary(rows, reps, label, by_type):
    rs = list(rows.values())
    cl = [r["cluster"] for r in rs]
    print(f"{label}: {len(rs)} photos, {len(set(cl))} sources")
    print(f"  automatic  {fmt(boot_ci(cl, [r['auto_ok'] for r in rs], reps))}")
    print(f"  type given {fmt(boot_ci(cl, [r['given_ok'] for r in rs], reps))}")
    if by_type:
        by = defaultdict(list)
        for r in rs:
            by[r["family"]].append(r)
        print(f"  {'type':6s} {'photos':>6s} {'sources':>7s}  {'automatic':24s} type given")
        for f, g in sorted(by.items(), key=lambda kv: -len(kv[1])):
            c = [r["cluster"] for r in g]
            print(f"  {f:6s} {len(g):6d} {len(set(c)):7d}  {fmt(boot_ci(c, [r['auto_ok'] for r in g], reps)):24s} "
                  f"{fmt(boot_ci(c, [r['given_ok'] for r in g], reps))}")


def paired(a, b, reps, la, lb):
    keys = sorted(set(a) & set(b))
    if len(keys) < len(set(a) | set(b)):
        print(f"  (paired on the {len(keys)} photos both row sets contain)")
    cl = [a[k]["cluster"] for k in keys]
    for what in ("auto_ok", "given_ok"):
        x = np.array([a[k][what] for k in keys], float)
        y = np.array([b[k][what] for k in keys], float)
        nb, nc = int(((y == 1) & (x == 0)).sum()), int(((x == 1) & (y == 0)).sum())
        d = boot_ci(cl, (y - x).tolist(), reps)
        name = "automatic" if what == "auto_ok" else "type given"
        print(f"  {name:10s} {lb} only {nb:3d}, {la} only {nc:3d}; difference {100 * d[0]:+5.1f} points "
              f"[{100 * d[1]:+5.1f}, {100 * d[2]:+5.1f}]; exact McNemar p = {mcnemar_p(nb, nc):.3f}")


def tiers(rows, reps, label):
    rs = list(rows.values())
    print(f"{label}: confidence tiers (automatic reading exact)")
    n = len(rs)
    acc = 0
    for t in ("high", "medium", "low"):
        g = [r for r in rs if r.get("tier") == t]
        acc += len(g)
        if not g:
            print(f"  {t:6s}    0 photos")
            continue
        c = [r["cluster"] for r in g]
        print(f"  {t:6s} {len(g):4d} photos ({100 * len(g) / n:4.1f}%), exact {fmt(boot_ci(c, [r['auto_ok'] for r in g], reps))}")
    hm = [r for r in rs if r.get("tier") in ("high", "medium")]
    if hm:
        c = [r["cluster"] for r in hm]
        print(f"  high or medium: {len(hm)} photos ({100 * len(hm) / n:.1f}%), exact "
              f"{fmt(boot_ci(c, [r['auto_ok'] for r in hm], reps))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--vs", nargs="+", default=[], help="a second model's rows for the same photos")
    ap.add_argument("--kh-splits", default="train,val,test")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--by-type", action="store_true")
    ap.add_argument("--tiers", action="store_true")
    ap.add_argument("--labels", default="A,B")
    a = ap.parse_args()
    smap = source_map()
    ks = set(a.kh_splits.split(","))
    la, lb = a.labels.split(",")
    A = load(a.rows, smap, ks)
    summary(A, a.reps, la, a.by_type)
    if a.tiers:
        tiers(A, a.reps, la)
    if a.vs:
        B = load(a.vs, smap, ks)
        summary(B, a.reps, lb, a.by_type)
        if a.tiers:
            tiers(B, a.reps, lb)
        print(f"paired, {lb} against {la}:")
        paired(A, B, a.reps, la, lb)


if __name__ == "__main__":
    main()
