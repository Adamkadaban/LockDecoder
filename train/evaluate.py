"""Read labelled key photos and score the readings, with the key type given and without.

usage: python evaluate.py SET... [--out DIR] [--misses DIR] [--vs ROWS] [--n N] [--every] [--procs N]

A SET is a folder of photos named FAMILY_BITTING[_anything].jpg (KW1_25341_kitchen.jpg; family ids as in
engine/catalog.json, dashes between the depths where one has two digits: SA_1-10-3-5-2-7), a folder of renders
(those held out of training; with --every all of them, for sets never trained on), or `keynet` (its evaluation keys).
The models are pipeline.py's, or LD_LOCATOR, LD_READER, LD_RULER and LD_KEYTYPE.

Intervals resample sources, not photos: several photos of one key say little more than one. --out keeps one line
per photo (rows.jsonl) and what was measured on each, for fit_rank.py (DIR/given, DIR/auto) and export_parity.py.
--misses draws the photos misread with their type given: the traced edge, the reading (red) and the true cuts (blue).
--vs compares with the rows of an earlier run.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from math import comb
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import decode as D  # noqa: E402
from common import list_samples, warp_crop  # noqa: E402
from fit_rank import source  # noqa: E402
from pipeline import Pipeline, bh_to_crop, save_cache  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FAMILY = {f.id: f for f in D.FAMILIES}


def label(name):
    """(family, bitting) in a photo's name, or None."""
    part = Path(name).stem.split("_")
    if len(part) < 2 or part[0] not in FAMILY or not part[1].replace("-", "").isdigit():
        return None
    return part[0], [int(c) for c in (part[1].split("-") if "-" in part[1] else part[1])]


def drawn_to_catalog(lab):
    """Whether a render's key has the catalog's blade and cut heights (within 1%) and, if its cuts are placed from the tip,
    a nose. The catalog was corrected in these for some types after the older renders were made."""
    f, spec = next(f for f in D.CATALOG if f["id"] == lab["family"]), lab.get("spec")
    if not spec:
        return True
    blade = spec["blade_h"] / lab.get("tall", 1)  # some blanks are taller on purpose
    return all(abs(v / 25.4 / f[k] - 1) < 0.01 for k, v in (("blade_h", blade), ("root0", spec["root0"]))) and ("nose" not in f or "tip_x" in lab)


def items(where, every=False):
    """(name, photo, family, bitting) of a set."""
    if where == "keynet":
        for k in json.loads((ROOT / "data/keynet/meta.json").read_text()):
            if k["split"] == "val":
                for side in ("obverse", "reverse"):
                    yield f"{k['id']:03d}_{side}", ROOT / f"data/keynet/png/{k['id']:03d}_{side}.png", "SC1", k["bitting"]
    elif any(Path(where).glob("*.json")):
        for f in sorted(Path(where).glob("*.json")) if every else list_samples(where, "val"):
            lab = json.loads(f.read_text())
            if lab.get("family") in FAMILY and drawn_to_catalog(lab):
                yield f.stem, f.with_suffix(".jpg"), lab["family"], lab["bitting"]
    else:
        for f in sorted(Path(where).iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and label(f.name):
                yield f.stem, f, *label(f.name)


def load(f):
    return cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(f)).convert("RGB")), cv2.COLOR_RGB2BGR)


def lean(o):
    return {k: v for k, v in o.items() if k not in ("crop", "prob", "far")}


def read(P, todo, pool, ahead=12):
    """Pipeline.run for many photos, with the key type given and without, decoding on several cores: {(name, given):
    (what was measured, first reading)}."""
    out, busy = {}, {}
    waiting = ((name, photo, family, given) for name, photo, family, _ in todo for given in (True, False))

    def go(key, steps, family, results=None):
        try:
            busy[key] = steps, family, pool.apply_async(Pipeline.decode, (lean(steps.send(results)), family))
        except StopIteration as end:
            r = end.value["results"]
            out[key] = lean(end.value), dict(family=r[0]["family"], codes=[int(c) for c in r[0]["codes"]], p=D.probability(r), tier=D.confidence(r),
                                             **{k: r[0][k] for k in ("stations", "view", "unit", "chart", "beta", "gamma")}) if r else None
    while True:
        while len(busy) < ahead and (job := next(waiting, None)):
            name, photo, family, given = job
            go((name, given), P.steps(load(photo), family if given else None), family if given else None)
        if not busy:
            return out
        done = [k for k, v in busy.items() if v[2].ready()]
        for k in done:
            steps, family, r = busy.pop(k)
            go(k, steps, family, r.get())
        if not done:
            time.sleep(0.005)


def interval(groups, ok, reps=10000):
    """Share of ok, with a 95% interval that resamples groups."""
    ids = {g: i for i, g in enumerate(sorted(set(groups)))}
    at = np.array([ids[g] for g in groups])
    k, n = np.bincount(at, np.array(ok, float), len(ids)), np.bincount(at, minlength=len(ids))
    w = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=reps)
    lo, hi = np.percentile((w @ k) / np.maximum(w @ n, 1), [2.5, 97.5])
    return f"{k.sum() / n.sum():6.1%} ({lo:.0%} to {hi:.0%})"


def report(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r)
    print(f"{'type':6s} {'photos':>6s} {'sources':>7s}   {'automatic':>10s} {'type given':>10s} {'type right':>10s}")
    for f, q in sorted(by.items(), key=lambda v: -len(v[1])):
        print(f"{f:6s} {len(q):6d} {len({r['source'] for r in q}):7d}   " + " ".join(f"{np.mean([r[k] for r in q]):10.1%}" for k in ("auto_ok", "given_ok", "type_ok")))
    groups = [r["source"] for r in rows]
    print(f"all {len(rows)} photos, {len(set(groups))} sources: automatic {interval(groups, [r['auto_ok'] for r in rows])}, "
          f"type given {interval(groups, [r['given_ok'] for r in rows])}")
    for t in ("high", "medium", "low"):
        q = [r for r in rows if r["tier"] == t]
        print(f"   {t} confidence: {len(q)} photos" + (f", automatic exact in {np.mean([r['auto_ok'] for r in q]):.0%}" if q else ""))


def compare(rows, old):
    """Photos only one of two runs reads, with the exact McNemar probability of so lopsided a split by chance."""
    old = {r["name"]: r for r in old}
    rows = [r for r in rows if r["name"] in old]
    for k, name in (("auto_ok", "automatic"), ("given_ok", "type given")):
        a, b = sum(r[k] and not old[r["name"]][k] for r in rows), sum(old[r["name"]][k] and not r[k] for r in rows)
        p = min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))
        print(f"against the earlier run, {len(rows)} shared photos, {name}: {a} gained, {b} lost (p = {p:.3f})")


def draw(photo, o, r, family, truth):
    if FAMILY[family].stop == "tip" and o.get("tail") is not None:  # read further along the blade
        o = dict(M=o["tail_M"], top=o["tail"][0], bot=o["tail"][1])
    crop = warp_crop(load(photo), o["M"], target=1.0)
    for x, *edge in zip(D.XS, o["top"], o["bot"]):
        for y in edge:
            if np.isfinite(y):
                cv2.circle(crop, tuple(int(v) for v in bh_to_crop(x, y)), 1, (0, 220, 0), -1)
    f = FAMILY[family]
    line = D.blade_frame(o["top"], o["bot"])[2]
    for codes, colour in ((r["codes"], (0, 0, 255)), (truth, (255, 120, 0))):
        for x, c in zip(r["stations"], codes):
            u, y = D.in_crop(r, line, x, r["beta"] + r["gamma"] * f.roots[list(f.codes).index(c)])
            cv2.line(crop, *[tuple(int(v) for v in bh_to_crop(u + s, y)) for s in (-0.05, 0.05)], colour, 2)
    text = f"{family} {''.join(map(str, truth))} read as {''.join(map(str, r['codes']))}"
    cv2.putText(crop, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return crop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--misses", type=Path)
    ap.add_argument("--vs", type=Path)
    ap.add_argument("--n", type=int, default=0, help="only so many photos of each set, evenly spread")
    ap.add_argument("--every", action="store_true", help="all renders of a folder, not only those held out of training")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    pool = Pool(a.procs)  # before the networks: a forked process cannot use the GPU
    P, every = Pipeline(), []
    for where in a.sets:
        todo = list(items(where, a.every))
        todo = todo[::max(1, len(todo) // a.n)][:a.n] if a.n else todo
        got, rows = read(P, todo, pool), []
        for name, photo, family, truth in todo:
            (og, given), (oa, auto) = got[name, True], got[name, False]
            rows.append(dict(name=name, set=Path(where).name, source=name if photo.with_suffix(".json").exists() else source(name), family=family, truth=list(truth),
                             auto=[auto["family"], auto["codes"]] if auto else None, given=given["codes"] if given else None,
                             auto_ok=bool(auto) and auto["family"] == family and auto["codes"] == list(truth), given_ok=bool(given) and given["codes"] == list(truth),
                             type_ok=bool(auto) and auto["family"] == family, p=auto["p"] if auto else 0.0, tier=auto["tier"] if auto else "low"))
            if a.out:
                for mode, o in (("given", og), ("auto", oa)):
                    (a.out / mode).mkdir(parents=True, exist_ok=True)
                    if np.isfinite(o["top"]).any():
                        save_cache(a.out / mode / f"{name}.npz", o, truth, family)
            if a.misses and given and not rows[-1]["given_ok"]:
                a.misses.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(a.misses / f"{name}.jpg"), draw(photo, og, given, family, truth))
        print(f"\n{where}")
        report(rows)
        every += rows
    if a.out:
        (a.out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in every))
    if a.vs:
        compare(every, [json.loads(l) for l in a.vs.read_text().splitlines()])


if __name__ == "__main__":
    main()
