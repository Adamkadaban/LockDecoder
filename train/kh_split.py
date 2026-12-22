"""Split of the labelled evaluation photos (data/keyharvest/manifest.jsonl, not published), used by
eval_report.py. Every record sharing a source (video, post or listing), key ID, stated key (type and
bitting) or photo hash is in one split, so no source spans two splits."""
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent.parent / "data/keyharvest/manifest.jsonl"


def split_groups(rows):
    """Set r["split"] to train, val or test for each manifest row (about 60/20/20 by group hash)."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    def key(r):
        return "k:" + r["family"] + ":" + "".join(map(str, r["bitting"]))

    for r in rows:
        union(key(r), "p:" + r["phash"])
        union(key(r), "id:" + r["key_id"])
        if r.get("source"):
            union(key(r), "s:" + r["source"])
    for r in rows:
        h = int(hashlib.sha1(find(key(r)).encode()).hexdigest(), 16) % 10
        r["split"] = "train" if h < 6 else "val" if h < 8 else "test"
    return rows


def load(path=MANIFEST):
    """Manifest rows with their split; none when the manifest is not on this machine."""
    if not Path(path).exists():
        return []
    return split_groups([json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()])
