"""Download a held-out set of CC0 Poly Haven HDRIs and surface textures for test renders only.

Names already in data/assets (the training pool) are excluded, so test scenes are lit and
textured by assets the models never saw. The selection is deterministic (sorted names, seeded
shuffle), so it can be reproduced.

usage: python engine/fetch_assets.py [OUT_DIR] [N_HDRI] [N_TEX]
       python engine/fetch_assets.py --manifest data/assets/MANIFEST.txt data/assets
       python engine/fetch_assets.py --extra data/assets_extra [N_HDRI] [N_TEX]
The second form downloads exactly the assets listed in a manifest (one "hdri/NAME" or "tex/NAME" per
line), which is how the training pool and the test pool are reproduced. The third picks a further
training pool (render.py EXTRA_ASSETS=1) disjoint from both, indoor and studio HDRIs first, and
writes its MANIFEST.txt.
"""
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "assets"
API = "https://api.polyhaven.com"
UA = {"User-Agent": "LockDecoder-asset-fetch/1.0"}
# Surfaces a key might plausibly be photographed on.
TEX_CATS = {"floor", "wood", "concrete", "plaster", "fabric", "terrain", "stone", "rock", "tiles", "asphalt",
            "brick", "wall", "metal", "leather", "paper", "carpet", "ground", "sand", "cobblestone"}


def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:
            time.sleep(2 ** i)
    raise RuntimeError(url)


def fetch_hdri(name, dst):
    files = json.loads(get(f"{API}/files/{name}"))
    dst.write_bytes(get(files["hdri"]["1k"]["hdr"]["url"]))


def fetch_tex(name, out):
    files = json.loads(get(f"{API}/files/{name}"))
    (out / f"{name}_diff.jpg").write_bytes(get(files["Diffuse"]["1k"]["jpg"]["url"]))
    rough = files.get("Rough", {}).get("1k", {}).get("jpg", {}).get("url")
    if rough:
        (out / f"{name}_rough.jpg").write_bytes(get(rough))


def from_manifest(manifest, out):
    (out / "hdri").mkdir(parents=True, exist_ok=True)
    (out / "tex").mkdir(parents=True, exist_ok=True)
    for line in Path(manifest).read_text().split():
        kind, name = line.split("/", 1)
        if kind == "hdri" and not (out / "hdri" / f"{name}.hdr").exists():
            fetch_hdri(name, out / "hdri" / f"{name}.hdr")
        elif kind == "tex" and not (out / "tex" / f"{name}_diff.jpg").exists():
            try:
                fetch_tex(name, out / "tex")
            except KeyError:  # no 1k diffuse map
                print("skipped", name)
        else:
            continue
        time.sleep(0.3)
    print("done", out)


def extra(out, n_hdri, n_tex):
    used = {line for m in (TRAIN / "MANIFEST.txt", ROOT / "data/assets_test/MANIFEST.txt") for line in m.read_text().split()}
    hdris = json.loads(get(f"{API}/assets?t=hdris"))
    cand = sorted(k for k in hdris if f"hdri/{k}" not in used)
    random.Random(11).shuffle(cand)
    cand.sort(key=lambda k: not ({"indoor", "studio"} & set(hdris[k].get("categories", []))))  # stable: indoor first
    texs = json.loads(get(f"{API}/assets?t=textures"))
    tcand = sorted(k for k, v in texs.items() if f"tex/{k}" not in used and TEX_CATS & set(v.get("categories", [])))
    random.Random(11).shuffle(tcand)
    names = [f"hdri/{k}" for k in cand[:n_hdri]] + [f"tex/{k}" for k in tcand[:n_tex]]
    out.mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.txt").write_text("\n".join(names) + "\n")
    (out / "SOURCE.txt").write_text("CC0 assets from https://polyhaven.com, disjoint from data/assets and "
                                    "data/assets_test; an extra training pool (render.py EXTRA_ASSETS=1).\n")
    from_manifest(out / "MANIFEST.txt", out)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--extra":
        a = sys.argv[2:]
        return extra(Path(a[0]), int(a[1]) if len(a) > 1 else 300, int(a[2]) if len(a) > 2 else 500)
    if len(sys.argv) > 2 and sys.argv[1] == "--manifest":
        return from_manifest(sys.argv[2], Path(sys.argv[3]) if len(sys.argv) > 3 else Path(sys.argv[2]).parent)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "assets_test"
    n_hdri = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    n_tex = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    (out / "hdri").mkdir(parents=True, exist_ok=True)
    (out / "tex").mkdir(parents=True, exist_ok=True)
    used_h = {p.stem for p in (TRAIN / "hdri").glob("*.hdr")}
    used_t = {p.name[: -len("_diff.jpg")] for p in (TRAIN / "tex").glob("*_diff.jpg")}

    hdris = json.loads(get(f"{API}/assets?t=hdris"))
    cand = sorted(k for k in hdris if k not in used_h)
    random.Random(7).shuffle(cand)
    picked = []
    for name in cand:
        if len(picked) >= n_hdri:
            break
        dst = out / "hdri" / f"{name}.hdr"
        if not dst.exists():
            files = json.loads(get(f"{API}/files/{name}"))
            dst.write_bytes(get(files["hdri"]["1k"]["hdr"]["url"]))
            time.sleep(0.3)
        picked.append(name)
    print("hdri", len(picked), flush=True)

    texs = json.loads(get(f"{API}/assets?t=textures"))
    cand = sorted(k for k, v in texs.items() if k not in used_t and TEX_CATS & set(v.get("categories", [])))
    random.Random(7).shuffle(cand)
    got = 0
    for name in cand:
        if got >= n_tex:
            break
        dd, dr = out / "tex" / f"{name}_diff.jpg", out / "tex" / f"{name}_rough.jpg"
        if not dd.exists():
            files = json.loads(get(f"{API}/files/{name}"))
            try:
                diff = files["Diffuse"]["1k"]["jpg"]["url"]
            except KeyError:
                continue
            dd.write_bytes(get(diff))
            rough = files.get("Rough", {}).get("1k", {}).get("jpg", {}).get("url")
            if rough:
                dr.write_bytes(get(rough))
            time.sleep(0.3)
        got += 1
    print("tex", got, flush=True)
    (out / "SOURCE.txt").write_text("CC0 assets from https://polyhaven.com, disjoint from data/assets; "
                                    "fetched by engine/fetch_assets.py for test renders only.\n")


if __name__ == "__main__":
    main()
