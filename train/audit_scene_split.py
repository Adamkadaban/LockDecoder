"""Check the current synthetic split for camera views shared across the split.

Usage: .venv/bin/python train/audit_scene_split.py [render_directory]
Exit 1 if there is known overlap or missing scene metadata.
"""
import argparse
import json
from pathlib import Path

from common import is_val


def audit(root: Path):
    train_scenes = set()
    validation_scenes = []
    missing = {"train": 0, "validation": 0}
    counts = dict.fromkeys(missing, 0)
    for path in root.glob("*.json"):
        split = "validation" if is_val(int(path.stem)) else "train"
        counts[split] += 1
        scene = json.loads(path.read_bytes()).get("scene_idx")
        if scene is None:
            missing[split] += 1
        elif split == "validation":
            validation_scenes.append(scene)
        else:
            train_scenes.add(scene)
    if not all(counts.values()):
        raise ValueError(f"{root}: expected both splits; found {counts}")
    overlap = sum(scene in train_scenes for scene in validation_scenes)
    return counts, missing, overlap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "data/synth/v1"
    parser.add_argument("root", nargs="?", type=Path, default=default)
    counts, missing, overlap = audit(parser.parse_args().root)
    print(f"Validation images with a known training-split sibling: {overlap}/{counts['validation']}")
    print(f"Missing scene IDs: {missing['train']} train, {missing['validation']} validation")
    raise SystemExit(1 if overlap or any(missing.values()) else 0)
