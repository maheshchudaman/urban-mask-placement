"""Freeze matched records before checkpoint inference."""
import argparse
import csv
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "work/reviewer_triplets"))
from rebuild_triplets import find, geometry, ADE, original

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
DATASETS = ("ADE20K", "BDD100K")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, items):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, items[0].keys())
        writer.writeheader()
        writer.writerows(items)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def bdd_manifest():
    return {r["video"]: r for r in rows(HERE / "bdd_manifest.csv")}


def load_bdd(name):
    folder = HERE / "bdd"
    rgb_path, label_path = (folder / (name + suffix) for suffix in (".jpg", ".png"))
    expected = bdd_manifest()[name]
    assert file_hash(rgb_path) == expected["rgb_sha256"] and file_hash(label_path) == expected["label_sha256"]
    with Image.open(rgb_path) as source:
        img = source.convert("RGB")
    with Image.open(label_path) as source:
        label = source.copy()
    assert img.size == label.size
    width, height = img.size
    side = min(width, height)
    x, y = (width-side)//2, (height-side)//2
    crop = (x, y, x+side, y+side)
    image_array = np.asarray(img.crop(crop).resize((256, 256), Image.Resampling.BILINEAR))
    raw = np.asarray(label.crop(crop).resize((256, 256), Image.Resampling.NEAREST), dtype=np.int16)
    assert raw.ndim == 2 and np.isin(raw, [*range(19), 255]).all()
    return image_array, np.where(raw == 255, 0, raw+1)


def get_pair(dataset, name):
    return original.load_pair(ADE, name) if dataset == "ADE20K" else load_bdd(name)


def selection(dataset):
    if dataset == "BDD100K":
        manifest = rows(HERE / "bdd_manifest.csv")
        return [(r["video"], r["video"], int(r["order"])) for r in manifest], 24
    source = ROOT / "work/reviewer_non_extreme"
    scenes = json.loads((source / "protocol.json").read_text())["scene_strata"]
    used = {r["image"] for r in rows(source / "placements.csv")}
    listed = [tuple(line.split()) for line in (ADE / "sceneCategories.txt").read_text().splitlines()]
    rng = np.random.default_rng(PROTOCOL["ade_seed"])
    ids = []
    for scene in scenes:
        names = sorted(name for name, label in listed if label == scene and
                       name.startswith("ADE_val_") and name not in used)
        ids.extend((name, scene, i) for i, name in enumerate(rng.permutation(names)))
    return ids, 8


def main(dataset):
    ids, target = selection(dataset)
    selected = {}
    screened = []
    placements = []
    for name, group, order in ids:
        stratum = group if dataset == "ADE20K" else dataset
        count = selected.get(stratum, 0)
        if count >= target:
            continue
        rgb, labels = get_pair(dataset, name)
        case = find(rgb, labels, name)
        screened.append(dict(dataset=dataset, image=name, group=group, order=order, eligible=int(case is not None)))
        if case is None:
            continue
        masks, anchor, guided, draw, pool, _ = case
        selected[stratum] = count + 1
        for role, index in [("anchor", anchor), ("guided", guided), *[("reference", int(i)) for i in pool]]:
            x, y, edges, rate, _ = masks[index]
            placements.append(dict(dataset=dataset, image=name, group=group, x=x, y=y, role=role,
                                   candidate_index=index, original_draw=int(index == draw),
                                   valid_pairs=edges, transition_fraction=rate,
                                   **geometry(masks[anchor], masks[index])))
    assert placements
    if dataset == "BDD100K":
        assert selected[dataset] == target, selected
    manifest = {}
    for stage, records in (("screening", screened), ("placements", placements)):
        f = HERE / f"{dataset}_{stage}.csv"
        write(f, records)
        manifest[f.name] = file_hash(f)
    (HERE / f"{dataset}_frozen.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(dataset, len(screened), sum(selected.values()), len(placements), manifest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    main(parser.parse_args().dataset)
