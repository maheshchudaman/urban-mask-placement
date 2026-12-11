"""Retrieve pinned, ordered BDD100K validation keyframes and masks."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = "liqijia/BDD100K-Semantic-Segmentation"
REV = "5f8a56d4461118f504dc0b7a0504a232689e4acb"
SEED = 6340429


def listing():
    source = json.loads((HERE / "bdd_repo.json").read_text())
    assert source["sha"] == REV
    files = [v["rfilename"] for v in source["siblings"]]
    images = {Path(f).stem: f for f in files if "images_10k/10k/val/" in f and f.endswith(".jpg")}
    masks = {Path(f).stem.removesuffix("_train_id"): f for f in files if "seg_maps/labels/val/" in f and f.endswith(".png")}
    assert len(images) == len(masks) == 1000 and images.keys() == masks.keys()
    return [(str(video), images[video], masks[video]) for video in np.random.default_rng(SEED).permutation(sorted(images))]


def fetch(task):
    order, (video, image, mask) = task
    digests = []
    for suffix, source in ((".jpg", image), (".png", mask)):
        output = HERE / "bdd" / (video + suffix)
        if not output.exists():
            with urlopen(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{source}", timeout=30) as stream:
                contents = stream.read()
            output.write_bytes(contents)
        digests.append(hashlib.sha256(output.read_bytes()).hexdigest())
    return (order, video, image, mask, *digests)


if __name__ == "__main__":
    (HERE / "bdd").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=10) as executor:
        result = list(executor.map(fetch, enumerate(listing()[:int(sys.argv[1])])))
    with (HERE / "bdd_manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("order", "video", "rgb_path", "label_path", "rgb_sha256", "label_sha256"))
        writer.writerows(result)
    print(f"Fetched {len(result)} BDD100K keyframes and class-label masks.", flush=True)
