"""Freeze ADE20K eligibility and a response-blind triplet for each held-out image."""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "work/cohort_rerun"))
from rerun import ARCHIVES, study

PROTOCOL = HERE / "protocol.json"
DATASET = ROOT / "ADEChallengeData2016"
GRID = [(x, y) for y in range(16, 145, 16) for x in range(16, 145, 16)]
ROLES = ("lower", "middle", "upper")


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def positions(labels):
    valid = []
    for x, y in GRID:
        pairs = study.perimeter(labels, y, x)
        counted = [(a, b, (a > 0) & (b > 0)) for a, b in pairs]
        size = sum(int(np.count_nonzero(ok)) for _, _, ok in counted)
        if size >= 346:
            different = sum(int(np.count_nonzero(ok & (a != b))) for a, b, ok in counted)
            valid.append((x, y, size, different))
    return valid


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    protocol = json.loads(PROTOCOL.read_text())
    scenes = protocol["scene_strata"]
    assert scenes == sorted(scenes) and not set(scenes) & study.SCENES
    scene_index = {}
    for name, scene in map(str.split, (DATASET / "sceneCategories.txt").read_text().splitlines()):
        if name.startswith("ADE_val_") and scene in study.SCENES | set(scenes):
            scene_index.setdefault(scene, []).append(name)
    original = {r["image"]: cohort for cohort, path in ARCHIVES.items() if cohort.startswith("ADE20K")
                for r in rows(path)}
    exclusions = []
    eligible = set()
    for scene in sorted(study.SCENES):
        for name in sorted(scene_index[scene]):
            _, labels = study.load_pair(DATASET, name)
            valid = positions(labels)
            scored = [n / d for _, _, d, n in valid]
            gap = max(scored) - min(scored) if valid else 0
            status = "eligible" if gap >= .03 else "gap_under_3pp" if valid else "no_valid_grid_locations"
            if status == "eligible":
                eligible.add(name)
            selected = study.placements(labels, study.SEED + int(name.rsplit("_", 1)[-1]))
            assert bool(selected) == (status == "eligible")
            exclusions.append(dict(scene=scene, image=name, valid_locations=len(valid), eligible_status=status,
                                   extreme_gap_pp=100 * gap, original_cohort=original.get(name, "")))
    assert len(exclusions) == 312 and eligible == set(original)
    write(HERE / "ade20k_eligibility.csv", exclusions)
    summary = []
    for scene in sorted(study.SCENES):
        records = [r for r in exclusions if r["scene"] == scene]
        count = Counter(r["eligible_status"] for r in records)
        summary.append(dict(scene=scene, candidates=len(records), eligible=count["eligible"],
                            no_valid=count["no_valid_grid_locations"], insufficient_gap=count["gap_under_3pp"]))
    write(HERE / "ade20k_eligibility_by_scene.csv", summary)

    sample = []
    screening = []
    rng = np.random.default_rng(protocol["image_seed"])
    for scene in scenes:
        names = sorted(scene_index[scene])
        count = 0
        for order, idx in enumerate(rng.permutation(len(names))):
            name = names[idx]
            assert name not in original
            _, label = study.load_pair(DATASET, name)
            valid = positions(label)
            take = len(valid) >= 3 and count < protocol["images_per_scene"]
            screening.append(dict(scene=scene, image=name, draw_rank=order, valid_locations=len(valid),
                                  selected=int(take)))
            if not take:
                continue
            count += 1
            seed = protocol["placement_seed"] + int(name.rsplit("_", 1)[-1])
            indexes = np.random.default_rng(seed).choice(len(valid), 3, replace=False)
            draw = [(*valid[i], j) for j, i in enumerate(indexes)]
            ordered = sorted(draw, key=lambda r: (Fraction(r[3], r[2]), r[4]))
            for role, (x, y, n, different, draw_order) in zip(ROLES, ordered):
                sample.append(dict(scene=scene, image=name, role=role, spatial_draw=draw_order,
                                   x=x, y=y, valid_edges=n, transition_edges=different,
                                   transition_rate=different / n))
        assert count == protocol["images_per_scene"], (scene, count)
    write(HERE / "screening.csv", screening)
    write(HERE / "placements.csv", sample)
    manifest = {f: digest(HERE / f) for f in ("protocol.json", "ade20k_eligibility.csv",
                                                   "ade20k_eligibility_by_scene.csv", "screening.csv", "placements.csv")}
    (HERE / "design_hashes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Frozen {len(sample)} placements. SHA-256 {manifest['placements.csv']}")


if __name__ == "__main__":
    main()
