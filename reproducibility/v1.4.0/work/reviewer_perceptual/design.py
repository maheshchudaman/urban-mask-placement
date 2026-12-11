"""Freeze a score-blind panel from the original placement identifiers."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent / "cohort_rerun/cohort_scores.csv"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
MODELS = {"LaMa": "LaMa-Zoo", "MI-GAN": "MI-GAN-zero-hard"}
COHORTS = ("ADE20K-primary", "ADE20K-holdout", "CamVid")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    locations = defaultdict(dict)
    for r in rows(SOURCE):
        if r["cohort"] in COHORTS and r["pipeline"] == MODELS["LaMa"]:
            group = "ADE20K" if r["cohort"].startswith("ADE20K") else r["group"]
            locations[group].setdefault(r["image"], {})[r["placement"]] = r
    rng = np.random.default_rng(PROTOCOL["sample_seed"])
    assert len(locations["ADE20K"]) == 272
    plan = []
    for group, cases in sorted(locations.items()):
        n = 24 if group == "ADE20K" else 4
        assert len(cases) == (272 if n == 24 else 32)
        for name in sorted(rng.choice(sorted(cases), n, replace=False)):
            for role in ("low", "high"):
                r = cases[name][role]
                x, y = int(r["x"]), int(r["y"])
                assert 0 <= x-16 <= 128 and 0 <= y-16 <= 128
                plan.append(dict(dataset="ADE20K" if n == 24 else "CamVid", cohort=r["cohort"],
                                 group=r["group"], image=name, placement=role, x=x, y=y,
                                 left=x-16, top=y-16, right=x+112, bottom=y+112))
    target = HERE / "placements.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, plan[0].keys())
        writer.writeheader()
        writer.writerows(plan)
    assert len(plan) == 80
    (HERE / "design_sha256.json").write_text(json.dumps({
        "placements.csv": digest(target), "protocol.json": digest(HERE / "protocol.json")}, indent=2)+"\n")
    print(len(plan), "placements frozen", flush=True)


if __name__ == "__main__":
    main()
