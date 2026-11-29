"""Independently check pairing, mask coordinates and reported means."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def verify(folder):
    with (folder / "per_image.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    report = json.loads((folder / "summary.json").read_text())
    assert len(rows) == report["total_inferences"] == 4 * report["evaluated_images"]
    grouped = defaultdict(dict)
    placements = {}
    for row in rows:
        x, y, side = map(int, (row["x"], row["y"], row["mask_side"]))
        assert side == report["mask_side"] == 96
        assert x in range(16, 145, 16) and y in range(16, 145, 16)
        assert 346 <= int(row["valid_edges"]) <= 384
        assert all(0 <= float(row[k]) <= 1 for k in
                   ("transition_rate", "boundary_mae", "interior_mae", "hole_mae"))
        interior_fraction = ((side - 16) / side) ** 2
        combined = (float(row["boundary_mae"]) * (1 - interior_fraction)
                    + float(row["interior_mae"]) * interior_fraction)
        assert math.isclose(combined, float(row["hole_mae"]), abs_tol=1e-7)
        key = row["image"], row["placement"]
        sig = tuple(row[key] for key in ("x", "y", "scene", "transition_rate"))
        assert placements.setdefault(key, sig) == sig
        pair = grouped[row["model"], row["image"]]
        assert row["placement"] not in pair
        pair[row["placement"]] = row
    assert len(placements) == 2 * report["evaluated_images"]
    assert len(grouped) == 2 * report["evaluated_images"]
    for pair in grouped.values():
        assert set(pair) == {"low", "high"}
        assert float(pair["high"]["transition_rate"]) - float(pair["low"]["transition_rate"]) >= 0.03
    for model, metrics in report["results"].items():
        pairs = [pair for (name, _), pair in grouped.items() if name == model]
        for metric, values in metrics.items():
            delta = []
            for condition in ("low", "high"):
                actual = mean(float(pair[condition][metric]) for pair in pairs)
                assert math.isclose(actual, values[condition], abs_tol=1e-12)
            for pair in pairs:
                delta.append(float(pair["high"][metric]) - float(pair["low"][metric]))
            assert math.isclose(mean(delta), values["delta"], abs_tol=1e-12)
            assert math.isclose(mean(value > 0 for value in delta), values["fraction_higher"])
    return placements


if __name__ == "__main__":
    primary = verify(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        sensitivity = verify(Path(sys.argv[2]))
        assert sensitivity == {key: primary[key] for key in sensitivity}
    print("Record counts, paired mask coordinates, metric aggregation and means verified.")
