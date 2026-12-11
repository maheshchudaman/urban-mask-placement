"""Cross-check each scored pair and both types of metric agreement."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

from design import HERE, rows

out = Path(sys.argv[1])
scores = {(r["image"], r["placement"], r["model"]): r for r in rows(HERE / "perceptual_scores.csv")}
assert len(scores) == 160
report = json.loads((out / "perceptual_summary.json").read_text())


def sign(x):
    return (x > 0) - (x < 0)


changes = defaultdict(list)
for r in rows(out / "perceptual_per_image_changes.csv"):
    low, high = (scores[r["image"], role, r["model"]] for role in ("low", "high"))
    for field, log_field, scale in (("delta_boundary_mae_points", "boundary_mae", 100),
                                    ("delta_lpips_crop_128", "lpips_crop_128", 1),
                                    ("delta_lpips_hole_96", "lpips_hole_96", 1)):
        expected = scale*(float(high[log_field])-float(low[log_field]))
        assert math.isclose(expected, float(r[field]), abs_tol=1e-12)
    changes[r["dataset"], r["model"]].append((float(r["delta_boundary_mae_points"]), float(r["delta_lpips_crop_128"])))
for (dataset, model), values in changes.items():
    assert len(values) == report[dataset]["n"]
    pairs = [(sign(x), sign(y)) for x, y in values if x and y]
    assert report[dataset]["models"][model]["sign_agreement"]["same"] == sum(x == y for x, y in pairs)

rankings = defaultdict(list)
for r in rows(out / "perceptual_ranking_per_mask.csv"):
    first, second = (scores[r["image"], r["placement"], model] for model in ("LaMa", "MI-GAN"))
    a = 100*(float(first["boundary_mae"])-float(second["boundary_mae"]))
    b = float(first["lpips_crop_128"])-float(second["lpips_crop_128"])
    assert math.isclose(a, float(r["lama_minus_migan_boundary_mae_points"]), abs_tol=1e-12)
    assert math.isclose(b, float(r["lama_minus_migan_lpips_crop_128"]), abs_tol=1e-12)
    rankings[r["dataset"]].append((sign(a), sign(b)))
for dataset, values in rankings.items():
    assert len(values) == report[dataset]["masks"]
    assert report[dataset]["ranking_agreement"]["same"] == sum(a == b and a != 0 for a, b in values)
print("Verified the 80 paired placement differences, 80 same-mask checkpoint comparisons and their agreement counts.")
