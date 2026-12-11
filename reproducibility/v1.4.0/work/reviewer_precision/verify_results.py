"""Cross-check frozen per-anchor contrasts and bootstrap endpoints."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

source = Path(sys.argv[1])
with (source / "matched_precision_per_image.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
summary = json.loads((source / "matched_precision_summary.json").read_text())
groups = defaultdict(list)
for row in rows:
    k = row["dataset"], row["model"], row["variant"]
    groups[k].append(row)
    assert row["variant"] != "single draw" or row["reference_count"] == "1"
    for endpoint in ("signed", "magnitude"):
        assert math.isclose(float(row[f"{endpoint}_contrast"]),
                            float(row[f"guided_{endpoint}" if endpoint == "magnitude" else "guided_signed_change"])
                            - float(row[f"reference_{endpoint}" if endpoint == "magnitude" else "reference_signed_change"]),
                            abs_tol=1e-12)
assert len(rows) == 256 and len(groups) == 8

for (dataset, model, variant), observations in groups.items():
    count = summary[dataset]["n"]
    assert count == len(observations) == len({r["image"] for r in observations})
    if dataset == "BDD100K":
        assert len({r["group"] for r in observations}) == count
        strata = [list(range(count))]
    else:
        unique = list(dict.fromkeys(r["group"] for r in observations))
        strata = [[i for i, r in enumerate(observations) if r["group"] == scene] for scene in unique]
    rng = np.random.default_rng(6340430 + (dataset == "BDD100K"))
    arrays = [rng.choice(stratum, size=(10_000, len(stratum)), replace=True) for stratum in strata]
    for endpoint in ("signed", "magnitude"):
        values = [float(r[f"{endpoint}_contrast"]) for r in observations]
        obs = summary[dataset]["models"][model][variant][endpoint]
        assert math.isclose(math.fsum(values) / count, obs["mean"], abs_tol=1e-12)
        totals = [math.fsum(values[i] for stratum in draws for i in stratum) / count for draws in zip(*arrays)]
        sorted_totals = sorted(totals)
        for key, p in (("low", 0.025), ("high", 0.975)):
            index = p*(len(totals)-1)
            left, right = math.floor(index), math.ceil(index)
            percentile = sorted_totals[left] + (index-left)*(sorted_totals[right]-sorted_totals[left])
            assert abs(percentile - obs[key]) < 1e-12
print(f"Verified exact per-anchor contrasts and percentile limits across {len(groups)*2} endpoint comparisons.")
