"""Independently verify the ranking comparisons and their supporting rows."""
from collections import defaultdict
from decimal import Decimal
from itertools import product
import json
from pathlib import Path
import sys

from analyze import records

source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
summary = json.loads((source / "ranking_summary.json").read_text())
grouped = defaultdict(lambda: defaultdict(list))
for row in records(source / "ranking_per_placement.csv"):
    gap = 100 * (Decimal(row["first_mae"]) - Decimal(row["second_mae"]))
    assert abs(gap - Decimal(row["gap_scaled"])) < Decimal("0.000000000001")
    assert ((gap > 0) - (gap < 0)) == int(row["sign"])
    grouped[row["panel"], row["first"] + " − " + row["second"], row["endpoint"]][row["image"]].append(gap)

for (panel, pair, endpoint), records_by_image in grouped.items():
    values = list(records_by_image.values())
    observed = summary[panel][pair][endpoint]
    lower = sum(min(v) for v in values) / len(values)
    upper = sum(max(v) for v in values) / len(values)
    sampled = values[:3]
    enumerated = [sum(a) for a in product(*sampled)]
    assert min(enumerated) == sum(min(a) for a in sampled)
    assert max(enumerated) == sum(max(a) for a in sampled)
    assert abs(float(lower) - observed["lower"]) < 1e-12
    assert abs(float(upper) - observed["upper"]) < 1e-12
    assert len(values) == observed["n"]
    assert sum(map(len, values)) == observed["masks"]
    assert sum(min(a) < 0 < max(a) for a in values) == observed["reversals"]
    assert sum(min(a) <= -1 and max(a) >= 1 for a in values) == observed["margin_reversals"]
    assert sum(0 in a for a in values) == observed["image_ties"]
print(f"Verified bounds, denominators, signs, margin counts and ties for {len(grouped)} panel/pair/endpoint combinations.")
