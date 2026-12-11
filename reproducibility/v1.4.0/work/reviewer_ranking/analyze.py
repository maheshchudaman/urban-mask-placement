"""Recompute exact ranking bounds and per-image signs from paired scores."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
MODELS = ("LaMa", "MI-GAN")
PIPES = {"LaMa-Zoo": "LaMa", "MI-GAN-zero-hard": "MI-GAN"}
ARCHIVED = {"LaMa-archived": "LaMa", "MI-GAN-zero-blend": "MI-GAN"}
METRICS = ("boundary_mae", "interior_mae", "hole_mae")
HELD = "ADE20K random held-out"
TRANSFORMER = "ADE20K transformer panel"


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows(rows)


def loc(row):
    return row["image"], int(row["x"]), int(row["y"])


def build_panels():
    scores = records(WORK / "cohort_rerun/cohort_scores.csv")
    fixed = {r["image"]: r["cohort"].replace("-matched", " matched")
             for r in scores if r["cohort"].endswith("-matched")}
    panels = defaultdict(lambda: defaultdict(dict))
    for r in scores:
        model = PIPES.get(r["pipeline"]) or ARCHIVED.get(r["pipeline"])
        if model and r["image"] in fixed:
            # The earlier main-cohort measurement takes precedence when a position recurs.
            name = fixed[r["image"]]
            if r["pipeline"] in ARCHIVED:
                name += " archived"
            panel = panels[name][loc(r)]
            if model not in panel or not r["cohort"].endswith("-matched"):
                panel[model] = (r, "extreme" if r["placement"] in ("low", "high") else "matched")
    for model in MODELS:
        for r in records(WORK / f"reviewer_triplets/alternatives_{model}.csv"):
            panels[fixed[r["image"]]][loc(r)].setdefault(model, (r, "matched alternative"))
    for r in records(WORK / "reviewer_non_extreme/scored_placements.csv"):
        panels[HELD][loc(r)][r["model"]] = (r, r["role"])
    return panels


def transformer_images(held):
    by_scene = defaultdict(set)
    for (name, _, _), scores in held.items():
        by_scene[scores["LaMa"][0]["scene"]].add(name)
    return {name for names in by_scene.values() for name in sorted(names)[:2]}


def detail(panel, first, second, endpoint):
    by_image = defaultdict(list)
    for key, r in sorted(panel.items()):
        gap = 100 * (float(r[first][0][endpoint]) - float(r[second][0][endpoint]))
        by_image[key[0]].append(gap)
    lower = [min(gaps) for gaps in by_image.values()]
    upper = [max(gaps) for gaps in by_image.values()]
    return {
        "n": len(by_image), "masks": len(panel),
        "positions_min": min(map(len, by_image.values())), "positions_max": max(map(len, by_image.values())),
        "mean": mean(mean(gaps) for gaps in by_image.values()),
        "lower": mean(lower), "upper": mean(upper),
        "reversals": sum(lo < 0 < hi for lo, hi in zip(lower, upper)),
        "margin_reversals": sum(lo <= -1 and hi >= 1 for lo, hi in zip(lower, upper)),
        "image_ties": sum(any(g == 0 for g in gaps) for gaps in by_image.values()),
        "position_ties": sum(g == 0 for gaps in by_image.values() for g in gaps),
        "first_wins": sum(g < 0 for gaps in by_image.values() for g in gaps),
        "second_wins": sum(g > 0 for gaps in by_image.values() for g in gaps),
    }


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=HERE)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    panels = build_panels()
    assert len(panels[HELD]) == 180
    keys = {key for key in panels[HELD] if key[0] in transformer_images(panels[HELD])}
    assert len(keys) == 60
    external_models = []
    for model in ("MAT", "MADIN"):
        model_log = HERE / f"{model.lower()}_scores.csv"
        if model_log.exists():
            external_models.append(model)
            model_rows = records(model_log)
            assert {loc(r) for r in model_rows} == keys and len(model_rows) == len(keys)
            for r in model_rows:
                key = loc(r)
                target = panels[TRANSFORMER].setdefault(key, dict(panels[HELD][key]))
                target[model] = (r, r["role"])
    if len(external_models) == 2:
        for values in panels[TRANSFORMER].values():
            for field in ("reference_sha256", "input_sha256"):
                assert values["MAT"][0][field] == values["MADIN"][0][field]
    table = [["Panel", "MAE gap", "Images / masks", "Positions per image", "Mean gap", "Attainable range", "Reversals (≥1 pt)"]]
    details = [["panel", "image", "x", "y", "role", "first", "second",
                "endpoint", "first_mae", "second_mae", "gap_scaled", "sign"]]
    result = {}
    order = ("ADE20K matched", "CamVid matched", "ADE20K matched archived",
             "CamVid matched archived", HELD, TRANSFORMER)
    for name in order:
        if name not in panels:
            continue
        panel = panels[name]
        compare = (*MODELS, *external_models) if name == TRANSFORMER else MODELS
        assert all(set(v) == set(compare) for v in panel.values())
        result[name] = {}
        for first, second in combinations(compare, 2):
            result[name][f"{first} − {second}"] = {}
            for endpoint in METRICS:
                stats = detail(panel, first, second, endpoint)
                result[name][f"{first} − {second}"][endpoint] = stats
                for (image, x, y), scores in sorted(panel.items()):
                    a, b = (float(scores[m][0][endpoint]) for m in (first, second))
                    gap = 100 * (a - b)
                    details.append([name, image, x, y, scores[first][1], first, second, endpoint,
                                    a, b, gap, (gap > 0) - (gap < 0)])
                if endpoint != "boundary_mae":
                    continue
                table.append([name, f"{first} − {second}", f'{stats["n"]} / {stats["masks"]}',
                              f'{stats["positions_min"]}–{stats["positions_max"]}' if stats["positions_min"] != stats["positions_max"] else str(stats["positions_min"]),
                              signed(stats["mean"]), f'{signed(stats["lower"])} to {signed(stats["upper"])}',
                              f'{stats["reversals"]} ({stats["margin_reversals"]})'])
    write(out / "table_13.csv", table)
    write(out / "ranking_per_placement.csv", details)
    (out / "ranking_summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
