"""Reproduce the eligibility and three-location sensitivity tables from saved scores."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from design import HERE, ROLES, digest, rows, write
from infer import PIPELINES

PAIRS = tuple(combinations(range(3), 2))


def estimate(values, draws):
    return dict(mean=float(np.mean(values)), ci95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def summary(out):
    frozen = json.loads((HERE / "design_hashes.json").read_text())
    assert all(digest(HERE / path) == sha for path, sha in frozen.items())
    settings = json.loads((HERE / "protocol.json").read_text())
    design = rows(HERE / "placements.csv")
    expected = {(r["image"], r["role"]): r for r in design}
    assert len(expected) == 180
    groups = defaultdict(list)
    for r in design:
        if r["role"] == "lower":
            groups[r["scene"]].append(r["image"])
    assert list(groups) == settings["scene_strata"] and {len(s) for s in groups.values()} == {6}
    order = [image for stems in groups.values() for image in stems]
    rng = np.random.default_rng(settings["bootstrap_seed"])
    draws = np.concatenate([rng.integers(i, i+6, size=(10000, 6)) for i in range(0, 60, 6)], axis=1)
    result = {"images": len(order), "images_per_scene": 6, "locations": len(design), "models": {}}
    key_fields = ("boundary_mae", "interior_mae", "hole_mae")
    score_planes = {}
    paired = {}
    combined_scores = []
    for model, pipeline in PIPELINES.items():
        with (HERE / f"scores_{model}.jsonl").open() as stream:
            all_rows = [json.loads(line) for line in stream]
        actual = {(r["image"], r["role"]): r for r in all_rows}
        assert len(actual) == len(all_rows) == len(expected) and expected.keys() == actual.keys()
        for key, r in actual.items():
            assert all(r[k] == v for k, v in expected[key].items())
            assert r["placement_sha256"] == frozen["placements.csv"]
            assert r["model"] == model and r["pipeline"] == pipeline
            assert (r["intra_threads"], r["inter_threads"]) == (4, 1)
            assert abs(r["hole_mae"] - (2816*r["boundary_mae"]+6400*r["interior_mae"])/9216) < 2e-7
        combined_scores.extend(all_rows)
        scores = 100 * np.array([[[actual[i, role][f] for f in key_fields] for role in ROLES] for i in order])
        score_planes[model] = scores[:, :, 0]
        contrasts = np.stack([scores[:, b, :] - scores[:, a, :] for a, b in PAIRS], axis=1)
        paired[model] = contrasts
        magnitude = np.abs(contrasts[:, :, 0])
        adjacent = magnitude[:, [0, 2]]
        models = result["models"][model] = {
            "signed_95": {f"{ROLES[b]}_minus_{ROLES[a]}": {metric: estimate(contrasts[:, j, k], draws)
                            for k, metric in enumerate(key_fields)} for j, (a, b) in enumerate(PAIRS)},
            "magnitude_ge_1": estimate(100 * (magnitude >= 1).mean(axis=1), draws),
            "magnitude_ge_2": estimate(100 * (magnitude >= 2).mean(axis=1), draws),
            "any_ge_1": estimate(100 * (magnitude >= 1).any(axis=1), draws),
            "adjacent_mean_absolute": estimate(adjacent.mean(axis=1), draws),
            "pairs_ge_1": int(np.sum(magnitude >= 1)),
            "pairs_ge_2": int(np.sum(magnitude >= 2)),
            "images_any_ge_1": int(np.sum((magnitude >= 1).any(axis=1))),
            "positive_upper_minus_lower": int(np.sum(contrasts[:, 1, 0] > 0)),
        }
        models["by_scene"] = [
            dict(scene=scene, n=len(stems),
                 mean_upper_minus_lower=float(contrasts[i:i+6, 1, 0].mean()),
                 pairs_ge_1=int(np.sum(magnitude[i:i+6] >= 1)))
            for i, (scene, stems) in zip(range(0, 60, 6), groups.items())
        ]

    transition = 100 * np.array([[float(expected[i, role]["transition_rate"]) for role in ROLES] for i in order])
    top = transition[:, 2] - transition[:, 0]
    model_gap = score_planes["LaMa"] - score_planes["MI-GAN"]
    result.update({
        "runtime": sorted({r["runtime"] for r in combined_scores}),
        "sample_pair_count": len(order) * len(PAIRS),
        "upper_minus_lower_transition_median_pp": float(np.median(top)),
        "upper_minus_lower_transition_mean_pp": float(top.mean()),
        "upper_minus_lower_gap_under_3pp": int(np.sum(top < 3)),
        "any_transition_tie": int(np.sum((np.diff(transition, axis=1) == 0).any(axis=1))),
        "three_way_transition_tie": int(np.sum(top == 0)),
        "three_placement_rank_reversals": int(np.sum((model_gap.min(axis=1) < 0) & (model_gap.max(axis=1) > 0))),
        "lama_wins_by_placement": int(np.sum(model_gap < 0)),
        "migan_wins_by_placement": int(np.sum(model_gap > 0)),
        "model_ties_by_placement": int(np.sum(model_gap == 0)),
    })
    pairs = []
    for i, image in enumerate(order):
        for j, (a, b) in enumerate(PAIRS):
            pairs.append(dict(
                scene=expected[image, ROLES[a]]["scene"], image=image,
                lesser_role=ROLES[a], greater_role=ROLES[b], transition_gap_pp=transition[i, b]-transition[i, a],
                lama_boundary_delta_points=paired["LaMa"][i, j, 0],
                migan_boundary_delta_points=paired["MI-GAN"][i, j, 0],
            ))
    write(HERE / "scored_placements.csv", combined_scores)
    write(HERE / "pairwise_scores.csv", pairs)
    (HERE / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    write_tables(result, out)
    return result


def write_tables(result, out):
    import csv

    def row(path, data):
        with (out / path).open("w", newline="") as stream:
            csv.writer(stream).writerows(data)

    eligibility = rows(HERE / "ade20k_eligibility_by_scene.csv")
    observed = rows(HERE / "ade20k_eligibility.csv")
    scene_display = {
        "alley": "Alley", "apartment_building_outdoor": "Apartment exterior",
        "building_facade": "Building façade", "highway": "Highway", "parking_lot": "Parking lot",
        "plaza": "Plaza", "roundabout": "Roundabout", "skyscraper": "Skyscraper", "street": "Street",
    }
    count = Counter((r["scene"], r["original_cohort"]) for r in observed)

    def cells(name, n, eligible, primary, holdout):
        return [name, str(n), str(eligible), f"{100*eligible/n:.1f}%", str(primary), str(holdout)]

    table = [["Scene", "Candidates", "Eligible", "Eligible (%)", "Primary", "Held out"]]
    for r in eligibility:
        s = r["scene"]
        table.append(cells(scene_display[s], int(r["candidates"]), int(r["eligible"]),
                           count[s, "ADE20K-primary"], count[s, "ADE20K-holdout"]))
    table.append(cells("All nine scenes", len(observed), sum(int(r["eligible"]) for r in eligibility),
                       sum(n for (_, c), n in count.items() if c == "ADE20K-primary"),
                       sum(n for (_, c), n in count.items() if c == "ADE20K-holdout")))
    row("table_11.csv", table)

    def display(d, digits=2):
        low, high = d["ci95"]
        return f'{d["mean"]:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})'.replace("-", "−")

    table = [["Boundary MAE measure", "LaMa", "MI-GAN"]]
    for k, label in (
        ("middle_minus_lower", "Middle − lower (points)"),
        ("upper_minus_middle", "Upper − middle (points)"),
        ("upper_minus_lower", "Upper − lower (points)"),
    ):
        table.append([label, *(display(result["models"][m]["signed_95"][k]["boundary_mae"]) for m in PIPELINES)])
    for k, label, digits in (
        ("adjacent_mean_absolute", "Mean absolute adjacent change (points)", 2),
        ("magnitude_ge_1", "All sampled pairs with ≥1 point change (%)", 1),
        ("magnitude_ge_2", "All sampled pairs with ≥2 points change (%)", 1),
        ("any_ge_1", "Images with ≥1 point change on any pair (%)", 1),
    ):
        table.append([label, *(display(result["models"][m][k], digits) for m in PIPELINES)])
    row("table_12.csv", table)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    summary(out)
