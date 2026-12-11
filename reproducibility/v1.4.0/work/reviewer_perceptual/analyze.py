"""Summarize perceptual and pixel-fidelity changes on a frozen common panel."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from design import HERE, PROTOCOL, MODELS, rows

DATASETS = ("ADE20K", "CamVid")
LPIPS = ("lpips_crop_128", "lpips_hole_96")
MAE = "boundary_mae"


def save(path, data):
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(data)


def resample(dataset, group_names):
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"] + DATASETS.index(dataset))
    n = PROTOCOL["bootstrap_replicates"]
    if dataset == "ADE20K":
        return rng.integers(0, len(group_names), (n, len(group_names)))
    groups = defaultdict(list)
    for i, name in enumerate(group_names):
        groups[name].append(i)
    assert all(len(ix) == 4 for ix in groups.values())
    result = []
    for indices in groups.values():
        starts = rng.integers(0, len(indices), (n, 2, 1))
        ranks = (starts + np.arange(2)) % len(indices)
        result.append(np.asarray(indices)[ranks.reshape(n, 4)])
    return np.concatenate(result, axis=1)


def counts(a, b):
    a, b = np.asarray(a), np.asarray(b)
    nonzero = (a != 0) & (b != 0)
    return dict(same=int(np.sum(np.sign(a[nonzero]) == np.sign(b[nonzero]))),
                nonzero=int(np.sum(nonzero)), exact_ties=int(np.sum(~nonzero)))


def contrast(values, draws):
    low, high = np.percentile(values[draws].mean(axis=1), (2.5, 97.5))
    return dict(mean=float(values.mean()), low=float(low), high=float(high))


def cell(obj, digits):
    return f'{obj["mean"]:+.{digits}f} ({obj["low"]:+.{digits}f} to {obj["high"]:+.{digits}f})'.replace("-", "−")


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    plan = rows(HERE / "placements.csv")
    scores = {(r["image"], r["placement"], r["model"]): r for r in rows(HERE / "perceptual_scores.csv")}
    assert len(scores) == 2*len(plan) == 160
    table = [["Cohort", "Checkpoint", "Images / frames", "Δ Boundary MAE", "Δ LPIPS (128)", "Δ LPIPS (96)", "Spearman ρ"]]
    pair_table = [["dataset", "image", "group", "model", "delta_boundary_mae_points", "delta_lpips_crop_128", "delta_lpips_hole_96"]]
    ranking_table = [["dataset", "image", "placement", "lama_minus_migan_boundary_mae_points", "lama_minus_migan_lpips_crop_128", "lama_minus_migan_lpips_hole_96"]]
    panel = {}
    for dataset in DATASETS:
        subset = [r for r in plan if r["dataset"] == dataset]
        sequence_by_image = {r["image"]: r["group"] for r in subset}
        images = list(sequence_by_image)
        draws = resample(dataset, list(sequence_by_image.values()))
        report = {}
        for model in MODELS:
            vectors = []
            for endpoint in (MAE, *LPIPS):
                vectors.append(np.array([float(scores[name, "high", model][endpoint])-
                                         float(scores[name, "low", model][endpoint]) for name in images]))
            vectors[0] *= 100
            for image, a, b, c in zip(images, *vectors):
                pair_table.append([dataset, image, sequence_by_image[image], model, a, b, c])
            summaries = [contrast(x, draws) for x in vectors]
            rho = float(spearmanr(*vectors[:2]).statistic)
            table.append([dataset, model, len(images), cell(summaries[0], 2), cell(summaries[1], 3),
                          cell(summaries[2], 3), f"{rho:+.2f}".replace("-", "−")])
            report[model] = dict(zip((MAE, *LPIPS), summaries), spearman_crop_128=rho,
                                 sign_agreement=counts(*vectors[:2]))
        gaps = np.asarray([[float(scores[r["image"], r["placement"], "LaMa"][metric])-
                            float(scores[r["image"], r["placement"], "MI-GAN"][metric])
                            for metric in (MAE, *LPIPS)] for r in subset])
        gaps[:, 0] *= 100
        for r, values in zip(subset, gaps):
            ranking_table.append([dataset, r["image"], r["placement"], *values])
        panel[dataset] = dict(n=len(images), masks=len(subset), models=report,
                              ranking_agreement=counts(gaps[:, 0], gaps[:, 1]),
                              mae_lama_lower=int(np.sum(gaps[:, 0] < 0)),
                              lpips_lama_lower=int(np.sum(gaps[:, 1] < 0)),
                              mean_lama_minus_migan=[float(x) for x in gaps.mean(axis=0)])
    save(out / "table_15.csv", table)
    save(out / "perceptual_per_image_changes.csv", pair_table)
    save(out / "perceptual_ranking_per_mask.csv", ranking_table)
    (out / "perceptual_summary.json").write_text(json.dumps(panel, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE)
    main(parser.parse_args().out)
