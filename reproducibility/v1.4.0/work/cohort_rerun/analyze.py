"""Summarize all archived and corrected paired reconstructions and exact ranking bounds."""
from collections import defaultdict
import csv
import json

import numpy as np

from rerun import HERE, jobs

FIELDS = ("boundary_mae", "interior_mae", "hole_mae", "seam_jump_255")
PATHS = ("LaMa-archived", "LaMa-Zoo", "MI-GAN-zero-blend", "MI-GAN-zero-hard")


def block_draws(groups, block, seed):
    rng = np.random.default_rng(seed)
    if block is None:
        return rng.integers(len(groups), size=(10000, len(groups)))
    pieces = []
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        assert len(idx) % block == 0
        starts = rng.integers(len(idx), size=(10000, len(idx) // block, 1))
        pieces.append(idx[((starts + np.arange(block)) % len(idx)).reshape(10000, -1)])
    return np.concatenate(pieces, axis=1)


def ci(values, draws):
    return np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()


def compare(low, high, draws):
    delta = high - low
    result = dict(low_mean=float(low.mean()), high_mean=float(high.mean()),
                  pooled_mean=float((low.mean() + high.mean())/2),
                  high_minus_low=float(delta.mean()), ci95=ci(delta, draws),
                  pct_higher=float(100 * (delta > 0).mean()))
    return result


def ordering(a, b, draws):
    low, high = (a - b).T
    flips = (low * high < 0)
    margin = flips & (np.abs(low) >= 1) & (np.abs(high) >= 1)
    lo, hi = np.minimum(low, high).mean(), np.maximum(low, high).mean()
    return dict(gap_low=float(low.mean()), gap_high=float(high.mean()),
                gap_pooled=float((low.mean()+high.mean())/2),
                gap_pooled_ci95=ci((low+high)/2, draws),
                attainable=[float(lo), float(hi)], flips=int(flips.sum()),
                flip_pct=float(100*flips.mean()), flip_pct_ci95=ci(100*flips, draws),
                lama_wins_by_mask=int(np.sum(low < 0) + np.sum(high < 0)),
                migan_wins_by_mask=int(np.sum(low > 0) + np.sum(high > 0)),
                ties_by_mask=int(np.sum(low == 0) + np.sum(high == 0)),
                ties_at_either_placement=int(np.sum((low == 0) | (high == 0))),
                flips_at_least_1_point_each=int(margin.sum()),
                fixed_cohort_winner="LaMa" if hi < 0 else "MI-GAN" if lo > 0 else None)


def read_scores():
    result = {}
    backend_scores = {"cpu": {}, "mps": {}}
    for path in sorted(HERE.glob("*-*of*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            key = tuple(record["key"])
            if path.name.startswith("LaMa"):
                backend = "mps" if path.name.startswith("LaMa-mps") else "cpu"
                assert key not in backend_scores[backend]
                backend_scores[backend][key] = record["scores"]["LaMa-Zoo"]
            else:
                assert key not in result
                result[key] = record["scores"]
    references = backend_scores["cpu"]
    accelerated = backend_scores["mps"]
    if accelerated:
        assert len(accelerated) == 944
        common = references.keys() & accelerated.keys()
        assert len(common) >= 60
        errors = {f: max(abs(references[k][f]-accelerated[k][f]) for k in common) for f in FIELDS}
        assert max(100*errors[f] for f in FIELDS[:3]) < .01
        parity = {"score_overlap_masks": len(common),
                  "max_mae_difference_points": {f: 100*errors[f] for f in FIELDS[:3]},
                  "max_seam_jump_difference_255": errors["seam_jump_255"]}
        (HERE / "backend_score_parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    chosen = accelerated or references
    for key, scores in chosen.items():
        result.setdefault(key, {})["LaMa-Zoo"] = scores
    return result

def load():
    plan, scores = jobs(), read_scores()
    assert set(plan) == set(scores)
    path = HERE / "cohort_scores.csv"
    with path.open("w", newline="") as stream:
        columns = ("cohort", "image", "placement", "group", "x", "y", "pipeline", *FIELDS)
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for key, design in plan.items():
            record = scores[key]
            assert set(record) == set(PATHS[1:])
            record["LaMa-archived"] = design["archived"]["LaMa"]
            for pipeline, values in record.items():
                assert all(np.isfinite(v) for v in values.values())
                assert all(0 <= values[f] <= 1 for f in FIELDS[:3])
                assert abs(values["hole_mae"] - (2816*values["boundary_mae"]
                           + 6400*values["interior_mae"])/9216) < 2e-7
                writer.writerow(dict(zip(columns[:3], key), **{
                    f: design[f] for f in ("group", "x", "y")}, pipeline=pipeline, **values))
    return plan, scores


def analysis(plan, scores):
    out = {"units": "MAE points on 0–100 scale; seam jump on raw 0–255 scale",
           "bootstrap": "10,000 draws. ADE20K by image; CamVid within fixed sequences.",
           "main": {}, "matched": {}}
    for dataset, expected, allowed in (
            ("ADE20K", 272, {"ADE20K-primary", "ADE20K-holdout"}),
            ("ADE20K-primary", 128, {"ADE20K-primary"}),
            ("ADE20K-holdout", 144, {"ADE20K-holdout"}),
            ("CamVid", 128, {"CamVid"})):
        images = sorted({(cohort, image) for cohort, image, _ in plan if cohort in allowed})
        assert len(images) == expected
        groups = np.array([plan[cohort, image, "low"]["group"] for cohort, image in images])
        block = 4 if dataset == "CamVid" else None
        draws = block_draws(groups, block, 20261211)
        result = out["main"][dataset] = {"pairs": expected, "pipelines": {}, "model_ordering": {}}
        arrays = {}
        for p in PATHS:
            endpoints = result["pipelines"][p] = {}
            arrays[p] = {}
            for field in FIELDS if p != "LaMa-archived" else FIELDS[:3]:
                array = np.array([[scores[c, i, place][p][field] for place in ("low", "high")]
                                  for c, i in images]) * (1 if field == "seam_jump_255" else 100)
                arrays[p][field] = array
                summary = endpoints[field] = compare(*array.T, draws)
                if block is not None:
                    summary["block8_ci95"] = ci(np.diff(array, axis=1).ravel(),
                                                block_draws(groups, 8, 20261211))
                    summary["sequence_change"] = {name: float(np.diff(array[groups == name]).mean())
                                                  for name in np.unique(groups)}
                    summary["leave_one_sequence_out_change"] = {
                        name: float(np.diff(array[groups != name]).mean())
                        for name in np.unique(groups)
                    }
        result["pipeline_effect_on_placement_contrast"] = {}
        for corrected, archived in (("LaMa-Zoo", "LaMa-archived"),
                                    ("MI-GAN-zero-hard", "MI-GAN-zero-blend")):
            change = np.diff(arrays[corrected]["boundary_mae"]
                             - arrays[archived]["boundary_mae"], axis=1).ravel()
            result["pipeline_effect_on_placement_contrast"][corrected] = {
                "mean_difference_of_paired_changes": float(change.mean()),
                "ci95": ci(change, draws)
            }
        for variant, p, q in (("archived", "LaMa-archived", "MI-GAN-zero-blend"),
                              ("corrected_with_native_migan_blend", "LaMa-Zoo", "MI-GAN-zero-blend"),
                              ("corrected_with_migan_hard_composite", "LaMa-Zoo", "MI-GAN-zero-hard")):
            result["model_ordering"][variant] = {
                field: ordering(arrays[p][field], arrays[q][field], draws)
                for field in FIELDS[:3]
            }
        result["hard_composite_effect"] = {
            field: float((arrays["MI-GAN-zero-hard"][field] - arrays["MI-GAN-zero-blend"][field]).mean())
            for field in FIELDS
        }
        archived_direction = np.sign(np.diff(arrays["LaMa-archived"]["boundary_mae"], axis=1))
        corrected_direction = np.sign(np.diff(arrays["LaMa-Zoo"]["boundary_mae"], axis=1))
        result["lama_placement_direction_flips"] = int(np.sum(archived_direction*corrected_direction < 0))
        result["lama_placement_delta_change"] = float(np.diff(
            arrays["LaMa-Zoo"]["boundary_mae"]-arrays["LaMa-archived"]["boundary_mae"], axis=1).mean())
    for dataset in ("ADE20K", "CamVid"):
        cohort = dataset + "-matched"
        stems = sorted({i for c, i, _ in plan if c == cohort})
        assert len(stems) == 24
        groups = np.array([plan[cohort, i, "anchor"]["group"] for i in stems])
        draws = block_draws(groups, 2 if dataset == "CamVid" else None, 429137+29)
        result = out["matched"][dataset] = {"images": len(stems), "pipelines": {}}
        for pipeline in PATHS:
            anchor, guided, random = np.array([[scores[cohort, i, q][pipeline]["boundary_mae"]*100
                                                for i in stems] for q in ("anchor", "guided", "random")])
            g, r = guided-anchor, random-anchor
            magnitude = np.abs(g)-np.abs(r)
            result["pipelines"][pipeline] = dict(
                mean_guided_change=float(g.mean()), guided_ci95=ci(g, draws),
                mean_random_change=float(r.mean()), random_ci95=ci(r, draws),
                mean_guided_absolute_change=float(np.abs(g).mean()),
                mean_random_absolute_change=float(np.abs(r).mean()),
                guided_minus_random_absolute_change=float(magnitude.mean()),
                difference_ci95=ci(magnitude, draws))
    return out


if __name__ == "__main__":
    tables = analysis(*load())
    (HERE / "summary.json").write_text(json.dumps(tables, indent=2) + "\n")
