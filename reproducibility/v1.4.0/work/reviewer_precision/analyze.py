"""Calculate guided-minus-reference effects and practical-margin interpretations."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("LaMa", "MI-GAN")
DATASETS = ("ADE20K", "BDD100K")
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
ORIGINAL = HERE.parent / "reviewer_signed"


def rows(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(file, values):
    with file.open("w", newline="") as stream:
        csv.writer(stream).writerows(values)


def interpret(low, high, margin):
    if -margin < low <= high < margin:
        return "inside margin"
    if low >= margin:
        return "above margin"
    if high <= -margin:
        return "below margin"
    return "crosses margin"


def original_interpretation(out):
    signed = json.loads((ORIGINAL / "summary.json").read_text())["contrasts"]
    table = [["Dataset", "Model", "Endpoint", "Mean", "Low95", "High95", "Width",
              "Margin 0.5", "Margin 1", "Margin 2"]]
    for dataset, models in signed.items():
        for model in MODELS:
            for kind in ("absolute", "signed"):
                value = models[model]["single"][kind]
                lo, hi = value["ci95"]
                table.append([dataset, model, kind, value["mean"], lo, hi, hi-lo,
                              *[interpret(lo, hi, m) for m in (0.5, 1, 2)]])
    save(out / "original_practical_margin.csv", table)
    source = [r for r in rows(ORIGINAL / "per_image_signed_and_absolute.csv")
              if r["dataset"] == "CamVid" and r["variant"] == "single"]
    sequences = sorted({r["group"] for r in source})
    leave_out = [["Omitted sequence", "Model", "n", "Signed mean", "Magnitude mean"]]
    for omitted in sequences:
        for model in MODELS:
            filtered = [r for r in source if r["group"] != omitted and r["model"] == model]
            assert len(filtered) == 18
            leave_out.append([omitted, model, len(filtered), np.mean([float(r["signed_contrast"]) for r in filtered]),
                              np.mean([float(r["absolute_contrast"]) for r in filtered])])
    save(out / "camvid_leave_one_sequence_out.csv", leave_out)


def block_draws(dataset, image_groups):
    n = len(image_groups)
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"] + DATASETS.index(dataset))
    draws = PROTOCOL["bootstrap_replicates"]
    if dataset == "BDD100K":
        return rng.integers(0, n, (draws, n))
    by_scene = defaultdict(list)
    for index, scene in enumerate(image_groups):
        by_scene[scene].append(index)
    return np.concatenate([rng.choice(indices, size=(draws, len(indices)), replace=True)
                           for indices in by_scene.values()], axis=1)


def key(r):
    return r["image"], int(r["x"]), int(r["y"])


def verify_frozen(dataset):
    files = json.loads((HERE / f"{dataset}_frozen.json").read_text())
    for name, digest in files.items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen record SHA-256 mismatch: {name}")
    return files


def summarize(dataset, evidence, table):
    identity = verify_frozen(dataset)
    filename = f"{dataset}_placements.csv"
    plans = rows(HERE / filename)
    cases = {}
    for r in plans:
        cases.setdefault(r["image"], []).append(r)
    groups = [rs[0]["group"] for rs in cases.values()]
    draws = block_draws(dataset, groups)
    models = {}
    for model in MODELS:
        source = [r for path in sorted(HERE.glob(f"{dataset}_{model}_*of*.csv")) for r in rows(path)]
        assert all(r["placement_sha256"] == identity[filename] and r["model"] == model for r in source)
        results = {key(r): float(r["boundary_mae"]) * 100 for r in source}
        assert len(results) == len(source) == len(plans) and results.keys() == {key(r) for r in plans}
        variants = {}
        for variant in ("all references", "single draw"):
            contrasts = []
            for (image, rs), group in zip(cases.items(), groups):
                anchor, = [r for r in rs if r["role"] == "anchor"]
                guided, = [r for r in rs if r["role"] == "guided"]
                references = [r for r in rs if r["role"] == "reference" and
                              (variant == "all references" or r["original_draw"] == "1")]
                assert references
                assert all(r["distance_sq"] == guided["distance_sq"] for r in references)
                baseline = results[key(anchor)]
                g = results[key(guided)] - baseline
                r = np.array([results[key(ref)] - baseline for ref in references])
                signed, absolute = g-r.mean(), abs(g)-np.abs(r).mean()
                contrasts.append((signed, absolute))
                evidence.append([dataset, image, group, model, variant, len(r), baseline, g, r.mean(),
                                 abs(g), np.abs(r).mean(), signed, absolute])
            data = np.array(contrasts)
            lo, hi = np.percentile(data[draws].mean(axis=1), (2.5, 97.5), axis=0)
            stats = {}
            for kind, mean, lower, upper in zip(("signed", "magnitude"), data.mean(axis=0), lo, hi):
                stats[kind] = dict(mean=float(mean), low=float(lower), high=float(upper), width=float(upper-lower),
                                   margin_0_5=interpret(lower, upper, 0.5), margin_1=interpret(lower, upper, 1),
                                   margin_2=interpret(lower, upper, 2))
            variants[variant] = stats
            if variant == "all references":
                table.append([dataset, model, len(cases), format_effect(stats["signed"]),
                              format_effect(stats["magnitude"]), stats["magnitude"]["margin_1"]])
        models[model] = variants
    return dict(n=len(cases), masks=len(plans), screened=len(rows(HERE/f"{dataset}_screening.csv")),
                sample_groups=dict(Counter(groups)), models=models,
                guided_transition_gain=float(100*np.mean([float(rs[1]["transition_fraction"])-
                                                         float(rs[0]["transition_fraction"]) for rs in cases.values()])))


def format_effect(stats):
    result = f'{stats["mean"]:+.2f} ({stats["low"]:+.2f} to {stats["high"]:+.2f})'
    return result.replace("-", "−")


def main(out, original_only=False):
    out.mkdir(parents=True, exist_ok=True)
    original_interpretation(out)
    if original_only:
        return
    table = [["Dataset", "Checkpoint", "n", "Signed contrast (95% interval)",
              "Magnitude contrast (95% interval)", "One-point magnitude margin"]]
    evidence = [["dataset", "image", "group", "model", "variant", "reference_count",
                 "anchor_boundary_mae_points", "guided_signed_change", "reference_signed_change",
                 "guided_magnitude", "reference_magnitude", "signed_contrast", "magnitude_contrast"]]
    results = {dataset: summarize(dataset, evidence, table) for dataset in DATASETS}
    save(out / "table_14.csv", table)
    save(out / "matched_precision_per_image.csv", evidence)
    (out / "matched_precision_summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=HERE)
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    main(args.out, args.original_only)
