"""Format regenerated numerical results as manuscript table cells."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
MODELS = {"LaMa": "LaMa-Zoo", "MI-GAN": "MI-GAN-zero-hard"}
SEQUENCES = ("0001TP", "0006R0", "0016E5", "Seq05VD")
MEASURES = ("boundary_mae", "interior_mae", "hole_mae")


def load(path):
    return json.loads((ROOT / path).read_text())


def num(x, digits=2):
    return f"{x:.{digits}f}".replace("-", "−")


def interval(values, digits=2):
    return " to ".join(num(x, digits) for x in values)


def estimate(data):
    return f'{num(data["mean"])} ({interval(data["ci95"])})'


def main(out):
    tables = {}
    main = load("work/cohort_rerun/summary.json")["main"]
    extra = load("work/cohort_rerun/manuscript/extra_stats.json")
    controls = load("work/reviewer_controls/summary.json")
    triplets = load("work/reviewer_triplets/summary.json")
    signed = load("work/reviewer_signed/summary.json")
    archived_cam = load("tmp/urban_full/camvid/results/summary.json")

    def result(dataset, model):
        return main[dataset]["pipelines"][MODELS[model]]["boundary_mae"]

    t = tables["3"] = [["Cohort", "Model", "Low", "High", "Change", "95% interval"]]
    for label, dataset in (("Primary", "ADE20K-primary"), ("Held out", "ADE20K-holdout"),
                           ("All eligible", "ADE20K")):
        for model in MODELS:
            r = result(dataset, model)
            t.append([label, model, num(r["low_mean"]), num(r["high_mean"]),
                      num(r["high_minus_low"]), interval(r["ci95"])])

    t = tables["4"] = [["Model", "ADE20K (272 images)", "CamVid (128 frames)", "CamVid − ADE20K"]]
    for model in MODELS:
        ade, cam = (result(dataset, model) for dataset in ("ADE20K", "CamVid"))
        cells = [f'{num(r["high_minus_low"])} ({interval(r["ci95"])})' for r in (ade, cam)]
        delta = cam["high_minus_low"] - ade["high_minus_low"]
        t.append([model, *cells, f'{num(delta)} ({interval(extra["difference"][model])})'])

    t = tables["5"] = [["Configuration", "Zero fill", "Gray fill", "Gray − zero", "95% interval"]]
    for label, pipeline in (("LaMa archived", "LaMa-archived"), ("MI-GAN native blend", "MI-GAN-zero-blend"),
                            ("LaMa Zoo", "LaMa-Zoo"), ("MI-GAN hard composite", "MI-GAN-zero-hard")):
        r = controls["gray"]["pipelines"][pipeline]["measures"]["boundary_mae"]
        t.append([label, *(num(r[k]["mean"]) for k in ("zero", "gray", "gray_minus_zero")),
                  interval(r["gray_minus_zero"]["ci95"])])

    for dataset, suffix in (("ADE20K", "a"), ("CamVid", "b")):
        t = tables["6" + suffix] = [["Method or contrast", "Boundary", "Interior", "Whole hole"]]
        r = controls["baselines"][dataset]
        for label, key in (("Zero fill", "Zero fill"), ("Local boundary color", "Local color"), *MODELS.items()):
            t.append([label, *(estimate(r["paired_change"][key][measure]) for measure in MEASURES)])
        for label, pipeline in MODELS.items():
            for name, key in (("zero", "Zero fill"), ("local color", "Local color")):
                t.append([f"{label} − {name}", *(estimate(r["adjusted_change"][pipeline][key][measure])
                                                 for measure in MEASURES)])

    t = tables["7"] = [["Dataset", "Pairs", "Checkpoint", "Mean change", "95% interval"]]
    for dataset in ("ADE20K", "CamVid"):
        with (WORK / f"mtap_screening/results/{dataset}_features.csv").open() as stream:
            pairs = sum(int(r["retained"]) for r in csv.DictReader(stream))
        for model in MODELS:
            mean, ci = extra["texture"][dataset][model]
            t.append([dataset, str(pairs), model, num(mean), interval(ci)])

    t = tables["8a"] = [["Dataset", "Arm", "IoU", "E / SE / S / SW", "W / NW / N / NE"]]
    for dataset in ("ADE20K", "CamVid"):
        for label, arm in (("Guided", "guided"), ("Random", "original_random")):
            r = triplets[dataset]["geometry"][arm]
            counts = [str(r["sector_counts"][d]) for d in "E SE S SW W NW N NE".split()]
            t.append([dataset, label, f'{num(r["mean_iou"], 3)} ({interval(r["iou_range"], 3)})',
                      " / ".join(counts[:4]), " / ".join(counts[4:])])

    b = tables["8b"] = [["Dataset and model", "Contrast type", "Guided change", "Random change", "Guided − random"]]
    c = tables["8c"] = [["Dataset and model", "Contrast type", "All references", "Same |dx| and |dy|", "Signed sectors balanced"]]
    contrast = signed["contrasts"]
    for dataset, models in contrast.items():
        for model, variants in models.items():
            for kind, label in (("signed", "Signed"), ("absolute", "Magnitude")):
                stem = [f"{dataset} · {model}", label]
                r = variants["single"][kind]
                b.append([*stem, num(r["guided"]), num(r["random"]), estimate(r)])
                c.append([*stem, *(estimate(variants[key][kind]) for key in ("all", "axis", "balanced"))])

    d = tables["8d"] = [["Sequence", "LaMa signed", "LaMa magnitude", "MI-GAN signed", "MI-GAN magnitude"]]
    e = tables["8e"] = [["Sequence", "Section 5.4 · 4 retained", "Section 5.5 · 2 sampled", "Section 5.5 · 3 sampled"]]
    timing = signed["timing"]["stages"]
    for seq in SEQUENCES:
        d.append([seq, *(estimate(contrast["CamVid"][model]["single"]["sequences"][seq][kind])
                         for model in MODELS for kind in ("signed", "absolute"))])
        spans = (timing["texture"][seq]["4"], timing["matched"][seq]["2"], timing["matched"][seq]["3"])
        e.append([seq, *(f'{num(r["seconds_median"], 1)} ({interval(r["seconds_range"], 1)})' for r in spans)])

    with (ROOT / "table9_catalog.csv").open() as stream:
        tables["9"] = list(csv.reader(stream))

    t = tables["10"] = [["Sequence", "Candidate", "Eligible", "LaMa change", "MI-GAN change"]]
    for seq in SEQUENCES:
        counts = [str(archived_cam[k][seq]) for k in ("candidate_by_sequence", "eligible_by_sequence")]
        t.append([seq, *counts, *(num(result("CamVid", m)["sequence_change"][seq]) for m in MODELS)])

    for name, rows in tables.items():
        with (out / f"table_{name}.csv").open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
