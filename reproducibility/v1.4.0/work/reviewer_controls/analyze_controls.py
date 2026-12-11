"""Analyze baseline-adjusted placement effects and same-runtime fill sensitivity."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from run_controls import FIELDS, HERE, ROOT, original_gray_cases

sys.path.insert(0, str(ROOT / "work/cohort_rerun"))
from analyze import block_draws, ci

COHORT = ROOT / "work/cohort_rerun/cohort_scores.csv"
BASELINES = ("Zero fill", "Local color")
CORRECTED = ("LaMa-Zoo", "MI-GAN-zero-hard")
WRAPPERS = ("LaMa-archived", "MI-GAN-zero-blend", *CORRECTED)


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def index(rows, fields):
    records = {tuple(r[f] for f in fields): r for r in rows}
    assert len(records) == len(rows)
    return records


def summarize(values, draws):
    assert len(values) == draws.shape[1]
    return {"mean": float(values.mean()), "ci95": ci(values, draws)}


def compare_controls(model_rows):
    baseline_rows = index(load(HERE/"baseline_scores.csv"), ("cohort","image","placement","control"))
    assert len(baseline_rows)==1600
    datasets = {}
    for dataset, labels, expected in (
        ("ADE20K", ("ADE20K-primary","ADE20K-holdout"), 272), ("CamVid", ("CamVid",), 128)
    ):
        pairs = sorted({(d,i) for d,i,p,c in baseline_rows if d in labels})
        assert len(pairs)==expected
        groups = np.array([baseline_rows[d,i,"low","Zero fill"]["group"] for d,i in pairs])
        draws = block_draws(groups, 4 if dataset=="CamVid" else None, 20261211)
        changes = {}
        result = datasets[dataset] = {"pairs": expected, "paired_change": {}, "adjusted_change": {}}
        for method in (*BASELINES,*CORRECTED):
            records = baseline_rows if method in BASELINES else model_rows
            planes = np.empty((len(pairs),2,len(FIELDS)))
            for n,(d,i) in enumerate(pairs):
                for k,p in enumerate(("low","high")):
                    row = records[d,i,p,method]
                    assert all(row[f]==model_rows[d,i,p,"LaMa-Zoo"][f] for f in ("x","y","group"))
                    planes[n,k] = [float(row[f])*100 for f in FIELDS]
            delta = changes[method] = planes[:,1]-planes[:,0]
            result["paired_change"][method] = {
                f: dict(summarize(delta[:,j],draws), low=float(planes[:,0,j].mean()),
                        high=float(planes[:,1,j].mean())) for j,f in enumerate(FIELDS)}
        for method in CORRECTED:
            result["adjusted_change"][method] = {}
            for control in BASELINES:
                delta = changes[method]-changes[control]
                result["adjusted_change"][method][control] = {
                    f:summarize(delta[:,j],draws) for j,f in enumerate(FIELDS)}
    return datasets


def compare_gray(model_rows):
    data = [r for path in sorted(HERE.glob("gray_*_*.csv")) for r in load(path)]
    records = index(data,("pipeline","image","placement","fill"))
    assert len(records)==256
    runtime = {(r["runtime"],r["intra_threads"],r["inter_threads"]) for r in data}
    assert len(runtime)==1
    version,intra,inter = runtime.pop()
    stems = sorted({s for s,p in original_gray_cases()})
    draws = block_draws(np.zeros(len(stems)),None,20261211)
    result = {}
    old_path = ROOT / "output/urban-mask-placement/evidence/gray_fill/per_image.csv"
    original_gray = index(load(old_path), ("model","image","placement"))
    for wrapper in WRAPPERS:
        planes = {}
        pixel_max, changed_masks = [], 0
        max_zero_error = 0
        prior_gray_error = []
        for setting in ("0","127"):
            values = np.empty((len(stems),2,len(FIELDS)))
            for n,i in enumerate(stems):
                for k,p in enumerate(("low","high")):
                    r = records[wrapper,i,p,setting]
                    original = model_rows["ADE20K-primary",i,p,wrapper]
                    assert all(r[f]==original[f] for f in ("x","y"))
                    values[n,k] = [100*float(r[f]) for f in FIELDS]
                    if setting=="0":
                        max_zero_error = max(max_zero_error,*[abs(100*float(original[f])-values[n,k,j])
                                                             for j,f in enumerate(FIELDS)])
                    else:
                        pixel_max.append(int(r["max_rgb_change"]))
                        changed_masks += int(r["pixels_changed"])>0
                        if wrapper in WRAPPERS[:2]:
                            earlier = original_gray[r["model"],i,p]
                            prior_gray_error.extend(abs(100*float(earlier[f])-values[n,k,j])
                                                    for j,f in enumerate(FIELDS))
            planes[setting] = values[:,1]-values[:,0]
        assert max_zero_error < .001, (wrapper,max_zero_error)
        result[wrapper] = dict(
            max_zero_mae_difference_points=max_zero_error, max_rgb_difference=max(pixel_max),
            max_difference_from_previous_gray_mae_points=max(prior_gray_error, default=None),
            masks_with_changed_pixels=changed_masks,
            measures={f: {"zero":summarize(planes["0"][:,j],draws),
                          "gray":summarize(planes["127"][:,j],draws),
                          "gray_minus_zero":summarize(planes["127"][:,j]-planes["0"][:,j],draws)}
                      for j,f in enumerate(FIELDS)})
    return {"pairs":len(stems), "runtime":version, "intra_threads":int(intra), "inter_threads":int(inter),
            "pipelines":result}


if __name__ == "__main__":
    models = index(load(COHORT),("cohort","image","placement","pipeline"))
    results = {"baselines":compare_controls(models),"gray":compare_gray(models)}
    (HERE/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
