"""Assess all references and geometry-balanced sensitivity without using outcome scores to select geometry."""
from collections import Counter, defaultdict
import csv
import json
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from rebuild_triplets import DIRECTIONS,HERE,ROOT
sys.path.insert(0,str(ROOT/"work/cohort_rerun"))
from analyze import block_draws

MODELS={"LaMa":"LaMa-Zoo","MI-GAN":"MI-GAN-zero-hard"}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def axes(row):
    return tuple(abs(int(row[k])) for k in ("dx","dy"))


def key(row):
    return tuple(row[f] for f in ("dataset","image","x","y"))


def summarize_geometry(rows):
    return dict(n=len(rows),mean_iou=float(np.mean([float(r["iou"]) for r in rows])),
                iou_range=[float(fn(float(r["iou"]) for r in rows)) for fn in (min,max)],
                sector_counts={s:sum(r["sector"]==s for r in rows) for s in DIRECTIONS})


def select_exact_direction(cases,options):
    # Choose at most one geometry-matched alternative per anchor. Match signed
    # octant totals across arms and maximize the number of anchors retained.
    columns=[]
    index={stem:i for i,stem in enumerate(cases)}
    for stem in cases:
        g=options[stem]["guided"]
        for r in options[stem]["axis"]:
            columns.append((stem,g,r))
    n=len(columns)
    A=np.zeros((len(cases)+8,n))
    for j,(stem,g,r) in enumerate(columns):
        A[index[stem],j]=1
        A[len(cases)+DIRECTIONS.index(g["sector"]),j]+=1
        A[len(cases)+DIRECTIONS.index(r["sector"]),j]-=1
    bounds=Bounds(np.zeros(n),np.ones(n))
    limits=LinearConstraint(A, np.zeros(A.shape[0]), np.r_[np.ones(len(cases)),np.zeros(8)])
    fitted=milp(-np.ones(n),integrality=np.ones(n),bounds=bounds,constraints=limits)
    assert fitted.success,fitted.message
    count=round(fitted.x.sum())
    if not count:
        return {}
    fixed=[limits,LinearConstraint(np.ones((1,n)),count,count)]
    # Fix candidate decisions in frozen anchor and ascending candidate order.
    # Sequential feasibility makes the selected maximum-size solution unique.
    fixed_low=np.zeros(n)
    fixed_high=np.ones(n)
    for j in range(n):
        fixed_low[j]=1
        choice=milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(fixed_low,fixed_high),
                    constraints=fixed)
        if not choice.success:
            assert choice.status==2,choice.message
            fixed_low[j]=0
            fixed_high[j]=0
    result={stem:r for keep,(stem,g,r) in zip(fixed_low,columns) if keep}
    assert len(result)==count and np.array_equal(A[len(cases):]@fixed_low,np.zeros(8))
    return result


def effect_summary(stems, groups, estimates, block):
    valid=np.array([stem in estimates for stem in stems])
    scores=np.array([estimates.get(stem,(0.,0.)) for stem in stems])
    draws=block_draws(groups,block,429137+29)
    sizes=valid[draws].sum(axis=1)
    sample_means=(scores[draws[sizes>0],0]-scores[draws[sizes>0],1]).sum(axis=1) / sizes[sizes>0]
    assert len(sample_means)>9000
    guide, ref=scores[valid].mean(axis=0)
    return dict(n=int(valid.sum()),guided=float(guide),random=float(ref),
                effect=float(guide-ref),ci95=np.quantile(sample_means,[.025,.975]).tolist(),
                valid_resamples=len(sample_means))


def analyze():
    candidates=read(HERE/"candidates.csv")
    eligibility=json.loads((HERE/"eligibility.json").read_text())
    results=read(ROOT/"work/cohort_rerun/cohort_scores.csv")
    old={(r["cohort"].removesuffix("-matched"),r["image"],r["placement"],r["pipeline"]):r
         for r in results if r["cohort"].endswith("-matched")}
    reported=json.loads((ROOT/"work/cohort_rerun/summary.json").read_text())
    scores={}
    for model in MODELS:
        incoming=read(HERE/f"alternatives_{model}.csv")
        scores[model]={key(r):100*float(r["boundary_mae"]) for r in incoming}
        assert len(incoming)==len(scores[model])
    full={}
    chosen=[]
    for dataset in eligibility["selected"]:
        stems=sorted(eligibility["selected"][dataset])
        cases={stem:defaultdict(list) for stem in stems}
        for r in candidates:
            if r["dataset"]==dataset:
                cases[r["image"]][r["role"]].append(r)
        options={}
        for stem,rs in cases.items():
            a,=rs["anchor"]
            g,=rs["guided"]
            single,=(r for r in rs["alternative"] if r["original_random"]=="1")
            ref=rs["alternative"]
            options[stem]=dict(group=a["group"],anchor=a,guided=g,single=single,
                               all=ref,axis=[r for r in ref if axes(r)==axes(g)])
            assert all(r["distance_sq"]==g["distance_sq"] for r in ref)
        groups=np.array([options[s]["group"] for s in stems])
        balanced=select_exact_direction(stems,options)
        for stem,r in balanced.items():
            chosen.append(r)
        geometry_guided=summarize_geometry([options[s]["guided"] for s in stems])
        geometry_single=summarize_geometry([options[s]["single"] for s in stems])
        geometry=dict(guided=geometry_guided,original_random=geometry_single,
                      n_equal_iou_single=sum(o["guided"]["intersection"]==o["single"]["intersection"]
                                             for o in options.values()),
                      n_equal_iou_all=sum(o["guided"]["intersection"]==r["intersection"]
                                          for o in options.values() for r in o["all"]),
                      random_candidates=sum(len(o["all"]) for o in options.values()),
                      histogram_selected=Counter(len(o["all"]) for o in options.values()),
                      histogram_eligible=Counter(n for s,g,n in eligibility["eligible"][dataset]),
                      axis_anchors=sum(bool(o["axis"]) for o in options.values()),
                      axis_candidates=sum(len(o["axis"]) for o in options.values()),
                      balanced_anchors=len(balanced),
                      balanced_guided=summarize_geometry([options[s]["guided"] for s in balanced]),
                      balanced_random=summarize_geometry(list(balanced.values())))
        full[dataset]={"geometry":geometry,"models":{}}
        for model,pipeline in MODELS.items():
            datasets=defaultdict(dict)
            for stem,o in options.items():
                def previous(role,row):
                    record=old[dataset,stem,role,pipeline]
                    assert (record["x"],record["y"])==(row["x"],row["y"])
                    return 100*float(record["boundary_mae"])
                anchor=previous("anchor",o["anchor"])
                guided=abs(previous("guided",o["guided"])-anchor)
                same=previous("random",o["single"])
                def error(row):
                    b=same if row["original_random"]=="1" else scores[model][key(row)]
                    return abs(b-anchor)
                for design in ("single","all","axis","balanced"):
                    ref=([o["single"]] if design=="single" else
                         [balanced[stem]] if design=="balanced" and stem in balanced else
                         o.get(design,[]))
                    if ref:
                        datasets[design][stem]=(guided,float(np.mean([error(r) for r in ref])))
            estimates={n:effect_summary(stems,groups,d,2 if dataset=="CamVid" else None)
                       for n,d in datasets.items()}
            assert abs(estimates["single"]["effect"]-
                       reported["matched"][dataset]["pipelines"][pipeline]
                       ["guided_minus_random_absolute_change"])<1e-12
            full[dataset]["models"][model]=estimates
    with (HERE/"balanced_candidates.csv").open("w") as handle:
        writer=csv.DictWriter(handle,chosen[0].keys())
        writer.writeheader()
        writer.writerows(chosen)
    (HERE/"summary.json").write_text(json.dumps(full,indent=2)+"\n")


if __name__=="__main__":
    analyze()
