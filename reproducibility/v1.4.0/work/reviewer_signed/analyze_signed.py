"""Recompute matched signed and magnitude contrasts and map CamVid block times."""
from collections import defaultdict
import csv
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COHORT = ROOT/"work/cohort_rerun/cohort_scores.csv"
TRIPLETS = ROOT/"work/reviewer_triplets"
FEATURES = ROOT/"work/mtap_screening/results/CamVid_features.csv"
CAMVID = ROOT/"tmp/urban_full/camvid/camvid.zip"
MODELS = {"LaMa":"LaMa-Zoo","MI-GAN":"MI-GAN-zero-hard"}
SEED = 429137 + 29
DRAWS = 10000
FPS = 30
SEQUENCES = ("0001TP","0006R0","0016E5","Seq05VD")


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save_csv(name,records):
    with (HERE/name).open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def draws(groups, block, seed=SEED):
    rng=np.random.default_rng(seed)
    if block is None:
        return rng.integers(len(groups),size=(DRAWS,len(groups)))
    pieces=[]
    for label in np.unique(groups):
        indices=np.flatnonzero(groups==label)
        assert len(indices)%block==0
        starts=rng.integers(len(indices),size=(DRAWS,len(indices)//block,1))
        pieces.append(indices[((starts+np.arange(block))%len(indices)).reshape(DRAWS,-1)])
    return np.concatenate(pieces,axis=1)


def estimates(observations, ordered, sampled):
    """Triples carry both arm changes and their signed paired difference."""
    valid=np.array([stem in observations for stem in ordered])
    assert valid.any()
    panel=np.array([observations.get(stem,(0.,0.)) for stem in ordered])
    contrast=panel[:,0]-panel[:,1]
    n=valid[sampled].sum(axis=1)
    valid_draws=n>0
    means=contrast[sampled[valid_draws]].sum(axis=1)/n[valid_draws]
    return dict(n=int(valid.sum()),guided=float(panel[valid,0].mean()),random=float(panel[valid,1].mean()),
                mean=float(contrast[valid].mean()),ci95=np.quantile(means,[.025,.975]).tolist(),
                draws=int(valid_draws.sum()))


def key(r):
    return r["dataset"],r["image"],r["x"],r["y"]


def analyze_scores():
    candidates=rows(TRIPLETS/"candidates.csv")
    balanced={key(r) for r in rows(TRIPLETS/"balanced_candidates.csv")}
    frozen={(r["cohort"].removesuffix("-matched"),r["image"],r["placement"],r["pipeline"]):r
            for r in rows(COHORT) if r["cohort"].endswith("-matched")}
    previous=json.loads((TRIPLETS/"summary.json").read_text())
    variants=("single","all","axis","balanced")
    effects=("signed","absolute")
    result={}
    raw=[]
    for dataset in ("ADE20K","CamVid"):
        index=defaultdict(list)
        for r in candidates:
            if r["dataset"]==dataset:
                index[r["image"]].append(r)
        stems=sorted(index)
        assert len(stems)==24
        groups=np.array([index[s][0]["group"] for s in stems])
        indices=draws(groups,2 if dataset=="CamVid" else None)
        alternate=draws(groups,3) if dataset=="CamVid" else None
        by_models=result[dataset]={}
        for model,pipeline in MODELS.items():
            extras={key(r):float(r["boundary_mae"])*100 for r in rows(TRIPLETS/f"alternatives_{model}.csv")}
            collected={variant:{effect:{} for effect in effects} for variant in variants}
            for stem in stems:
                a,g=[r for r in index[stem] if r["role"]!="alternative"]
                assert (a["role"],g["role"])==("anchor","guided")
                pool=[r for r in index[stem] if r["role"]=="alternative"]
                def known(role,row):
                    s=frozen[dataset,stem,role,pipeline]
                    assert (s["x"],s["y"])==(row["x"],row["y"])
                    return float(s["boundary_mae"])*100
                anchor=known("anchor",a)
                guided=known("guided",g)-anchor
                def reference(r):
                    score=known("random",r) if r["original_random"]=="1" else extras[key(r)]
                    return score-anchor
                def axes(r):
                    return tuple(abs(int(r[k])) for k in ("dx","dy"))
                pools={
                    "single":[r for r in pool if r["original_random"]=="1"],
                    "all":pool,
                    "axis":[r for r in pool if axes(r)==axes(g)],
                    "balanced":[r for r in pool if key(r) in balanced],
                }
                for label,refs in pools.items():
                    if not refs:
                        continue
                    random_delta=np.array([reference(r) for r in refs])
                    signed=(guided,float(random_delta.mean()))
                    absolute=(abs(guided),float(np.abs(random_delta).mean()))
                    collected[label]["signed"][stem]=signed
                    collected[label]["absolute"][stem]=absolute
                    if label=="single":
                        assert abs((signed[0]-signed[1])-(known("guided",g)-known("random",refs[0])))<1e-12
                    raw.append(dict(dataset=dataset,image=stem,group=a["group"],model=model,variant=label,
                                    reference_count=len(refs),signed_guided=signed[0],signed_random=signed[1],
                                    signed_contrast=signed[0]-signed[1],absolute_guided=absolute[0],
                                    absolute_random=absolute[1],absolute_contrast=absolute[0]-absolute[1]))
            model_result=by_models[model]={}
            for label,panel in collected.items():
                arm=model_result[label]={effect:estimates(panel[effect],stems,indices) for effect in effects}
                baseline=previous[dataset]["models"][model][label]
                assert abs(arm["absolute"]["mean"]-baseline["effect"])<1e-12
                assert np.allclose(arm["absolute"]["ci95"],baseline["ci95"],atol=1e-12,rtol=0)
                if alternate is not None:
                    arm["three_observation_block"]={
                        effect:estimates(panel[effect],stems,alternate) for effect in effects}
                    arm["sequences"]={}
                    for seq in SEQUENCES:
                        seq_stems=[s for s,g in zip(stems,groups) if g==seq]
                        if not any(s in panel["signed"] for s in seq_stems):
                            continue
                        arm["sequences"][seq]={effect:estimates(panel[effect],seq_stems,
                                                              draws(np.repeat(seq,6),2))
                                                 for effect in effects}
    save_csv("per_image_signed_and_absolute.csv",raw)
    return result


def original_index(stem):
    return int(re.search(r"(\d+)$",stem).group(1))


def timing():
    names={r["frame_id"] for r in rows(HERE/"camvid_archive_frame_ids.csv")}
    assert len(names)==701
    if CAMVID.exists():
        with ZipFile(CAMVID) as archive:
            assert names=={PurePosixPath(n).stem for n in archive.namelist()
                           if "/701_StillsRaw_full/" in n and n.endswith(".png")}
    stage={
        "texture":{r["image"]:r["scene_or_sequence"] for r in rows(FEATURES) if r["retained"]=="1"},
        "matched":{r["image"]:r["group"] for r in rows(TRIPLETS/"candidates.csv")
                   if r["dataset"]=="CamVid" and r["role"]=="anchor"},
    }
    assert all(set(identifiers)<=names for identifiers in stage.values())
    result={}
    records=[]
    memberships=[]
    for design,frames in stage.items():
        result[design]={}
        for seq in SEQUENCES:
            stems=sorted((stem for stem,g in frames.items() if g==seq),key=original_index)
            assert len(stems)==(16 if design=="texture" else 6)
            times=np.array([original_index(i) for i in stems])
            assert np.all(np.diff(times)>0)
            for rank,i in enumerate(stems):
                memberships.append(dict(stage=design,sequence=seq,position=rank,stem=i,
                                        frame_index=times[rank],time_seconds=float(times[rank]/FPS)))
            result[design][seq]={}
            for length in ((4,) if design=="texture" else (2,3)):
                no_wrap=[]
                for start in range(len(stems)):
                    choice=(start+np.arange(length))%len(stems)
                    rollover=start+length>len(stems)
                    span=int(times[choice].max()-times[choice].min())
                    if not rollover:
                        assert span==times[choice[-1]]-times[choice[0]]
                        no_wrap.append(span)
                    records.append(dict(stage=design,sequence=seq,block_length=length,start=start,
                                        wraps=int(rollover),stems=" ".join(stems[i] for i in choice),
                                        frame_indices=" ".join(str(times[i]) for i in choice),
                                        span_indices=span,span_seconds=span/FPS))
                min_max=[min(no_wrap),max(no_wrap)]
                result[design][seq][length]=dict(
                    observations=len(stems),nonwrap=len(no_wrap),wrap=length-1,
                    frame_range=min_max,frame_median=float(np.median(no_wrap)),
                    seconds_range=[x/FPS for x in min_max],seconds_median=float(np.median(no_wrap)/FPS),
                    adjacent_seconds_range=[float(np.diff(times).min()/FPS),
                                            float(np.diff(times).max()/FPS)])
    save_csv("camvid_frame_times.csv",memberships)
    save_csv("camvid_block_start_times.csv",records)
    return dict(original_fps=FPS,stages=result,frame_name_origin="relative within each recording")


if __name__=="__main__":
    result=dict(contrasts=analyze_scores(),timing=timing())
    (HERE/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
