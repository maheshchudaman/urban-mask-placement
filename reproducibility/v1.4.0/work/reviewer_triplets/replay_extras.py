"""Score previously unevaluated admissible placements with the corrected runners."""
import argparse
import csv
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from rebuild_triplets import ADE,CAM_ARCHIVE,HERE,ROOT
sys.path.insert(0,str(ROOT/"work/cohort_rerun"))
from rerun import (MODELS, ForwardORT, Lama, build_migan, fill, lama_predictions,
                   migan_predictions, read_camvid, study)


def run(model):
    if model=="LaMa":
        name,digest=study.MODELS["LaMa"]
        runner=Lama.__new__(Lama)
        runner._model=ForwardORT(study.session(MODELS/name,digest,4))
        def predict(image,hole):
            return dict(lama_predictions(runner,image,hole))["LaMa-Zoo"]
    else:
        engine=build_migan(4)
        def predict(image,hole):
            return dict(migan_predictions(engine,image,hole))["MI-GAN-zero-hard"]
    with (HERE/"candidates.csv").open() as stream:
        todos=[r for r in csv.DictReader(stream)
               if r["role"]=="alternative" and r["original_random"]=="0"]
    name=HERE/f"alternatives_{model}.csv"
    keys=("dataset","image","x","y")
    scores={}
    if name.exists():
        with name.open() as stream:
            scores={tuple(r[k] for k in keys) for r in csv.DictReader(stream)}
    images={}
    with ZipFile(CAM_ARCHIVE) as archive,name.open("a",buffering=1) as stream:
        writer=csv.DictWriter(stream,fieldnames=(*keys,"model","boundary_mae","interior_mae","hole_mae"))
        if not scores:
            writer.writeheader()
        for i,r in enumerate(todos,1):
            key=tuple(r[k] for k in keys)
            if key in scores:
                continue
            d,stem,x,y=key
            if stem not in images:
                images[stem]=read_camvid(archive,stem) if d=="CamVid" else study.load_pair(ADE,stem)[0]
            rgb=images[stem]
            x,y=int(x),int(y)
            hole=np.zeros((256,256),bool)
            hole[y:y+96,x:x+96]=True
            output=np.where(hole[...,None],predict(fill(rgb,hole,0),hole),rgb)
            assert np.array_equal(output[~hole],rgb[~hole])
            components=study.metrics(rgb,output,y,x)
            assert abs(components["hole_mae"]-
                       (2816*components["boundary_mae"]+6400*components["interior_mae"])/9216)<2e-7
            writer.writerow(dict(zip(keys,key),model=model,**components))
            if i%10==0 or i==len(todos):
                print(model,f"{i}/{len(todos)}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=("LaMa","MI-GAN"))
    run(parser.parse_args().model)
