"""Regenerate frozen triplets and enumerate every admissible reference move."""
from collections import Counter
import csv
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile
from zlib import crc32

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "work/matched_placement"))
import matched_experiment as original
from camvid_replication import class_lookup, index_png

FROZEN = ROOT / "work/matched_placement/results/design.csv"
ADE_RECORDS = (ROOT / "output/urban-mask-placement/evidence/per_image.csv",
               ROOT / "tmp/urban_full/holdout/per_image.csv")
CAM_RECORDS = ROOT / "tmp/urban_full/camvid/results/per_image.csv"
CAM_ARCHIVE = ROOT / "tmp/urban_full/camvid/camvid.zip"
ADE = ROOT / "ADEChallengeData2016"
DIRECTIONS = ("E","SE","S","SW","W","NW","N","NE")


def geometry(anchor, moved):
    dx, dy = (int(moved[i] - anchor[i]) for i in range(2))
    intersection = max(0, original.SIDE-abs(dx))*max(0, original.SIDE-abs(dy))
    angle = float(np.degrees(np.arctan2(dy, dx)) % 360)
    sector = DIRECTIONS[int((angle+22.5)//45)%8]
    return dict(dx=dx,dy=dy,distance_sq=dx*dx+dy*dy,intersection=intersection,
                iou=intersection/(2*original.SIDE**2-intersection),angle_degrees=angle,sector=sector)


def find(rgb, label, stem):
    masks = original.candidate_masks(rgb, label)
    if len(masks)<3:
        return None
    xy = np.array([m[:2] for m in masks])
    score = np.array([m[3] for m in masks])
    raw = np.array([m[4] for m in masks])
    scale = raw.std(axis=0, ddof=1)
    scaled = raw / np.where(scale > 1e-10, scale, 1)
    gaps = np.abs(scaled[:,None,:]-scaled[None,:,:])
    delta = score[None,:]-score[:,None]
    distance_sq = ((xy[:,None,:]-xy[None,:,:])**2).sum(axis=-1)
    compatible = (gaps.max(axis=2)<=original.MAX_GAP) & (
        np.linalg.norm(gaps,axis=-1)<=original.MAX_DISTANCE) & (distance_sq>0)
    possible = np.argwhere(compatible & (delta>=original.MIN_SCORE_GAP))
    rng = np.random.default_rng(original.SEED + crc32(stem.encode("ascii")))
    rng.shuffle(possible,axis=0)
    for a,g in possible[np.argsort(-delta[tuple(possible.T)],kind="stable")]:
        pool = np.flatnonzero(compatible[a] & (distance_sq[a]==distance_sq[a,g]))
        pool = pool[pool != g]
        if len(pool):
            random = rng.choice(pool)
            return masks,int(a),int(g),int(random),pool,scale
    return None


def prepare():
    with FROZEN.open() as stream:
        frozen = {(r["dataset"],r["image"],r["placement"]):r for r in csv.DictReader(stream)}
    available = {}
    selected = {}
    cases = []
    for dataset in ("ADE20K","CamVid"):
        original_pairs = original.read_pairs(ADE_RECORDS if dataset=="ADE20K" else [CAM_RECORDS])
        encountered = []
        with ZipFile(CAM_ARCHIVE) as archive:
            paths = archive.namelist()
            files = index_png(paths,"701_StillsRaw_full"),index_png(paths,"LabeledApproved_full",label=True)
            name, = [n for n in paths if PurePosixPath(n).name=="label_colors.txt"]
            lookup = class_lookup(archive.read(name))
            for stem, entry in sorted(original_pairs.items()):
                group = entry["scene"]
                rgb,label = (original.load_pair(ADE,stem) if dataset=="ADE20K"
                             else original.camvid_pair(archive,files,lookup,stem))
                case = find(rgb,label,stem)
                if case is None:
                    continue
                masks,a,g,r,pool,scale = case
                encountered.append((stem,group,len(pool)))
                if (dataset,stem,"anchor") not in frozen:
                    continue
                all_rows=[]
                for role,i in (("anchor",a),("guided",g),("random",r)):
                    expected = frozen[dataset,stem,role]
                    x,y,edges,rate,_ = masks[i]
                    assert (x,y,edges,rate) == (int(expected["x"]),int(expected["y"]),
                                               int(expected["valid_edges"]),float(expected["transition_rate"]))
                    assert np.allclose(scale,[float(expected[f"scale_{f}"]) for f in original.FEATURES],
                                       rtol=0,atol=1e-14)
                for role,i in (("anchor",a),("guided",g),*(("alternative",int(i)) for i in pool)):
                    x,y,edges,rate,f = masks[i]
                    row = dict(dataset=dataset,image=stem,group=group,role=role,x=x,y=y,
                               candidate_order=i,original_random=int(i==r),valid_edges=edges,
                               transition_rate=rate, **geometry(masks[a],masks[i]),
                               descriptor_distance=float(np.linalg.norm((np.array(f)-np.array(masks[a][4]))/
                                                                         np.where(scale>1e-10,scale,1))))
                    all_rows.append(row)
                cases.extend(all_rows)
        available[dataset] = encountered
        if dataset=="ADE20K":
            indices = np.random.default_rng(original.SEED).choice(len(encountered),24,replace=False)
            expected_stems = [encountered[i][0] for i in sorted(indices)]
        else:
            expected_stems=[]
            for sequence in original.SEQUENCES:
                frames=[stem for stem,group,_ in encountered if group==sequence]
                expected_stems.extend(frames[int((i+.5)*len(frames)/6)] for i in range(6))
        assert set(expected_stems)=={i for d,i,p in frozen if d==dataset}
        selected[dataset] = expected_stems
        print(dataset,len(encountered),"eligible, 24 frozen cases reproduced",flush=True)
    assert len({(r["dataset"],r["image"]) for r in cases})==48
    with (HERE/"candidates.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=cases[0].keys())
        writer.writeheader()
        writer.writerows(cases)
    (HERE/"eligibility.json").write_text(json.dumps(dict(eligible=available,selected=selected),indent=2)+"\n")


if __name__=="__main__":
    prepare()
