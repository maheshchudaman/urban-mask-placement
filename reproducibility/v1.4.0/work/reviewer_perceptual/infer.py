"""Recreate corrected predictions, keeping the matched RGB crops and audit hashes."""
import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import islice
import json
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from design import HERE, ROOT, SOURCE, MODELS, digest, rows
sys.path.insert(0, str(HERE.parent / "cohort_rerun"))
from rerun import (MODELS as CHECKPOINTS, ForwardORT, Lama, build_migan, fill,
                   lama_predictions, migan_predictions, read_camvid, study)

DATASET = ROOT / "ADEChallengeData2016"
CAMVID = ROOT / "tmp/urban_full/camvid/camvid.zip"


def predictor(model, threads):
    if model == "LaMa":
        name, sha = study.MODELS[model]
        runner = Lama.__new__(Lama)
        runner._model = ForwardORT(study.session(CHECKPOINTS / name, sha, threads))
        return lambda image, hole: dict(lama_predictions(runner, image, hole))[MODELS[model]]
    engine = build_migan(threads)
    return lambda image, hole: dict(migan_predictions(engine, image, hole))[MODELS[model]]


def hash_pixels(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    hashes = json.loads((HERE / "design_sha256.json").read_text())
    assert all(digest(HERE / f) == v for f, v in hashes.items())
    frozen = {(r["cohort"], r["image"], r["placement"]): float(r["boundary_mae"])
              for r in rows(SOURCE) if r["pipeline"] == MODELS[args.model]}
    predict = predictor(args.model, args.threads)
    folder = HERE / "crops"
    folder.mkdir(exist_ok=True)
    plan = defaultdict(list)
    for r in rows(HERE / "placements.csv"):
        plan[(r["dataset"], r["image"])].append(r)
    log = HERE / f"{args.model}_{args.worker}of{args.total}.csv"
    with ZipFile(CAMVID) as archive, log.open("w", newline="", buffering=1) as stream:
        fields = ("cohort", "image", "placement", "model", "boundary_mae", "frozen_boundary_mae",
                  "reference_crop", "output_crop", "reference_pixels_sha256", "output_pixels_sha256")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (dataset, image), placements in islice(plan.items(), args.worker, None, args.total):
            rgb = (study.load_pair(DATASET, image)[0] if dataset == "ADE20K" else read_camvid(archive, image))
            for r in placements:
                x, y = int(r["x"]), int(r["y"])
                hole = np.zeros((256, 256), dtype=bool)
                hole[y:y+96, x:x+96] = True
                result = np.where(hole[..., None], predict(fill(rgb, hole, 0), hole), rgb)
                assert np.array_equal(result[~hole], rgb[~hole])
                score = study.metrics(rgb, result, y, x)["boundary_mae"]
                identity = (r["cohort"], image, r["placement"])
                previous = frozen[identity]
                assert abs(score - previous) * 100 < 0.001, (identity, score, previous)
                cut = np.s_[y-16:y+112, x-16:x+112]
                a, b = rgb[cut], result[cut]
                assert a.shape == b.shape == (128, 128, 3)
                stem = f'{image}_{r["placement"]}'
                ref, out = f"{stem}_reference.png", f"{stem}_{args.model}.png"
                if args.model == "LaMa":
                    Image.fromarray(a).save(folder / ref)
                Image.fromarray(b).save(folder / out)
                writer.writerow(dict(zip(fields[:3], identity), model=args.model,
                                     boundary_mae=score, frozen_boundary_mae=previous, reference_crop=ref, output_crop=out,
                                     reference_pixels_sha256=hash_pixels(a), output_pixels_sha256=hash_pixels(b)))
            print(args.model, args.worker, image, flush=True)


if __name__ == "__main__":
    main()
