"""Score the locked matched locations with the corrected checkpoints."""
import argparse
import csv
from itertools import islice
from pathlib import Path
import sys
import time

import numpy as np

from design import DATASETS, HERE, ROOT, file_hash, get_pair, rows
sys.path.insert(0, str(ROOT / "work/cohort_rerun"))
from rerun import ForwardORT, Lama, MODELS, build_migan, fill, lama_predictions, migan_predictions, study
import json


def predictor(model, threads):
    if model == "LaMa":
        name, digest = study.MODELS[model]
        runner = Lama.__new__(Lama)
        runner._model = ForwardORT(study.session(MODELS / name, digest, threads))
        return lambda rgb, hole: dict(lama_predictions(runner, rgb, hole))["LaMa-Zoo"]
    runner = build_migan(threads)
    return lambda rgb, hole: dict(migan_predictions(runner, rgb, hole))["MI-GAN-zero-hard"]


def run(dataset, model, worker, total, threads):
    frozen = json.loads((HERE / f"{dataset}_frozen.json").read_text())
    assert all(file_hash(HERE / name) == digest for name, digest in frozen.items())
    name = f"{dataset}_placements.csv"
    plan = {}
    for row in rows(HERE / name):
        plan.setdefault(row["image"], []).append(row)
    predict = predictor(model, threads)
    out = HERE / f"{dataset}_{model}_{worker}of{total}.csv"
    fields = ("image", "x", "y", "model", "boundary_mae", "interior_mae", "hole_mae", "placement_sha256")
    started = time.monotonic()
    with out.open("w", newline="", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (image, records) in enumerate(islice(plan.items(), worker, None, total), 1):
            rgb, _ = get_pair(dataset, image)
            for row in records:
                x, y = int(row["x"]), int(row["y"])
                hole = np.zeros((256, 256), dtype=bool)
                hole[y:y+96, x:x+96] = True
                prediction = np.where(hole[..., None], predict(fill(rgb, hole, 0), hole), rgb)
                assert np.array_equal(prediction[~hole], rgb[~hole])
                writer.writerow(dict(image=image, x=x, y=y, model=model, **study.metrics(rgb, prediction, y, x),
                                     placement_sha256=frozen[name]))
            if index == 1 or index % 5 == 0:
                print(dataset, model, worker, index, round(time.monotonic()-started, 1), "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("model", choices=("LaMa", "MI-GAN"))
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    run(**vars(parser.parse_args()))
