"""Score the locked placements using the existing corrected pipelines."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from design import DATASET, HERE, digest, rows, study
from rerun import (ForwardORT, Lama, MODELS, build_migan, fill, lama_predictions, migan_predictions)
from validate import cross_jump

PIPELINES = {"LaMa": "LaMa-Zoo", "MI-GAN": "MI-GAN-zero-hard"}


def predict(model):
    if model == "LaMa":
        name, sha = study.MODELS[model]
        runner = Lama.__new__(Lama)
        runner._model = ForwardORT(study.session(MODELS / name, sha, 4))

        def run(image, hole):
            return dict(lama_predictions(runner, image, hole))[PIPELINES[model]]
    else:
        runner = build_migan(4)

        def run(image, hole):
            return dict(migan_predictions(runner, image, hole))[PIPELINES[model]]
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PIPELINES)
    parser.add_argument("--first-image", type=int, default=1)
    parser.add_argument("--last-image", type=int)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    frozen = json.loads((HERE / "design_hashes.json").read_text())
    assert all(digest(HERE / path) == sha for path, sha in frozen.items())
    plan = defaultdict(list)
    for r in rows(HERE / "placements.csv"):
        plan[r["image"]].append(r)
    last = args.last_image or len(plan)
    if not 1 <= args.first_image <= last <= len(plan):
        parser.error("image bounds are one-based and inclusive")
    path = args.log or HERE / f"scores_{args.model}.jsonl"
    done = set()
    if path.exists():
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                assert r["placement_sha256"] == frozen["placements.csv"]
                done.add((r["image"], r["role"]))
    run = predict(args.model)
    started = time.monotonic()
    with path.open("a", buffering=1) as stream:
        for i, (name, placements) in enumerate(plan.items(), 1):
            if not args.first_image <= i <= last or all((name, r["role"]) in done for r in placements):
                continue
            rgb, _ = study.load_pair(DATASET, name)
            for r in placements:
                if (name, r["role"]) in done:
                    continue
                x, y = int(r["x"]), int(r["y"])
                hole = np.zeros(rgb.shape[:2], dtype=bool)
                hole[y:y+96, x:x+96] = True
                completed = np.where(hole[..., None], run(fill(rgb, hole, 0), hole), rgb)
                assert np.array_equal(completed[~hole], rgb[~hole])
                score = dict(**r, **study.metrics(rgb, completed, y, x),
                             seam_jump_255=cross_jump(completed, y, x), model=args.model,
                             pipeline=PIPELINES[args.model], runtime=study.ort.__version__,
                             intra_threads=4, inter_threads=1, placement_sha256=frozen["placements.csv"])
                stream.write(json.dumps(score) + "\n")
            if i == args.first_image or i % 5 == 0 or i == last:
                print(args.model, i, "of", len(plan), "images", round(time.monotonic()-started, 1), "seconds",
                      flush=True)


if __name__ == "__main__":
    main()
