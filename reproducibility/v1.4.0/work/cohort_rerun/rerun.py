"""Replay frozen mask placements with two reference-safe inference paths."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "work/inference_validation"))
from validate import (Lama, ForwardORT, adapt_lama, cross_jump, fill, lama_provider,
                      read_camvid, study)

MODELS = ROOT / "mask_coverage_metric_study/models"
ARCHIVES = {
    "ADE20K-primary": ROOT / "output/urban-mask-placement/evidence/per_image.csv",
    "ADE20K-holdout": ROOT / "tmp/urban_full/holdout/per_image.csv",
    "CamVid": ROOT / "tmp/urban_full/camvid/results/per_image.csv",
}
PREBLEND = "/Resize_2_output_0"


def jobs():
    result = {}
    for cohort, path in ARCHIVES.items():
        with path.open() as stream:
            for row in csv.DictReader(stream):
                key = cohort, row["image"], row["placement"]
                item = result.setdefault(key, dict(x=int(row["x"]), y=int(row["y"]), archived={}))
                assert (item["x"], item["y"]) == (int(row["x"]), int(row["y"]))
                assert row["model"] not in item["archived"]
                item["archived"][row["model"]] = {
                    field: float(row[field]) for field in ("boundary_mae", "interior_mae", "hole_mae")}
                item["group"] = row["scene"]
    assert len(result) == 800 and all(len(r["archived"]) == 2 for r in result.values())
    with (ROOT / "work/matched_placement/results/design.csv").open() as stream:
        matched = list(csv.DictReader(stream))
    with (ROOT / "work/matched_placement/results/inference.csv").open() as stream:
        matched_scores = {(r["dataset"], r["image"], r["placement"], r["model"]): r
                          for r in csv.DictReader(stream)}
    for row in matched:
        dataset, stem, placement = row["dataset"], row["image"], row["placement"]
        result[f"{dataset}-matched", stem, placement] = dict(
            x=int(row["x"]), y=int(row["y"]), group=row["group"],
            archived={m: {field: float(matched_scores[dataset, stem, placement, m][field])
                          for field in ("boundary_mae", "interior_mae", "hole_mae")}
                      for m in study.MODELS})
    assert len(matched) == 144 and len(result) == 944
    return result


def build_migan(threads):
    name, digest = study.MODELS["MI-GAN"]
    path = MODELS / name
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    graph = onnx.load(path)
    graph.graph.output.append(helper.make_tensor_value_info(
        PREBLEND, TensorProto.FLOAT, [1, 3, None, None]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    options.log_severity_level = 3
    return ort.InferenceSession(graph.SerializeToString(), sess_options=options,
                                providers=["CPUExecutionProvider"])


def lama_predictions(runner, image, hole):
    yield "LaMa-Zoo", adapt_lama(lama_provider(runner, image, hole))


def migan_predictions(engine, image, hole):
    image_tensor = image.transpose(2, 0, 1)[None]
    mask = np.where(hole, 0, 255).astype(np.uint8)[None, None]
    native, preblend = engine.run(["result", PREBLEND], {"image": image_tensor, "mask": mask})
    assert preblend.shape == image_tensor.shape, "Expected full crop at this evaluation size"
    yield "MI-GAN-zero-blend", native[0].transpose(1, 2, 0)
    yield "MI-GAN-zero-hard", np.clip(preblend[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)


def run(args):
    jobs_by_key = jobs()
    if args.model == "LaMa":
        name, digest = study.MODELS["LaMa"]
        runner = Lama.__new__(Lama)
        if args.mps:
            from accelerate_lama import TorchLaMa
            runner._model = TorchLaMa(HERE / "static-basic.onnx", device="mps")
        else:
            engine = study.session(MODELS / name, digest, args.threads)
            runner._model = ForwardORT(engine)

        def predict(image, hole):
            return lama_predictions(runner, image, hole)
    else:
        engine = build_migan(args.threads)

        def predict(image, hole):
            return migan_predictions(engine, image, hole)

    prefix = args.model + ("-mps" if args.mps else "")
    path = HERE / f"{prefix}-{args.shard}of{args.shards}.jsonl"
    done = set()
    for previously_completed in args.resume_from + [path]:
        if previously_completed.exists():
            with previously_completed.open() as stream:
                done.update(tuple(json.loads(line)["key"]) for line in stream)
    ordered_cohorts = defaultdict(list)
    for key in jobs_by_key:
        ordered_cohorts[key[0]].append(key)
    remaining = []
    for i in range(max(map(len, ordered_cohorts.values()))):
        if i // 2 % args.shards != args.shard:
            continue
        remaining.extend(keys[i] for keys in ordered_cohorts.values()
                         if i < len(keys) and keys[i] not in done)
    if args.limit:
        remaining = remaining[:args.limit]
    start = time.monotonic()
    images = {}
    cached = {}
    with (ZipFile(ROOT / "tmp/urban_full/camvid/camvid.zip") as camvid,
          path.open("a", buffering=1) as stream):
        for i, key in enumerate(remaining, 1):
            cohort, stem, _ = key
            metadata = jobs_by_key[key]
            x, y = metadata["x"], metadata["y"]
            image = images.get(stem)
            if image is None:
                image = (read_camvid(camvid, stem) if cohort.startswith("CamVid")
                         else study.load_pair(ROOT / "ADEChallengeData2016", stem)[0])
                images[stem] = image
            hole = np.zeros((study.SIZE, study.SIZE), dtype=bool)
            hole[y:y+study.SIDE, x:x+study.SIDE] = True
            sanitized = fill(image, hole, 0)
            score_key = stem, x, y
            scores = cached.get(score_key)
            if scores is None:
                scores = {}
                for mode, prediction in predict(sanitized, hole):
                    output = np.where(hole[..., None], prediction, image)
                    assert np.array_equal(output[~hole], image[~hole])
                    scores[mode] = dict(study.metrics(image, output, y, x),
                                        seam_jump_255=cross_jump(output, y, x))
                cached[score_key] = scores
            if args.model == "MI-GAN":
                # The native blend in the instrumented graph must reproduce the archived score.
                expected = metadata["archived"]["MI-GAN"]
                error = max(abs(v - scores["MI-GAN-zero-blend"][k]) for k, v in expected.items())
                assert error < 2e-7, (key, error)
            stream.write(json.dumps(dict(key=key, scores=scores,
                                         backend="torch-mps" if args.mps else "ort-cpu")) + "\n")
            if i == 1 or i % 10 == 0 or i == len(remaining):
                print(f"{args.model} {args.shard}/{args.shards}: {i}/{len(remaining)} "
                      f"in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=tuple(study.MODELS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mps", action="store_true")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume-from", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards
    assert not args.mps or args.model == "LaMa"
    run(args)
