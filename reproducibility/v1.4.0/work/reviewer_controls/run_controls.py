"""Replay matched fill conditions and score two deterministic controls."""
import argparse
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "work/cohort_rerun"))
from rerun import ARCHIVES, MODELS, ForwardORT, Lama, build_migan, fill, jobs, lama_predictions, migan_predictions, read_camvid, study

FIELDS = ("boundary_mae", "interior_mae", "hole_mae")


def original_gray_cases():
    path = ROOT / "output/urban-mask-placement/evidence/gray_fill/per_image.csv"
    with path.open() as stream:
        cases = {(r["image"], r["placement"]): (int(r["x"]), int(r["y"])) for r in csv.DictReader(stream)}
    assert len(cases) == 32 and len({i for i, _ in cases}) == 16
    return cases


def make_mask(x, y):
    hole = np.zeros((256, 256), dtype=bool)
    hole[y:y+96, x:x+96] = True
    return hole


def observed_boundary_color(image, x, y):
    right, bottom = x+96, y+96
    pixels = np.concatenate((image[y-1, x:right], image[bottom, x:right],
                             image[y:bottom, x-1], image[y:bottom, right]))
    assert pixels.shape == (384, 3)
    return np.rint(pixels.mean(axis=0)).astype(np.uint8)


def score(reference, result, hole, x, y):
    assert np.array_equal(reference[~hole], result[~hole])
    errors = study.metrics(reference, result, y, x)
    expected = (2816*errors["boundary_mae"] + 6400*errors["interior_mae"]) / 9216
    assert abs(expected - errors["hole_mae"]) < 2e-7
    return errors


def baselines():
    with (ZipFile(ROOT / "tmp/urban_full/camvid/camvid.zip") as camvid,
          (HERE / "baseline_scores.csv").open("w") as stream):
        writer = csv.DictWriter(stream, fieldnames=["cohort","image","placement","group","x","y",
                                                    "control","r","g","b", *FIELDS])
        writer.writeheader()
        images = {}
        for (cohort, stem, placement), design in jobs().items():
            if cohort not in ARCHIVES:
                continue
            image = images.get(stem)
            if image is None:
                image = (read_camvid(camvid, stem) if cohort == "CamVid"
                         else study.load_pair(ROOT / "ADEChallengeData2016", stem)[0])
                images[stem] = image
            x, y = design["x"], design["y"]
            hole = make_mask(x, y)
            for name, color in (("Zero fill", np.zeros(3, np.uint8)),
                                ("Local color", observed_boundary_color(image, x, y))):
                result = fill(image, hole, color)
                writer.writerow(dict(cohort=cohort, image=stem, placement=placement,
                                     group=design["group"], x=x, y=y, control=name,
                                     r=int(color[0]), g=int(color[1]), b=int(color[2]),
                                     **score(image, result, hole, x, y)))


def gray(model, wrapper, threads):
    version = ort.__version__
    if model == "LaMa":
        name, digest = study.MODELS[model]
        engine = study.session(MODELS / name, digest, threads)
        runner = Lama.__new__(Lama)
        runner._model = ForwardORT(engine)
    else:
        engine = build_migan(threads)
    options = engine.get_session_options()
    assert options.intra_op_num_threads == threads and options.inter_op_num_threads == 1
    assert engine.get_providers() == ["CPUExecutionProvider"]
    expected = jobs()
    path = HERE / f"gray_{model}_{wrapper}.csv"
    with path.open("w", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=["model","pipeline","image","placement","x","y","fill",
                                                    "runtime","intra_threads","inter_threads","max_rgb_change",
                                                    "pixels_changed",*FIELDS])
        writer.writeheader()
        for i, ((stem, placement), (x, y)) in enumerate(original_gray_cases().items(), 1):
            design = expected["ADE20K-primary", stem, placement]
            assert (x,y) == (design["x"],design["y"])
            rgb = study.load_pair(ROOT / "ADEChallengeData2016", stem)[0]
            hole = make_mask(x, y)
            zero_results = {}
            for value in (0, 127):
                image = fill(rgb, hole, value)
                if model == "LaMa" and wrapper == "archived":
                    predictions = [("LaMa-archived", study.infer(model, engine, image, hole))]
                elif model == "LaMa":
                    predictions = lama_predictions(runner, image, hole)
                else:
                    predictions = migan_predictions(engine, image, hole)
                for name, predicted in predictions:
                    output = np.where(hole[..., None], predicted, rgb)
                    if value == 0:
                        zero_results[name] = output
                    difference = np.abs(output[hole].astype(np.int16)-zero_results[name][hole])
                    writer.writerow(dict(model=model, pipeline=name, image=stem, placement=placement,
                                         x=x, y=y, fill=value, runtime=version,
                                         intra_threads=options.intra_op_num_threads,
                                         inter_threads=options.inter_op_num_threads,
                                         max_rgb_change=int(difference.max()),
                                         pixels_changed=int((difference.max(axis=1)>0).sum()),
                                         **score(rgb, output, hole, x, y)))
            if i == 1 or i % 8 == 0:
                print(f"{model} {wrapper}: {i}/32 masks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("baselines", "LaMa", "MI-GAN"))
    parser.add_argument("--wrapper", choices=("archived", "corrected"), default="corrected")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.job == "baselines":
        baselines()
    else:
        gray(args.job, args.wrapper, args.threads)
