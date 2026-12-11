"""Compare archived and provider inpainting on archived evaluation rasters."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "output/urban-mask-placement"))
import urban_boundary_experiment as study
from lama import Lama

HERE = Path(__file__).resolve().parent
FIGURE_IDS = ("ADE_val_00000787", "ADE_val_00000857")


def fill(image, hole, value):
    result = image.copy()
    result[hole] = value
    return result


def migan_provider(engine, image, hole):
    tensor = np.expand_dims(image, 0).transpose(0, 3, 1, 2)
    mask = np.expand_dims(np.where(hole, 0, 255).astype(np.uint8), (0, 1))
    return engine.run(None, {"image": tensor, "mask": mask})[0][0].transpose(1, 2, 0)


class ForwardORT:
    """Execute the Zoo runner's prepared blobs with the benchmark backend."""
    def __init__(self, engine):
        self.engine = engine
        self.inputs = {}

    def setInput(self, tensor, name):
        self.inputs[name] = tensor

    def forward(self):
        self.raw = self.engine.run(None, self.inputs)[0]
        return self.raw


def make_lama_runners(path, engine):
    zoo_ort = Lama.__new__(Lama)
    zoo_ort._model = ForwardORT(engine)
    try:
        zoo = Lama(modelPath=str(path))
        image = np.full((256, 256, 3), 127, np.uint8)
        mask = np.zeros((256, 256), np.uint8)
        mask[80:176, 80:176] = 255
        zoo.infer(image, mask)
    except cv.error as error:
        print(f"OpenCV DNN failed: {error}", flush=True)
        return zoo_ort, None
    return zoo_ort, zoo


def lama_provider(runner, image, hole):
    return runner.infer(np.ascontiguousarray(image[..., ::-1]),
                        hole.astype(np.uint8) * 255)[..., ::-1]


def adapt_lama(output):
    return cv.resize(np.ascontiguousarray(output), (256, 256), interpolation=cv.INTER_LINEAR)


def cross_jump(image, y, x):
    a = image.astype(np.float32)
    z, w = y + 96, x + 96
    jumps = np.concatenate((a[y, x:w] - a[y - 1, x:w],
                            a[z - 1, x:w] - a[z, x:w],
                            a[y:z, x] - a[y:z, x - 1],
                            a[y:z, w - 1] - a[y:z, w]))
    return float(np.abs(jumps).mean())


def pixel_difference(a, b, region):
    delta = np.abs(a[region].astype(np.int16) - b[region].astype(np.int16))
    return {"mae_255": float(delta.mean()), "maximum_255": int(delta.max()),
            "pixels_changed": int(np.count_nonzero(np.any(delta, axis=1)))}


def read_camvid(archive, stem):
    path, = [n for n in archive.namelist() if n.endswith(f"/701_StillsRaw_full/{stem}.png")]
    with Image.open(io.BytesIO(archive.read(path))) as image:
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        return np.asarray(image.convert("RGB").crop((left, top, left + side, top + side))
                          .resize((256, 256), Image.Resampling.BILINEAR))


def cases(archive, full):
    primary = ROOT / "output/urban-mask-placement/evidence/per_image.csv"
    holdout = ROOT / "tmp/urban_full/holdout/per_image.csv"
    camvid = ROOT / "tmp/urban_full/camvid/results/per_image.csv"
    subsets = ((primary, None if full else set(FIGURE_IDS)),
               (holdout, None if full else set()),
               (camvid, None if full else {"0001TP_006720"}))
    for path, ids in subsets:
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        scores = {(r["model"], r["image"], r["placement"]): r for r in rows}
        for row in rows:
            stem, placement = row["image"], row["placement"]
            if row["model"] != "LaMa" or ids is not None and stem not in ids:
                continue
            if path == camvid:
                image = read_camvid(archive, stem)
            else:
                image, _ = study.load_pair(ROOT / "ADEChallengeData2016", stem)
            yield stem, placement, image, int(row["y"]), int(row["x"]), scores


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--full", action="store_true")
    config = args.parse_args()
    models = ROOT / "mask_coverage_metric_study/models"
    engines = {model: study.session(models / filename, digest, 4)
               for model, (filename, digest) in study.MODELS.items()}
    zoo_ort, zoo = make_lama_runners(models / study.MODELS["LaMa"][0], engines["LaMa"])
    header = {"opencv": cv.__version__, "onnxruntime": study.ort.__version__,
              "numpy": np.__version__, "opencv_dnn": zoo is not None,
              "zoo_runner_sha256": hashlib.sha256((HERE / "lama.py").read_bytes()).hexdigest(),
              "checkpoints_sha256": {m: v[1] for m, v in study.MODELS.items()}}
    print(json.dumps(header), flush=True)
    arrays = HERE / "images"
    arrays.mkdir(exist_ok=True)
    out = HERE / ("full.jsonl" if config.full else "validation.jsonl")
    with (ZipFile(ROOT / "tmp/urban_full/camvid/camvid.zip") as archive,
          out.open("w") as results):
        results.write(json.dumps(header) + "\n")
        for i, (stem, placement, image, y, x, scores) in enumerate(cases(archive, config.full)):
            hole = np.zeros((256, 256), dtype=bool)
            hole[y:y + 96, x:x + 96] = True
            ring = hole.copy()
            ring[y+8:y+88, x+8:x+88] = False
            interior = hole & ~ring
            sanitized = fill(image, hole, 0)
            noise = np.random.default_rng(4267 + i).integers(0, 256, (9216, 3), dtype=np.uint8)
            altered = {name: fill(image, hole, value) for name, value in
                       (("noise", noise), ("white", 255), ("gray", 127))}
            modes = {}
            for model, engine in engines.items():
                quantiles = {}
                if model == "LaMa":
                    raw_supplied = lama_provider(zoo_ort, image, hole)
                    quantiles["raw_float_min_max"] = [float(zoo_ort._model.raw.min()),
                                                       float(zoo_ort._model.raw.max())]
                    native = adapt_lama(raw_supplied)
                    safe = adapt_lama(lama_provider(zoo_ort, sanitized, hole))
                    if zoo is not None:
                        reference_native = adapt_lama(lama_provider(zoo, image, hole))
                        reference_safe = adapt_lama(lama_provider(zoo, sanitized, hole))
                        backend = pixel_difference(reference_native, native, hole)
                        native, safe = reference_native, reference_safe

                    def as_provider(im):
                        return adapt_lama(lama_provider(zoo or zoo_ort, im, hole))
                else:
                    native = migan_provider(engine, image, hole)
                    safe = migan_provider(engine, sanitized, hole)
                    backend = None

                    def as_provider(im):
                        return migan_provider(engine, im, hole)

                scored = {}
                if model != "LaMa" or zoo is None:
                    backend = None
                legacy = study.infer(model, engine, sanitized, hole)
                original = scores[model, stem, placement]
                legacy_scores = study.metrics(image, legacy, y, x)
                assert max(abs(v - float(original[k])) for k, v in legacy_scores.items()) < 2e-7
                for mode, output in (("legacy", legacy), ("provider", native), ("provider_zero", safe)):
                    composite = np.where(hole[..., None], output, image)
                    modes[model, mode] = composite
                    patch = composite[hole]
                    scored[mode] = dict(study.metrics(image, composite, y, x),
                                        seam_jump_255=cross_jump(composite, y, x),
                                        hole_mean_255=float(patch.mean()),
                                        mean_spatial_channel_sd_255=float(patch.std(axis=0).mean()),
                                        outside_raw=pixel_difference(output, image, ~hole))
                differences = {}
                for name, a, b in (("legacy_vs_provider", legacy, native),
                                   ("legacy_vs_provider_zero", legacy, safe),
                                   ("provider_vs_provider_zero", native, safe)):
                    differences[name] = {r: pixel_difference(a, b, mask)
                                         for r, mask in (("hole", hole), ("ring", ring), ("interior", interior))}
                invariance = {}
                if not config.full or stem in FIGURE_IDS:
                    for name, changed in altered.items():
                        assert np.array_equal(fill(changed, hole, 0), sanitized)
                        actual_legacy = study.infer(model, engine, fill(changed, hole, 0), hole)
                        actual_provider = as_provider(changed)
                        invariance[name] = {"zero_filled_legacy": pixel_difference(legacy, actual_legacy, hole),
                                            "provider": pixel_difference(native, actual_provider, hole),
                                            "provider_interior": pixel_difference(native, actual_provider, interior)}
                record = dict(image=stem, placement=placement, x=x, y=y, model=model,
                              reference_seam_jump_255=cross_jump(image, y, x),
                              scored=scored, differences=differences, invariance=invariance,
                              zoo_dnn_vs_ort=backend, **quantiles)
                results.write(json.dumps(record) + "\n")
                results.flush()
            if stem in FIGURE_IDS:
                Image.fromarray(image).save(arrays / f"{stem}_{placement}_reference.png")
                for (model, mode), result in modes.items():
                    Image.fromarray(result).save(arrays / f"{stem}_{placement}_{model}_{mode}.png")
            print(i + 1, stem, placement, flush=True)


if __name__ == "__main__":
    main()
