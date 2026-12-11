"""Pixel-level comparison of the accelerated LaMa evaluator and CPU ONNX reference."""
from collections import defaultdict
import json
from zipfile import ZipFile

import numpy as np

from accelerate_lama import TorchLaMa
from rerun import HERE, ROOT, MODELS, ForwardORT, Lama, adapt_lama, fill, jobs, lama_provider, read_camvid, study


def main():
    buckets = defaultdict(list)
    plan = jobs()
    for key in plan:
        buckets[key[0]].append(key)
    select = [keys[j] for keys in buckets.values() for j in (0, len(keys)//3, len(keys)-1)]
    name, digest = study.MODELS["LaMa"]
    cpu = Lama.__new__(Lama)
    cpu._model = ForwardORT(study.session(MODELS / name, digest, 3))
    gpu = Lama.__new__(Lama)
    gpu._model = TorchLaMa(HERE / "static-basic.onnx", device="mps")
    evidence = []
    with ZipFile(ROOT / "tmp/urban_full/camvid/camvid.zip") as camvid:
        for cohort, stem, placement in select:
            image = (read_camvid(camvid, stem) if cohort.startswith("CamVid")
                     else study.load_pair(ROOT / "ADEChallengeData2016", stem)[0])
            x, y = (plan[cohort, stem, placement][v] for v in ("x", "y"))
            hole = np.zeros(image.shape[:2], bool)
            hole[y:y+96, x:x+96] = True
            masked = fill(image, hole, 0)
            cpu_image = adapt_lama(lama_provider(cpu, masked, hole))
            gpu_image = adapt_lama(lama_provider(gpu, masked, hole))
            max_float = float(np.abs(cpu._model.raw - gpu._model.raw).max())
            delta = np.abs(cpu_image[hole].astype(np.int16) - gpu_image[hole].astype(np.int16))
            a, b = [study.metrics(image, v, y, x) for v in (cpu_image, gpu_image)]
            record = {"key": [cohort, stem, placement], "float_output_max_difference_255": max_float,
                      "max_8bit_difference": int(delta.max()),
                      "mean_abs_8bit_difference": float(delta.mean()),
                      "changed_pixels": int(np.count_nonzero(np.any(delta, axis=1))),
                      "mae_delta_100": {k: (b[k]-a[k])*100 for k in a}}
            assert delta.max() <= 1 and max(abs(x) for x in record["mae_delta_100"].values()) < .01
            evidence.append(record)
            print(record, flush=True)
    (HERE / "backend_pixel_parity.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
