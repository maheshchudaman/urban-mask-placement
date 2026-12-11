"""Inspect generator inputs and blending weights in the unchanged MI-GAN graph."""
import csv
import json

import cv2 as cv
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

from validate import FIGURE_IDS, HERE, ROOT, fill, study


def main():
    model = onnx.load(ROOT / "mask_coverage_metric_study/models/migan_pipeline_v2.onnx")
    tensors = [
        ("/Slice_2_output_0", TensorProto.UINT8, [1, 3, None, None]),
        ("/Concat_23_output_0", TensorProto.FLOAT, [1, 4, 512, 512]),
        ("/Div_5_output_0", TensorProto.FLOAT, [1, 1, None, None]),
    ]
    for name, dtype, shape in tensors:
        model.graph.output.append(helper.make_tensor_value_info(name, dtype, shape))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    path = ROOT / "output/urban-mask-placement/evidence/per_image.csv"
    with path.open() as source:
        cases = [r for r in csv.DictReader(source) if r["model"] == "MI-GAN" and r["image"] in FIGURE_IDS]
    results = []
    for row in cases:
        stem, x, y = row["image"], int(row["x"]), int(row["y"])
        image, _ = study.load_pair(ROOT / "ADEChallengeData2016", stem)
        hole = np.zeros((256, 256), dtype=bool)
        hole[y:y+96, x:x+96] = True
        feeds = {"mask": np.where(hole, 0, 255).astype(np.uint8)[None, None]}

        def run(value):
            feeds["image"] = value.transpose(2, 0, 1)[None]
            return session.run([name for name, _, _ in tensors], feeds)

        crop, generator, alpha = run(image)
        _, zero_generator, _ = run(fill(image, hole, 0))
        _, white_generator, _ = run(fill(image, hole, 255))
        d = np.any(generator[0, 1:] != white_generator[0, 1:], axis=0)
        hole512 = generator[0, 0] < 0
        alpha = alpha[0, 0]
        yy, xx = np.indices(hole.shape)
        depth = np.minimum.reduce([yy-y, xx-x, y+95-yy, x+95-xx])
        zoo = cv.dnn.blobFromImage(hole.astype(np.uint8) * 255, scalefactor=1.0,
                                    size=(512, 512), mean=(0,), swapRB=False, crop=False)[0, 0] > 0
        study_mask = np.repeat(np.repeat(hole, 2, axis=0), 2, axis=1)
        results.append({"image": stem, "placement": row["placement"], "crop": list(crop.shape),
                        "zoo_mask_pixels": int(zoo.sum()), "study_mask_pixels": int(study_mask.sum()),
                        "migan_generator_mask_pixels": int(hole512.sum()),
                        "migan_generator_pixels_changed_inside_versus_white": int(np.sum(d & hole512)),
                        "migan_generator_pixels_changed_outside_versus_white": int(np.sum(d & ~hole512)),
                        "migan_zero_vs_source_generator_max_float": float(np.abs(generator-zero_generator).max()),
                        "migan_source_weight_along_edge_center": [float(alpha[y+k, x+48]) for k in range(5)],
                        "migan_inside_source_weight_positive_by_depth":
                            [int(np.count_nonzero((depth == k) & (alpha > 0))) for k in range(5)]})
    (HERE / "graph_check.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
