"""Specialize the fingerprinted ONNX checkpoint at batch size one."""
import hashlib

import onnx
import onnxruntime as ort

from rerun import HERE, MODELS, study


def main():
    name, digest = study.MODELS["LaMa"]
    source = MODELS / name
    with source.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    model = onnx.load(source)
    for value in model.graph.input:
        value.type.tensor_type.shape.dim[0].dim_value = 1
    model = onnx.shape_inference.infer_shapes(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(HERE / "static-basic.onnx")
    options.log_severity_level = 3
    ort.InferenceSession(model.SerializeToString(), sess_options=options,
                         providers=["CPUExecutionProvider"])


if __name__ == "__main__":
    main()
