"""Fixed-shape LaMa evaluator using the checkpoint's layers and orthonormal FFTs."""
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
import torch.nn.functional as F

class TorchLaMa:
    def __init__(self, path, device):
        graph = onnx.load(path).graph
        self.device = device
        self.output = graph.output[0].name
        constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
        raw_producers = {v: n for n in graph.node for v in n.output}
        replacements = {}
        for n in graph.node:
            if n.name.endswith("/fu/rttn/MatMul"):
                p = n.name.removesuffix("rttn/MatMul")
                replacements[p+"Transpose_output_0"] = ("RFFT", [n.input[0]], {})
                replacements[p+"Transpose_10_output_0"] = ("IRFFT", [p+"Reshape_1_output_0"], {})
        assert len(replacements) == 72
        tasks = []
        known = set(constants) | {v.name for v in graph.input}

        def visit(name):
            if name in known:
                return
            if name in replacements:
                op, inputs, attrs = replacements[name]
            else:
                node = raw_producers[name]
                assert len(node.output) == 1
                op, inputs = node.op_type, list(node.input)
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            for input_name in inputs:
                if input_name:
                    visit(input_name)
            if op == "DequantizeLinear":
                data, scale, zp = (constants[i] for i in inputs)
                axis, block = attrs["axis"], attrs["block_size"]
                scale, zp = (np.take(t, np.arange(data.shape[axis])//block, axis=axis)
                             for t in (scale, zp))
                constants[name] = (data.astype(np.float32)-zp.astype(np.float32))*scale
            elif all(x in constants for x in inputs) and op == "Reshape":
                a, shape = (constants[x] for x in inputs)
                constants[name] = a.reshape(shape)
            else:
                tasks.append((op, inputs, attrs, name))
            known.add(name)

        visit(self.output)
        print("Torch layers", Counter(t[0] for t in tasks), flush=True)
        instructions = []
        compile_time = {}
        refs = Counter(x for _, names, _, _ in tasks for x in names)
        structural = {"Reshape": {1}, "Pad": {1}, "Squeeze": {1}, "Unsqueeze": {1},
                      "Gather": {1}}
        for op, inputs, attrs, dest in tasks:
            prepared = {}
            for i, name in enumerate(inputs):
                if name and name in constants:
                    if i in structural.get(op, ()):
                        prepared[i] = constants[name]
                    else:
                        if name not in compile_time:
                            compile_time[name] = torch.from_numpy(constants[name].copy()).to(device)
                        prepared[i] = compile_time[name]
            instructions.append((op, inputs, attrs, dest, prepared))
        self.instructions = instructions
        self.refs = refs
        self.feed = {}

    def setInput(self, tensor, name):
        self.feed[name] = tensor

    @torch.inference_mode()
    def forward(self):
        values = {k: torch.from_numpy(v).to(self.device) for k, v in self.feed.items()}
        refs = self.refs.copy()
        for op, names, a, result, ready in self.instructions:
            x = [ready[i] if i in ready else values[name] if name else None
                 for i, name in enumerate(names)]
            if op == "Conv":
                assert a["pads"][:2] == a["pads"][2:]
                out = F.conv2d(x[0], x[1], x[2] if len(x) > 2 else None,
                               a["strides"], a["pads"][:2], a["dilations"], a["group"])
            elif op == "ConvTranspose":
                assert a["pads"][:2] == a["pads"][2:]
                out = F.conv_transpose2d(x[0], x[1], x[2], a["strides"], a["pads"][:2],
                                         a["output_padding"], a["group"], a["dilations"])
            elif op == "RFFT":
                out = torch.view_as_real(torch.fft.rfft2(x[0], norm="ortho")).permute(0, 1, 4, 2, 3)
            elif op == "IRFFT":
                z = torch.view_as_complex(x[0].permute(0, 1, 3, 4, 2).contiguous())
                out = torch.fft.irfft2(z, norm="ortho")
            elif op == "Pad":
                pad = x[1].reshape(2,4)
                assert not pad[:, :2].any() and a["mode"] == b"reflect"
                out = F.pad(x[0], [int(v) for v in pad[:, 3]] + [int(v) for v in pad[:, 2]],
                            mode="reflect")
            elif op == "Reshape":
                shape = [int(n) or x[0].shape[j] for j, n in enumerate(x[1])]
                out = x[0].reshape(shape)
            elif op == "BatchNormalization":
                out = F.batch_norm(x[0], x[3], x[4], x[1], x[2], eps=a["epsilon"])
            elif op == "Relu":
                out = torch.relu(x[0])
            elif op == "Add":
                out = x[0]+x[1]
            elif op == "Sub":
                out = x[0]-x[1]
            elif op == "Mul":
                out = x[0]*x[1]
            elif op == "Concat":
                out = torch.cat(x, dim=a["axis"])
            elif op == "Transpose":
                out = x[0].permute(a["perm"])
            elif op == "Sigmoid":
                out = torch.sigmoid(x[0])
            elif op == "Clip":
                out = torch.clamp(x[0], min=x[1], max=x[2])
            else:
                raise ValueError((op, result))
            values[result] = out
            for i, name in enumerate(names):
                if i not in ready and name:
                    refs[name] -= 1
                    if refs[name] == 0:
                        del values[name]
        self.raw = values[self.output].cpu().numpy()
        return self.raw

