"""Export trained models to ONNX for the browser and check parity with PyTorch.

usage: python export_onnx.py [--locator CKPT] [--reader CKPT] [--ruler CKPT] [--out ../web/public/models] [--fp16 | --int8]
The head recogniser has its own exporter (head.py export).
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

import calib
from common import CH, CW, LOC_SIZE
from models import load_locator, load_reader

ROOT = Path(__file__).resolve().parent.parent


def fp16_storage(m):
    """Store large float weights as fp16 and cast them back to fp32 in-graph.

    Download size halves, but inference stays fp32: ORT folds the casts at session creation.
    Full fp16 arithmetic on WebGPU drifted enough to flip borderline cut depths.
    """
    from onnx import TensorProto, helper, numpy_helper
    g = m.graph
    new_inits, casts = [], []
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 1024:
            new_inits.append(init)
            continue
        arr = numpy_helper.to_array(init).astype(np.float16)
        h = numpy_helper.from_array(arr, init.name + "_fp16")
        new_inits.append(h)
        casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name=init.name + "_cast"))
    del g.initializer[:]
    g.initializer.extend(new_inits)
    for n in reversed(casts):
        g.node.insert(0, n)
    return m


def int8_storage(m):
    """Store convolution and linear weights as int8 with one scale per output channel, and rebuild fp32
    weights in-graph (Cast, Mul), which ORT folds at session creation: a quarter of the fp32 download
    with fp32 arithmetic. Everything else is stored as fp16.
    """
    from onnx import TensorProto, helper, numpy_helper
    g = m.graph
    matmul = {n.input[1] for n in g.node if n.op_type == "MatMul"}  # exported linear weights are (in, out)
    inits, nodes = [], []
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 1024 or len(init.dims) < 2:
            inits.append(init)
            continue
        w = numpy_helper.to_array(init)
        axis = w.ndim - 1 if init.name in matmul else 0
        scale = np.abs(w).max(axis=tuple(i for i in range(w.ndim) if i != axis), keepdims=True).clip(1e-12) / 127
        inits.append(numpy_helper.from_array(np.round(w / scale).astype(np.int8), init.name + "_int8"))
        inits.append(numpy_helper.from_array(scale.astype(np.float32), init.name + "_scale"))
        nodes.append(helper.make_node("Cast", [init.name + "_int8"], [init.name + "_float"], to=TensorProto.FLOAT,
                                      name=init.name + "_cast"))
        nodes.append(helper.make_node("Mul", [init.name + "_float", init.name + "_scale"], [init.name],
                                      name=init.name + "_mul"))
    del g.initializer[:]
    g.initializer.extend(inits)
    for n in reversed(nodes):
        g.node.insert(0, n)
    return fp16_storage(m)


class Ruler(torch.nn.Module):
    """The ruler with both of its outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.both(x)


def export(model, shape, path, storage=None, outputs=("output",)):
    model.eval()
    x = torch.randn(*shape)
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=list(outputs), opset_version=18,
                      dynamo=False, do_constant_folding=True)
    m = onnx.load(str(path))
    if storage:
        m = storage(m)
        onnx.save(m, str(path))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x)
    got = sess.run(None, {"input": x.numpy()})
    err = max(np.abs(a.numpy() - b).max() for a, b in zip(ref if isinstance(ref, tuple) else (ref,), got))
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, max |torch - onnx| = {err:.2e}")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locator", default=str(ROOT / "runs/locator_v8/last.pt"))
    ap.add_argument("--reader", default=str(ROOT / "runs/reader_s6/last.pt"))
    ap.add_argument("--ruler", default=str(ROOT / "runs/ruler_v1/last.pt"))
    ap.add_argument("--out", default=str(ROOT / "web/public/models"))
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--fp16", action="store_true")
    fmt.add_argument("--int8", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.mha.set_fastpath_enabled(False)  # the fused attention operator has no ONNX counterpart
    storage = fp16_storage if args.fp16 else int8_storage if args.int8 else None
    export(load_locator(args.locator), (1, 3, LOC_SIZE, LOC_SIZE), out / "locator.onnx", storage)
    export(load_reader(args.reader), (1, 3, CH, CW), out / "reader.onnx", storage)
    export(Ruler(calib.load(args.ruler, "cpu")), (1, 3, CH, CW), out / "ruler.onnx", storage, ("votes", "makers"))


if __name__ == "__main__":
    main()
