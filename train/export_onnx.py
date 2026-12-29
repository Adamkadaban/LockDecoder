"""Export trained models to ONNX for the browser and check parity with PyTorch.

usage: python export_onnx.py [--locator CKPT] [--reader CKPT] [--ruler CKPT] [--out ../web/models] [--fp16 | --int8]
       python export_onnx.py --int8 --shrink IN.onnx OUT.onnx   (weights of any other network, such as the text reader's)
The network that names the key type has its own exporter (keytype.py export).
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


def shrink(source, path, storage):
    """Another exported network with its weights stored small, those kept as Constant nodes too."""
    m = onnx.load(str(source))
    nodes = []
    for n in m.graph.node:
        t = n.attribute[0].t if n.op_type == "Constant" and n.attribute[0].name == "value" else None
        if t is None or len(t.dims) < 2:
            nodes.append(n)
            continue
        t.name = n.output[0]
        m.graph.initializer.append(t)
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    onnx.save(storage(m), str(path))
    a, b = (ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for p in (source, path))
    i = a.get_inputs()[0]
    x = np.random.default_rng(0).random([d if isinstance(d, int) else n for d, n in zip(i.shape, (1, 3, 64, 320))], np.float32) * 2 - 1
    err = np.abs(a.run(None, {i.name: x})[0] - b.run(None, {i.name: x})[0]).max()
    print(f"{Path(path).name}: {Path(path).stat().st_size / 1e6:.1f} MB, max |before - after| = {err:.2e}")


def export(model, shape, path, storage=None, output="output"):
    model.eval()
    x = torch.randn(*shape)
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=[output], opset_version=18,
                      dynamo=False, do_constant_folding=True)
    m = onnx.load(str(path))
    if storage:
        m = storage(m)
        onnx.save(m, str(path))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x)
    got = sess.run(None, {"input": x.numpy()})
    err = np.abs(ref.numpy() - got[0]).max()
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, max |torch - onnx| = {err:.2e}")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locator", default=str(ROOT / "runs/locator_v8/last.pt"))
    ap.add_argument("--reader", default=str(ROOT / "runs/reader_s6/last.pt"))
    ap.add_argument("--ruler", default=str(ROOT / "runs/ruler_v1/last.pt"))
    ap.add_argument("--out", default=str(ROOT / "web/models"))
    ap.add_argument("--shrink", nargs=2, metavar=("IN", "OUT"), help="only store this network's weights small")
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--fp16", action="store_true")
    fmt.add_argument("--int8", action="store_true")
    args = ap.parse_args()
    if args.shrink:
        return shrink(*args.shrink, int8_storage if args.int8 else fp16_storage)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.mha.set_fastpath_enabled(False)  # the fused attention operator has no ONNX counterpart
    storage = fp16_storage if args.fp16 else int8_storage if args.int8 else None
    export(load_locator(args.locator), (1, 3, LOC_SIZE, LOC_SIZE), out / "locator.onnx", storage)
    export(load_reader(args.reader), (1, 3, CH, CW), out / "reader.onnx", storage)
    export(calib.load(args.ruler, "cpu"), (1, 3, CH, CW), out / "ruler.onnx", storage, "votes")


if __name__ == "__main__":
    main()
