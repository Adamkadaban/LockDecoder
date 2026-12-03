"""Export trained models to ONNX for the browser and check parity with PyTorch.

usage: python export_onnx.py [--locator CKPT] [--reader CKPT] [--out ../web/public/models] [--fp16]
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import CH, CW, LOC_SIZE
from models import Locator, UNet, load_locator, load_reader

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


def export(model, shape, path, fp16):
    model.eval()
    x = torch.randn(*shape)
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["output"], opset_version=18,
                      dynamo=False, do_constant_folding=True)
    m = onnx.load(str(path))
    if fp16:
        m = fp16_storage(m)
        onnx.save(m, str(path))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"input": x.numpy()})[0]
    err = np.abs(ref - got).max()
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, max |torch - onnx| = {err:.2e}")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locator", default=str(ROOT / "runs/locator_v4/last.pt"))
    ap.add_argument("--reader", default=str(ROOT / "runs/reader_v5/last.pt"))
    ap.add_argument("--locator-encoder", default="convnext_tiny.fb_in22k")
    ap.add_argument("--reader-encoder", default="convnext_tiny.fb_in22k")
    ap.add_argument("--out", default=str(ROOT / "web/public/models"))
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    loc = load_locator(args.locator)  # encoder and decoder width from config.json beside a student checkpoint
    rd = load_reader(args.reader)  # encoder and decoder width from config.json beside a student checkpoint
    export(loc, (1, 3, LOC_SIZE, LOC_SIZE), out / "locator.onnx", args.fp16)
    export(rd, (1, 3, CH, CW), out / "reader.onnx", args.fp16)


if __name__ == "__main__":
    main()
