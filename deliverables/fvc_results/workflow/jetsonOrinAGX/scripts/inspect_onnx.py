"""Inspect ONNX model graphs: IO, opset, dynamic axes, op summary."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto

TENSOR_TYPE = {v: k for k, v in TensorProto.DataType.items()}


def fmt_shape(t) -> str:
    dims = []
    for d in t.type.tensor_type.shape.dim:
        if d.HasField("dim_value") and d.dim_value > 0:
            dims.append(str(d.dim_value))
        else:
            dims.append(d.dim_param or "?")
    dtype = TENSOR_TYPE.get(t.type.tensor_type.elem_type, str(t.type.tensor_type.elem_type))
    return f"{t.name}: {dtype}[{', '.join(dims)}]"


def inspect(path: Path) -> None:
    print("=" * 88)
    print(f"FILE     : {path}")
    print(f"SIZE     : {path.stat().st_size / 1e6:.2f} MB (header)")
    data = path.with_suffix(path.suffix + ".data")
    if data.exists():
        print(f"EXTERNAL : {data.name} ({data.stat().st_size / 1e6:.2f} MB)")

    model = onnx.load(str(path), load_external_data=False)

    print(f"IR ver   : {model.ir_version}")
    print(f"Producer : {model.producer_name} {model.producer_version}")
    print(f"Opsets   : " + ", ".join(f"{o.domain or 'ai.onnx'}={o.version}" for o in model.opset_import))

    g = model.graph
    init_names = {i.name for i in g.initializer}
    inputs = [i for i in g.input if i.name not in init_names]
    print(f"\nINPUTS  ({len(inputs)}):")
    for t in inputs:
        print("  -", fmt_shape(t))
    print(f"OUTPUTS ({len(g.output)}):")
    for t in g.output:
        print("  -", fmt_shape(t))

    # Dynamic axes summary
    dyn = []
    for t in inputs + list(g.output):
        for i, d in enumerate(t.type.tensor_type.shape.dim):
            if not (d.HasField("dim_value") and d.dim_value > 0):
                dyn.append(f"{t.name}[dim{i}]={d.dim_param or '?'}")
    print(f"\nDYNAMIC AXES: {dyn or 'none (fully static)'}")

    # Op counts
    ops = Counter(n.op_type for n in g.node)
    print(f"\nNODE COUNT : {len(g.node)}  | INITIALIZERS: {len(g.initializer)}")
    print("TOP OPS    :")
    for op, c in ops.most_common(15):
        print(f"  {c:5d}  {op}")
    print()


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        # scripts/ -> jetsonOrinAGX/ -> project root
        root = Path(__file__).resolve().parent.parent.parent
        paths = sorted(root.glob("*/onnx_exports/*.onnx"))
    for p in paths:
        inspect(p)
