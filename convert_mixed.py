import os
import tempfile
from pathlib import Path
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

root = Path(os.environ["LOCALAPPDATA"]) / "Live-Subtitles-AMD" / "models"

source = root / "nemotron-160ms-fp32" / "encoder.onnx"
destination = root / "nemotron-160ms-mixed"

if destination.exists():
    raise FileExistsError(destination)

print("Loading original FP32 model...", flush=True)

model = onnx.load(str(source))
graph = model.graph

initializers = {t.name: t for t in graph.initializer}
converted_weights = {}
new_nodes = []
converted = 0

prefix = "__mixed_linear_"

print("Original operators:", Counter(
    n.op_type for n in graph.node
), flush=True)

for index, node in enumerate(graph.node):

    eligible = (
        node.op_type == "MatMul"
        and node.domain in ("", "ai.onnx")
        and len(node.input) == 2
        and len(node.output) == 1
        and node.input[1] in initializers
        and initializers[node.input[1]].data_type == TensorProto.FLOAT
    )

    if not eligible:
        new_nodes.append(node)
        continue

    activation, weight = node.input
    output = node.output[0]
    name = f"{prefix}{index}"

    if weight not in converted_weights:

        array = numpy_helper.to_array(initializers[weight])
        half = array.astype(np.float16)

        if not np.isfinite(half).all():
            raise ValueError(f"Nonfinite FP16 weight: {weight}")

        weight_fp16 = weight + "__mixed_fp16"

        graph.initializer.append(
            numpy_helper.from_array(half, weight_fp16)
        )

        converted_weights[weight] = weight_fp16

    new_nodes.extend([
        helper.make_node(
            "Cast",
            [activation],
            [name + "_input"],
            name=name + "_cast_in",
            to=TensorProto.FLOAT16
        ),
        helper.make_node(
            "MatMul",
            [name + "_input", converted_weights[weight]],
            [name + "_output"],
            name=name + "_matmul"
        ),
        helper.make_node(
            "Cast",
            [name + "_output"],
            [output],
            name=name + "_cast_out",
            to=TensorProto.FLOAT
        )
    ])

    converted += 1

if converted == 0:
    raise RuntimeError("No eligible MatMul nodes found")

del graph.node[:]
graph.node.extend(new_nodes)

def collect_references(g):
    refs = {x.name for x in g.input}
    refs.update(x.name for x in g.output)

    for node in g.node:
        refs.update(node.input)

        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                refs.update(collect_references(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    refs.update(collect_references(subgraph))

    return refs

used = collect_references(graph)

for index in reversed(range(len(graph.initializer))):
    tensor = graph.initializer[index]

    if tensor.name in converted_weights and tensor.name not in used:
        del graph.initializer[index]

print("Converted MatMul nodes:", converted, flush=True)
print("Converted weights:", len(converted_weights), flush=True)

print("Initializer types:", Counter(
    TensorProto.DataType.Name(t.data_type)
    for t in graph.initializer
), flush=True)

stage = Path(tempfile.mkdtemp(
    prefix="mixed-stage-",
    dir=root
))

target = stage / "encoder.onnx"

print("Saving mixed precision model...", flush=True)

onnx.save_model(
    model,
    str(target),
    save_as_external_data=True,
    all_tensors_to_one_file=True,
    location="encoder.mixed.data",
    size_threshold=1024
)

print("Validating model...", flush=True)
onnx.checker.check_model(str(target))

stage.rename(destination)

print("MIXED PRECISION VALIDATION PASSED", flush=True)

for path in destination.iterdir():
    print(path.name, round(path.stat().st_size / 1024**2, 2), "MiB")
