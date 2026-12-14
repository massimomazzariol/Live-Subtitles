import os
import sys
from pathlib import Path

import onnx
import onnxruntime as ort

sys.path.insert(
    0,
    str(Path(ort.__file__).parent / "transformers")
)

from onnx_model import OnnxModel

root = (
    Path(os.environ["LOCALAPPDATA"])
    / "Live-Subtitles-AMD"
    / "models"
    / "nemotron-160ms-fp16"
)

source = root / "encoder.onnx"
target = root / "encoder.sorted.onnx"
weights = root / "encoder.fp16.data"

assert source.is_file()
assert weights.is_file()

print("Loading graph without external weights...", flush=True)

model = onnx.load(str(source), load_external_data=False)

print("Nodes:", len(model.graph.node))
print("Initializers:", len(model.graph.initializer))

print("Sorting graph...", flush=True)

OnnxModel.graph_topological_sort(model.graph)

print("Saving sorted graph...", flush=True)

target.write_bytes(model.SerializeToString())

print("Validating sorted model...", flush=True)

onnx.checker.check_model(str(target))

print("FP16 GRAPH VALIDATION PASSED", flush=True)

for path in root.iterdir():
    print(path.name, round(path.stat().st_size / 1024**2, 2), "MiB")
