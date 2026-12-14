import os
import tempfile
from pathlib import Path
from collections import Counter

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

root = Path(os.environ["LOCALAPPDATA"]) / "Live-Subtitles-AMD" / "models"

source = root / "nemotron-160ms-fp32" / "encoder.onnx"

destination = root / "nemotron-160ms-fp16"
destination.mkdir(exist_ok=True)

target = destination / "encoder.onnx"

if target.exists():
    raise FileExistsError(target)

with tempfile.TemporaryDirectory(
    prefix="fp16-conversion-",
    dir=source.parent
) as tmp:
    inferred = Path(tmp) / "inferred.onnx"

    print("Inferring tensor shapes...", flush=True)

    onnx.shape_inference.infer_shapes_path(
        str(source), str(inferred)
    )

    model = onnx.load(str(inferred), load_external_data=False)

    onnx.external_data_helper.load_external_data_for_model(
        model, str(source.parent)
    )

    print("Converting encoder to FP16...", flush=True)

    model = convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=True
    )

print("Saving converted model...", flush=True)

print("Initializer types:", Counter(
    onnx.TensorProto.DataType.Name(t.data_type)
    for t in model.graph.initializer
))

onnx.save_model(
    model,
    str(target),
    save_as_external_data=True,
    all_tensors_to_one_file=True,
    location="encoder.fp16.data",
    size_threshold=1024
)

print("Checking model...", flush=True)

onnx.checker.check_model(str(target))

print("FP16 CONVERSION COMPLETE", flush=True)

for path in destination.iterdir():
    print(path.name, round(path.stat().st_size / 1024**2, 2), "MiB")
