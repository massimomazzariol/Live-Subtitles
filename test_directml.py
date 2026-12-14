import os
import sys
import time
import faulthandler
from pathlib import Path
import onnxruntime as ort

faulthandler.enable()

name = sys.argv[1]
backend = sys.argv[2]

root = Path(os.environ["LOCALAPPDATA"])
root = root / "Live-Subtitles-AMD" / "models"

model = root / (
    "sherpa-onnx-nemotron-3.5-asr-streaming-"
    "0.6b-160ms-int8-2026-06-11"
)

path = model / f"{name}.int8.onnx"

print("ORT:", ort.__version__, flush=True)
print("Model:", path, flush=True)
print("Backend:", backend, flush=True)

if not path.is_file():
    raise FileNotFoundError(path)

options = ort.SessionOptions()
options.enable_mem_pattern = False
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
options.log_severity_level = 3
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

options.add_session_config_entry(
    "session.intra_op.allow_spinning", "0"
)

options.add_session_config_entry(
    "session.inter_op.allow_spinning", "0"
)

if backend == "dml":
    providers = [
        ("DmlExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider"
    ]
else:
    providers = ["CPUExecutionProvider"]

print("Creating session...", flush=True)

start = time.perf_counter()

session = ort.InferenceSession(
    str(path),
    sess_options=options,
    providers=providers
)

print("SUCCESS", flush=True)
print("Load time:", time.perf_counter() - start)
print("Providers:", session.get_providers())

for item in session.get_inputs():
    print(item.name, item.shape, item.type)

