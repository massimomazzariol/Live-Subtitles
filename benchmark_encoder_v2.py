import os
import sys
import json
import time
import statistics
import faulthandler
from pathlib import Path
from collections import Counter

import numpy as np
import onnxruntime as ort

faulthandler.enable()

backend, level = sys.argv[1:3]

model = (
    Path(os.environ["LOCALAPPDATA"])
    / "Live-Subtitles-AMD"
    / "models"
    / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11"
    / "encoder.int8.onnx"
)

options = ort.SessionOptions()
options.enable_mem_pattern = False
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.log_severity_level = 3
options.enable_profiling = "--profile" in sys.argv

levels = {
    "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL
}

options.graph_optimization_level = levels[level]

for key in ("intra_op", "inter_op"):
    options.add_session_config_entry(
        f"session.{key}.allow_spinning", "0"
    )

providers = ["CPUExecutionProvider"]

if backend == "dml":
    providers.insert(
        0, ("DmlExecutionProvider", {"device_id": 0})
    )

print("ORT:", ort.__version__, flush=True)
print("Backend:", backend, flush=True)
print("Optimization:", level, flush=True)

if "--fixed" in sys.argv:
    for name, size in {
        "batch": 1,
        "time": 25,
        "cache_channel_time": 56,
        "cache_time_width": 8
    }.items():
        options.add_free_dimension_override_by_name(name, size)

    print("Fixed dimensions enabled", flush=True)

start = time.perf_counter()

session = ort.InferenceSession(
    str(model),
    sess_options=options,
    providers=providers
)

print("Load seconds:", round(time.perf_counter() - start, 3))
print("Active providers:", session.get_providers())

meta = session.get_modelmeta().custom_metadata_map

def dims(prefix):
    return [int(meta[f"{prefix}_dim{i}"]) for i in (1, 2, 3)]

window = int(meta["window_size"])
prompts = json.loads(meta.get("prompt_dictionary", "{}"))

prompt = next(
    (v for k, v in prompts.items() if k.lower() in ("de-de", "de")),
    int(meta.get("auto_prompt_id", "101"))
)

rng = np.random.default_rng(42)

inputs = {
    "audio_signal": rng.normal(
        0, 0.1, (1, 128, window)
    ).astype(np.float32),
    "length": np.array([window], dtype=np.int64),
    "cache_last_channel": np.zeros(
        [1] + dims("cache_last_channel"), dtype=np.float32
    ),
    "cache_last_time": np.zeros(
        [1] + dims("cache_last_time"), dtype=np.float32
    ),
    "cache_last_channel_len": np.zeros(1, dtype=np.int64),
    "prompt_index": np.array([prompt], dtype=np.int64)
}

print("Window:", window, flush=True)
print("Prompt ID:", prompt, flush=True)
print("Starting inference...", flush=True)

for _ in range(3):
    session.run(None, inputs)

timings = []
cpu_start = time.process_time()

for _ in range(20):
    start = time.perf_counter()
    outputs = session.run(None, inputs)
    timings.append((time.perf_counter() - start) * 1000)

cpu_elapsed = time.process_time() - cpu_start
wall_elapsed = sum(timings) / 1000

print("CPU seconds:", round(cpu_elapsed, 3))
print("Average CPU cores:", round(cpu_elapsed / wall_elapsed, 3))

print("Median ms:", round(statistics.median(timings), 2))
print("P95 ms:", round(float(np.percentile(timings, 95)), 2))
print("Output shapes:", [x.shape for x in outputs])
print("Finite outputs:", all(np.isfinite(x).all() for x in outputs))

if not options.enable_profiling:
    print("BENCHMARK COMPLETE", flush=True)
    sys.exit(0)

profile = session.end_profiling()

with open(profile, encoding="utf-8") as f:
    events = json.load(f)

counts = Counter()
durations = Counter()

for event in events:
    provider = event.get("args", {}).get("provider")

    if provider:
        counts[provider] += 1
        durations[provider] += event.get("dur", 0)

print("Provider events:", dict(counts))
print("Provider duration (us):", dict(durations))

Path(profile).unlink()

print("BENCHMARK COMPLETE", flush=True)
