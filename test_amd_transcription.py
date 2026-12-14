import os
import sys
import time
import wave
import json
import statistics
from pathlib import Path

import numpy as np

project = Path(__file__).resolve().parent
stage = project / os.environ.get("LIVE_SUBTITLES_SHERPA_STAGE", ".native-amd")

dll_handle = os.add_dll_directory(
    str(stage / "sherpa_onnx" / "lib")
)

sys.path.insert(0, str(stage))

import sherpa_onnx

assert sherpa_onnx.onnxruntime_version == "1.24.4"
assert Path(sherpa_onnx.__file__).is_relative_to(stage)

root = Path(os.environ["LOCALAPPDATA"]) / "Live-Subtitles-AMD" / "models"

int8 = root / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11"
fp32 = root / "nemotron-160ms-fp32"
mixed = root / "nemotron-160ms-mixed"

cpu = project / "config" / "ort-low-power.conf"
amd = project / "config" / "ort-amd-160ms.conf"

backends = {
    "cpu-int8": (
        int8 / "encoder.int8.onnx",
        f"cpu:{cpu}"
    ),
    "amd-fp32": (
        fp32 / "encoder.onnx",
        f"directml:{amd}"
    ),
    "amd-mixed": (
        mixed / "encoder.onnx",
        f"directml:{amd}"
    )
}

backend = sys.argv[1]
encoder, provider = backends[backend]

os.environ["NEMOTRON_DECODER_PROVIDER"] = f"cpu:{cpu}"
os.environ["NEMOTRON_JOINER_PROVIDER"] = f"cpu:{cpu}"
os.environ.pop("NEMOTRON_TRACE", None)

print("Backend:", backend, flush=True)
print("Provider:", provider, flush=True)

start = time.perf_counter()

rec = sherpa_onnx.OnlineRecognizer.from_transducer(
    tokens=str(int8 / "tokens.txt"),
    encoder=str(encoder),
    decoder=str(int8 / "decoder.int8.onnx"),
    joiner=str(int8 / "joiner.int8.onnx"),
    num_threads=4,
    enable_endpoint_detection=False,
    decoding_method="greedy_search",
    provider=provider
)

load_time = time.perf_counter() - start

print("Load seconds:", round(load_time, 3))

with wave.open(
    str(project / "benchmark-results" / "german.wav"), "rb"
) as wav:
    assert wav.getsampwidth() == 2
    assert wav.getnchannels() == 1

    rate = wav.getframerate()

    samples = np.frombuffer(
        wav.readframes(wav.getnframes()),
        dtype="<i2"
    ).astype(np.float32) / 32768.0

duration = len(samples) / rate

audio = np.concatenate([
    np.zeros(int(rate * 0.5), np.float32),
    samples,
    np.zeros(int(rate * 0.8), np.float32)
])

expected = "Alles hat ein Ende, nur die Wurst hat zwei"

def run():
    stream = rec.create_stream()
    stream.set_option("language", "de")

    start = time.perf_counter()
    cpu_start = time.process_time()

    stream.accept_waveform(rate, audio)
    stream.input_finished()

    while rec.is_ready(stream):
        rec.decode_stream(stream)

    text = rec.get_result(stream)

    elapsed = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start

    return {
        "text": text,
        "pass": text == expected,
        "rtf": elapsed / duration,
        "cpu_seconds": cpu_seconds,
        "cpu_cores": cpu_seconds / elapsed
    }

print("Warmup...", flush=True)

warmup = run()
assert warmup["pass"], warmup

results = []

for i in range(3):
    result = run()
    results.append(result)
    print("Run", i + 1, json.dumps(result), flush=True)

summary = {
    "backend": backend,
    "pass": all(r["pass"] for r in results),
    "load_seconds": round(load_time, 3),
    "median_rtf": round(statistics.median(
        r["rtf"] for r in results
    ), 3),
    "median_cpu_seconds": round(statistics.median(
        r["cpu_seconds"] for r in results
    ), 3),
    "median_cpu_cores": round(statistics.median(
        r["cpu_cores"] for r in results
    ), 3)
}

print("SUMMARY", json.dumps(summary), flush=True)

assert summary["pass"]

print("PYTHON TRANSCRIPTION PASSED")
