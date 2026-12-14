import os
import sys
import csv
import re
import time
import wave
import argparse
import unicodedata
from pathlib import Path

import numpy as np

project = Path(__file__).resolve().parents[1]
stage = project / os.environ.get("LIVE_SUBTITLES_SHERPA_STAGE", ".native-amd")

dll_handle = os.add_dll_directory(
    str(stage / "sherpa_onnx" / "lib")
)

sys.path.insert(0, str(stage))

import sherpa_onnx as s

assert s.onnxruntime_version == "1.24.4"
assert Path(s.__file__).is_relative_to(stage)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--backend",
    choices=["cpu", "fp32", "mixed"],
    default="fp32"
)

parser.add_argument(
    "--wav",
    type=Path,
    default=project / "benchmark-results" / "german.wav"
)

parser.add_argument(
    "--reference",
    default="Alles hat ein Ende, nur die Wurst hat zwei"
)

parser.add_argument(
    "--blank-penalty",
    type=float,
    default=0.0
)

parser.add_argument(
    "--language",
    choices=["de", "auto", "both"],
    default="both"
)

args = parser.parse_args()

if args.blank_penalty < 0:
    parser.error("blank penalty must be non-negative")

root = Path(os.environ["LOCALAPPDATA"]) / "Live-Subtitles-AMD" / "models"

int8 = root / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11"

cpu = project / "config" / "ort-low-power.conf"
amd = project / "config" / "ort-amd-160ms.conf"

os.environ["NEMOTRON_DECODER_PROVIDER"] = f"cpu:{cpu}"
os.environ["NEMOTRON_JOINER_PROVIDER"] = f"cpu:{cpu}"

os.environ.pop("NEMOTRON_TRACE", None)

if args.backend == "cpu":
    encoder = int8 / "encoder.int8.onnx"
    provider = f"cpu:{cpu}"
else:
    encoder = root / f"nemotron-160ms-{args.backend}" / "encoder.onnx"
    provider = f"directml:{amd}"

print("Backend:", args.backend, flush=True)
print("Provider:", provider, flush=True)

rec = s.OnlineRecognizer.from_transducer(
    tokens=str(int8 / "tokens.txt"),
    encoder=str(encoder),
    decoder=str(int8 / "decoder.int8.onnx"),
    joiner=str(int8 / "joiner.int8.onnx"),
    num_threads=4,
    enable_endpoint_detection=False,
    decoding_method="greedy_search",
    blank_penalty=args.blank_penalty,
    provider=provider
)

with wave.open(str(args.wav), "rb") as wav:
    assert wav.getsampwidth() == 2

    rate = wav.getframerate()
    channels = wav.getnchannels()

    audio = np.frombuffer(
        wav.readframes(wav.getnframes()),
        dtype="<i2"
    ).astype(np.float32) / 32768.0

    audio = audio.reshape(-1, channels).mean(axis=1)

rng = np.random.default_rng(20261213)

noise = rng.standard_normal(
    audio.size
).astype(np.float32)

def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

def add_noise(x, snr_db):
    if rms(x) == 0:
        raise ValueError("Source audio is silent")

    scale = (
        rms(x) / max(rms(noise), 1e-12)
        * 10 ** (-snr_db / 20)
    )

    result = x + noise * scale

    peak = float(np.max(np.abs(result)))

    if peak > 0.99:
        result *= 0.99 / peak

    return result.astype(np.float32)

cases = {
    "CLEAN": audio,
    "QUIET": audio * 0.1,
    "NOISE20": add_noise(audio, 20),
    "NOISE10": add_noise(audio, 10),
    "NOISE0": add_noise(audio, 0),
    "SILENCE": np.zeros_like(audio)
}

def words(text):
    text = unicodedata.normalize("NFKC", text)
    return re.findall(r"\w+", text.casefold())

def word_errors(reference, hypothesis):
    a = words(reference)
    b = words(hypothesis)

    dp = [[None] * (len(b) + 1) for _ in range(len(a) + 1)]
    dp[0][0] = (0, 0, 0)

    for i in range(len(a) + 1):
        for j in range(len(b) + 1):

            if i == 0 and j == 0:
                continue

            candidates = []

            if i and j:
                sub, delete, insert = dp[i-1][j-1]

                candidates.append((
                    sub + int(a[i-1] != b[j-1]),
                    delete,
                    insert
                ))

            if i:
                sub, delete, insert = dp[i-1][j]
                candidates.append((sub, delete+1, insert))

            if j:
                sub, delete, insert = dp[i][j-1]
                candidates.append((sub, delete, insert+1))

            dp[i][j] = min(candidates, key=sum)

    sub, delete, insert = dp[-1][-1]

    return {
        "reference_words": len(a),
        "substitutions": sub,
        "deletions": delete,
        "insertions": insert,
        "wer_pct": (
            round(100 * (sub+delete+insert) / len(a), 2)
            if a else None
        )
    }

def recognize(samples, language):
    stream = rec.create_stream()
    stream.set_option("language", language)

    leading = np.zeros(int(rate * 0.5), np.float32)
    trailing = np.zeros(int(rate * 0.8), np.float32)

    padded = np.concatenate([
        leading, samples, trailing
    ])

    step = max(1, int(rate * 0.02))

    first_partial_audio_ms = None
    decode_times = []

    started = time.perf_counter()
    cpu_started = time.process_time()

    for offset in range(0, padded.size, step):

        piece = padded[offset:offset+step]

        stream.accept_waveform(rate, piece)

        while rec.is_ready(stream):
            t = time.perf_counter()
            rec.decode_stream(stream)
            decode_times.append(
                (time.perf_counter() - t) * 1000
            )

        if first_partial_audio_ms is None:
            if rec.get_result(stream).strip():
                first_partial_audio_ms = round(
                    (offset + piece.size - leading.size)
                    / rate * 1000, 1
                )

    stream.input_finished()

    while rec.is_ready(stream):
        t = time.perf_counter()
        rec.decode_stream(stream)
        decode_times.append(
            (time.perf_counter() - t) * 1000
        )

    text = rec.get_result(stream)

    elapsed = time.perf_counter() - started
    cpu_elapsed = time.process_time() - cpu_started

    return {
        "text": text,
        "rtf": round(elapsed / (samples.size / rate), 3),
        "cpu_seconds": round(cpu_elapsed, 3),
        "first_partial_audio_ms": first_partial_audio_ms,
        "decode_p95_ms": (
            round(float(np.percentile(decode_times, 95)), 2)
            if decode_times else None
        )
    }

print("Warmup...", flush=True)
recognize(audio, "de")

results = []

for case, samples in cases.items():

    reference = "" if case == "SILENCE" else args.reference

    languages = (
        ("de", "auto")
        if args.language == "both"
        else (args.language,)
    )

    for language in languages:

        result = recognize(samples, language)

        metrics = word_errors(
            reference, result["text"]
        )

        row = {
            "backend": args.backend,
            "blank_penalty": args.blank_penalty,
            "sample": args.wav.stem,
            "case": case,
            "language": language,
            **metrics,
            **result
        }

        results.append(row)

        print(
            f"{case:8} {language:4} "
            f"WER={row['wer_pct']} "
            f"D={row['deletions']} "
            f"S={row['substitutions']} "
            f"I={row['insertions']} "
            f"RTF={row['rtf']} "
            f"TEXT={row['text']}",
            flush=True
        )

output = project / "benchmark-results"
output.mkdir(exist_ok=True)

target = output / (
    f"penalty-{args.backend}-{args.wav.stem}-"
    f"{args.language}-{args.blank_penalty:.2f}.csv"
)

with target.open(
    "w", encoding="utf-8-sig", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

print("Results saved:", target)
