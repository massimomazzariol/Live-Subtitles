import os
import sys
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()

parser.add_argument(
    "--backend",
    choices=["cpu", "fp32", "mixed"],
    default="fp32"
)

parser.add_argument(
    "--settings",
    action="store_true"
)

args = parser.parse_args()

project = Path(__file__).resolve().parent
stage = project / os.environ.get("LIVE_SUBTITLES_SHERPA_STAGE", ".native-amd")

root = (
    Path(os.environ["LOCALAPPDATA"])
    / "Live-Subtitles-AMD"
    / "models"
)

dll_handle = os.add_dll_directory(
    str(stage / "sherpa_onnx" / "lib")
)

sys.path.insert(0, str(stage))

import sherpa_onnx

assert sherpa_onnx.onnxruntime_version == "1.24.4"
assert Path(sherpa_onnx.__file__).is_relative_to(stage)

cpu_config = project / "config" / "ort-low-power.conf"
amd_config = project / "config" / "ort-amd-160ms.conf"

os.environ["LIVE_SUBTITLES_PROVIDER"] = f"cpu:{cpu_config}"

os.environ["NEMOTRON_DECODER_PROVIDER"] = f"cpu:{cpu_config}"
os.environ["NEMOTRON_JOINER_PROVIDER"] = f"cpu:{cpu_config}"

os.environ.pop("NEMOTRON_TRACE", None)
os.environ.pop("LIVE_SUBTITLES_AMD_ENCODER", None)
os.environ.pop("LIVE_SUBTITLES_AMD_PROVIDER", None)

if args.backend != "cpu":
    folder = f"nemotron-160ms-{args.backend}"
    encoder = root / folder / "encoder.onnx"

    if not encoder.is_file():
        raise FileNotFoundError(encoder)

    os.environ["LIVE_SUBTITLES_AMD_ENCODER"] = str(encoder)

    os.environ["LIVE_SUBTITLES_AMD_PROVIDER"] = (
        f"directml:{amd_config}"
    )

print("Live Subtitles AMD", flush=True)
print("Requested backend:", args.backend, flush=True)
print("Sherpa:", sherpa_onnx.version, flush=True)
print("ORT:", sherpa_onnx.onnxruntime_version, flush=True)

sys.argv = [sys.argv[0]]

if args.settings:
    sys.argv.append("--settings")

from live_subtitles.__main__ import main

sys.exit(main())
