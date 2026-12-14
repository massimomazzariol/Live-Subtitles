import os
import sys
from pathlib import Path

stage = Path(__file__).resolve().parent / os.environ.get("LIVE_SUBTITLES_SHERPA_STAGE", ".native-amd")

dll_handle = os.add_dll_directory(
    str(stage / "sherpa_onnx" / "lib")
)

sys.path.insert(0, str(stage))

import sherpa_onnx
from sherpa_onnx.lib import _sherpa_onnx

print("Wrapper:", sherpa_onnx.__file__)
print("Native:", _sherpa_onnx.__file__)
print("Sherpa:", sherpa_onnx.version)
print("ORT:", sherpa_onnx.onnxruntime_version)

assert sherpa_onnx.onnxruntime_version == "1.24.4"
assert Path(_sherpa_onnx.__file__).is_relative_to(stage)

print("OnlineRecognizer:", sherpa_onnx.OnlineRecognizer)
print("SpeakerExtractor:", sherpa_onnx.SpeakerEmbeddingExtractor)

print("CUSTOM PACKAGE READY")
