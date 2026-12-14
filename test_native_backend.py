import os
import sys
from pathlib import Path

build = Path(r"C:\temp\sherpa-onnx-AMD\build-directml")

modules = list(build.rglob("_sherpa_onnx*.pyd"))

if len(modules) != 1:
    raise RuntimeError(f"Unexpected modules: {modules}")

module = modules[0]

dll_dirs = [
    os.add_dll_directory(str(build / "bin" / "Release")),
    os.add_dll_directory(str(module.parent))
]

sys.path.insert(0, str(module.parent))

import _sherpa_onnx as native

print("Native module:", native.__file__)
print("Sherpa version:", native.version)
print("ONNX Runtime version:", native.onnxruntime_version)
print("Git revision:", native.git_sha1)

print("OnlineRecognizer:", hasattr(native, "OnlineRecognizer"))
print("SpeakerEmbeddingExtractor:", hasattr(native, "SpeakerEmbeddingExtractor"))
print("SpeakerEmbeddingManager:", hasattr(native, "SpeakerEmbeddingManager"))
print("VoiceActivityDetector:", hasattr(native, "VoiceActivityDetector"))
print("OfflineSpeakerDiarization:", native.OfflineSpeakerDiarization is not None)

assert native.onnxruntime_version == "1.24.4"

print("CUSTOM AMD BACKEND IMPORT PASSED")
