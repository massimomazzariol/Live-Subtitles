import os
from pathlib import Path
import sherpa_onnx as s

model = (
    Path(os.environ["LOCALAPPDATA"])
    / "Live-Subtitles-AMD"
    / "models"
    / "speaker"
    / "campplus.onnx"
)

config = s.SpeakerEmbeddingExtractorConfig(
    model=str(model),
    num_threads=1,
    provider="cpu",
    debug=False
)

assert config.validate()

extractor = s.SpeakerEmbeddingExtractor(config)

print("Speaker model loaded")
print("Embedding dimensions:", extractor.dim)

manager = s.SpeakerEmbeddingManager(extractor.dim)

print("Speaker manager ready")
