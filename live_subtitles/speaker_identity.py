"""Session-local CAM++ verification. Used only in the Sortformer child."""
import os
import sys
from pathlib import Path

import numpy as np

from .paths import MODELS_DIR

RATE = 16000
WINDOW = 1.5


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x)
    return x / norm if np.isfinite(norm) and norm > 1e-6 else None


class Profiles:
    """Require two independent clean observations before naming a new voice."""
    def __init__(self):
        self.centroids = []
        self.candidates = {}

    def match(self, vector):
        scores = sorted(((float(c @ vector), i) for i, c in enumerate(self.centroids)), reverse=True)
        best, index = scores[0] if scores else (-1, None)
        margin = best - scores[1][0] if len(scores) > 1 else 1.
        return (index if best >= .325 and margin >= .025 else None), best, margin

    def observe(self, slot, vector, end):
        index, score, margin = self.match(vector)
        if index is not None:
            self.candidates.pop(slot, None)
            if score >= .5 and margin >= .1:
                self.centroids[index] = unit(9 * self.centroids[index] + vector)
            return index
        if score >= .25 or len(self.centroids) >= 16:
            return None
        previous = self.candidates.get(slot)
        if previous:
            when, seed = previous
            if WINDOW <= end - when <= 30 and seed @ vector >= .5:
                self.candidates.pop(slot)
                self.centroids.append(unit(seed + vector))
                return len(self.centroids) - 1
        self.candidates[slot] = end, vector
        return None


class VoiceMemory:
    def __init__(self):
        stage = Path(__file__).resolve().parents[1] / os.environ.get("LIVE_SUBTITLES_SHERPA_STAGE", ".native-amd")
        self.handle = os.add_dll_directory(str(stage / "sherpa_onnx/lib"))
        sys.path.insert(0, str(stage))
        import sherpa_onnx as sherpa
        model = MODELS_DIR / "speaker/campplus.onnx"
        if not model.is_file():
            raise FileNotFoundError(model)
        config = sherpa.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=1, provider="cpu")
        if not config.validate():
            raise ValueError("Invalid CAM++ configuration")
        self.extractor = sherpa.SpeakerEmbeddingExtractor(config)
        self.profiles = Profiles()
        self.audio = np.empty(0, np.float32)
        self.closed = []
        self.cursor = {}

    def embed(self, audio):
        stream = self.extractor.create_stream()
        stream.accept_waveform(RATE, np.ascontiguousarray(audio, dtype=np.float32))
        stream.input_finished()
        if self.extractor.is_ready(stream):
            return unit(self.extractor.compute(stream))
        return None

    def feed(self, x, end, closed, active):
        self.audio = np.concatenate((self.audio, x))[-12 * RATE:]
        self.closed.extend(closed)
        self.closed = [s for s in self.closed if s[2] >= end - 12]
        segments = self.closed + active
        self.cursor = {k: v for k, v in self.cursor.items() if v >= end - 12}
        base = round(end * RATE) - len(self.audio)
        for slot, start, stop in segments:
            key = slot, start
            a = max(start + .08, self.cursor.get(key, 0), base / RATE)
            b = a + WINDOW
            if b > min(stop - .08, end - .6):
                continue
            conflicts = [y for k, x0, y in segments if k != slot and x0 < b + .08 and y > a - .08]
            if conflicts:
                self.cursor[key] = max(conflicts) + .08
                continue
            self.cursor[key] = b
            i = round(a * RATE) - base
            chunk = self.audio[i:i + round(WINDOW * RATE)]
            if np.count_nonzero(np.max(np.abs(chunk.reshape(15, -1)), axis=1) > .001) < 12:
                continue
            vector = self.embed(chunk)
            if vector is not None:
                index = self.profiles.observe(slot, vector, b)
                return [(slot, start, index)]
        return []
