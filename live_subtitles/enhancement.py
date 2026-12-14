"""Optional causal DPDFNet2 with a sample-aligned dry path for Sortformer."""
import logging

import numpy as np


class Enhancer:
    def __init__(self, path):
        import sherpa_onnx as s
        if not path.is_file():
            raise FileNotFoundError(path)
        cfg = s.OnlineSpeechDenoiserConfig(model=s.OfflineSpeechDenoiserModelConfig(
            dpdfnet=s.OfflineSpeechDenoiserDpdfNetModelConfig(model=str(path)),
            num_threads=1, provider="cpu"))
        if not cfg.validate():
            raise RuntimeError("DPDFNet2 unavailable")
        self.filter = s.OnlineSpeechDenoiser(cfg)
        if self.filter.sample_rate != 16000 or self.filter.frame_shift_in_samples != 160:
            raise ValueError("Unexpected DPDFNet2 frame format")
        self.delay = 4 * self.filter.frame_shift_in_samples
        self.buffer = np.empty(0, np.float32)

    def push(self, audio):
        if self.filter is None:
            return audio, audio
        self.buffer = np.concatenate((self.buffer, audio))
        try:
            y = np.asarray(self.filter(audio, 16000).samples, np.float32)
            skip = min(self.delay, y.size)
            self.delay -= skip
            y = y[skip:]
            if not 0 <= self.buffer.size - y.size < 960 or not np.isfinite(y).all():
                raise ValueError("Unexpected DPDFNet2 output")
            dry = self.buffer[:y.size]
            self.buffer = self.buffer[y.size:].copy()
            # The online API lacks the offline 12 dB attenuation limit.
            alpha = 10 ** (-12 / 20)
            wet = alpha * dry + (1 - alpha) * y
            if np.linalg.norm(wet) < .1 * np.linalg.norm(dry):
                return dry, dry
            return dry, wet
        except Exception:
            logging.getLogger(__name__).exception("Enhancement disabled, draining original audio")
            self.filter = None
            dry, self.buffer = self.buffer, None
            return dry, dry
