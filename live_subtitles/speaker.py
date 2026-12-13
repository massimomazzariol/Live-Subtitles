"""Experimental asynchronous speaker recognition."""

from __future__ import annotations

import logging
from collections import deque
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

RATE = 16000
FRAME = 512
WINDOW = FRAME * 50
HOP_FRAMES = 16
MATCH_THRESHOLD = 0.65
NEW_THRESHOLD = 0.45
MAX_SPEAKERS = 32


class SpeakerWorker:

    def __init__(self):
        self.queue = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._run,
            name="speaker-worker",
            daemon=True,
        )

        self.profiles = []
        self.position = 0
        self.dropped = 0
        self.latest = (0, 0.0)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()

        if self.thread.is_alive():
            self.thread.join(timeout=1.0)

    def submit(self, audio):
        start = self.position
        self.position += audio.size

        if self.stop_event.is_set():
            return

        try:
            self.queue.put_nowait((
                start,
                audio.copy()
            ))
        except queue.Full:
            self.dropped += 1

    def _identify(self, embedding):
        vector = np.asarray(
            embedding,
            dtype=np.float32
        )

        norm = np.linalg.norm(vector)

        if not np.isfinite(norm) or norm < 1e-8:
            return 0, 0.0

        vector = vector / norm

        if not self.profiles:
            self.profiles.append(vector)
            return 1, None

        scores = np.asarray([
            float(np.dot(vector, profile))
            for profile in self.profiles
        ])

        best = int(np.argmax(scores))
        score = float(scores[best])

        if score >= MATCH_THRESHOLD:

            if len(scores) > 1:
                second = float(
                    np.sort(scores)[-2]
                )

                if score - second < 0.08:
                    return 0, score

            updated = (
                0.9 * self.profiles[best]
                + 0.1 * vector
            )

            self.profiles[best] = (
                updated / np.linalg.norm(updated)
            )

            return best + 1, score

        if score < NEW_THRESHOLD:
            if len(self.profiles) < MAX_SPEAKERS:
                self.profiles.append(vector)
                return len(self.profiles), score

        return 0, score

    def _run(self):
        try:
            self._process()
        except Exception:
            logger.exception(
                "Speaker worker stopped"
            )
        finally:
            self.stop_event.set()

            logger.info(
                "SPEAKER_STOP profiles=%d dropped=%d",
                len(self.profiles),
                self.dropped
            )

    def _process(self):
        import sherpa_onnx as s

        root = (
            Path(os.environ["LOCALAPPDATA"])
            / "Live-Subtitles-AMD"
            / "models"
            / "speaker"
        )

        config = s.SpeakerEmbeddingExtractorConfig(
            model=str(root / "campplus.onnx"),
            num_threads=1,
            provider="cpu",
            debug=False
        )

        if not config.validate():
            raise RuntimeError("Invalid CAM++ model")

        extractor = s.SpeakerEmbeddingExtractor(
            config
        )

        vad_config = s.VadModelConfig(
            silero_vad=s.SileroVadModelConfig(
                model=str(root / "silero_vad.onnx"),
                threshold=0.35,
                min_silence_duration=0.15,
                min_speech_duration=0.1,
                window_size=FRAME
            ),
            sample_rate=RATE,
            num_threads=1,
            provider="cpu",
            debug=False
        )

        if not vad_config.validate():
            raise RuntimeError("Invalid VAD model")

        vad = s.VoiceActivityDetector(
            vad_config,
            buffer_size_in_seconds=60
        )

        logger.info(
            "SPEAKER_READY embedding_dim=%d",
            extractor.dim
        )

        pending = np.zeros(0, dtype=np.float32)
        history = deque(maxlen=WINDOW // FRAME)

        expected = None
        cursor = 0
        since = 0
        windows = 0
        accepted = 0
        rejected = 0
        unknown = 0

        while not self.stop_event.is_set():
            try:
                offset, audio = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if expected != offset:
                pending = np.zeros(0, dtype=np.float32)
                history.clear()
                vad.reset()
                cursor = offset
                since = 0
                self.latest = (0, 0.0)

            expected = offset + audio.size
            pending = np.concatenate([pending, audio])

            while pending.size >= FRAME:

                if self.stop_event.is_set():
                    return

                frame = pending[:FRAME]
                pending = pending[FRAME:]
                cursor += FRAME

                vad.accept_waveform(frame)

                history.append((
                    frame,
                    int(vad.is_speech_detected())
                ))

                while not vad.empty():
                    vad.pop()

                since += 1

                if len(history) < WINDOW // FRAME:
                    continue

                if since < HOP_FRAMES:
                    continue

                since = 0
                windows += 1

                ratio = sum(x[1] for x in history) / len(history)

                if ratio < 0.4:
                    rejected += 1
                    self.latest = (0, 0.0)
                else:
                    block = np.concatenate([x[0] for x in history])

                    started = time.perf_counter()

                    stream = extractor.create_stream()
                    stream.accept_waveform(RATE, block)
                    stream.input_finished()

                    if extractor.is_ready(stream):
                        embedding = extractor.compute(stream)
                        speaker, score = self._identify(embedding)

                        accepted += 1
                        unknown += int(speaker == 0)

                        self.latest = (speaker, time.monotonic())

                        logger.info(
                            "SPEAKER id=%d audio=%.2f-%.2fs "
                            "similarity=%s speech=%.2f "
                            "compute_ms=%.1f dropped=%d",
                            speaker,
                            (cursor - WINDOW) / RATE,
                            cursor / RATE,
                            "new" if score is None else f"{score:.3f}",
                            ratio,
                            (time.perf_counter() - started) * 1000,
                            self.dropped
                        )
                    else:
                        rejected += 1
                        self.latest = (0, 0.0)

                if windows % 10 == 0:
                    logger.info(
                        "SPEAKER_STATS windows=%d accepted=%d "
                        "rejected=%d unknown=%d profiles=%d dropped=%d",
                        windows, accepted, rejected, unknown,
                        len(self.profiles), self.dropped
                    )
