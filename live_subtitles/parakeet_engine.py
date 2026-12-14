from __future__ import annotations

import logging
from collections import deque
import os
import re
import threading
import time

import numpy as np

from .parakeet_native import Parakeet
from .diarization_live import Diarizer, TimedWord
from pathlib import Path
from .engines import (
    SAMPLE_RATE,
    IDLE_POLL_S,
    Leveler,
    FLUSH_SILENCE_S
)

logger = logging.getLogger(__name__)

STEP = 1280
TAG = re.compile(r"<[^>]*>")


def _word_key(start, text):
    # A drain may add punctuation to a word already displayed at EOU.
    return start, text.rstrip(".,!?…;:") or text

_NATIVE_LOCK = threading.Lock()


class ParakeetVulkanEngine:

    backend_label = "AMD Vulkan - Nemotron 3.5"
    name = "Nemotron 3.5 Vulkan F16"

    def __init__(self):
        self.language = os.environ.get(
            "LIVE_SUBTITLES_VULKAN_LANGUAGE", "auto"
        )

        self.leveler = Leveler() if os.environ.get(
            "LIVE_SUBTITLES_VULKAN_LEVELER", "1"
        ) == "1" else None
        self.native = None
        self.enhancer = None
        self.locked = False
        self.diarizer = None
        self.primary = deque(maxlen=128) if os.environ.get("LIVE_SUBTITLES_OVERLAP") == "1" else None
        self.stream_offset = 0.0
        self.stream_open = False
        self.has_audio = False
        self.idle_fed = 0.0
        self.phrase = 0
        self.samples = 0
        self.calls = 0
        self.timings = []
        self.last_report = time.monotonic()

    def load(self):
        _NATIVE_LOCK.acquire()
        self.locked = True

        try:
            started = time.perf_counter()

            self.native = Parakeet(
                os.environ["LIVE_SUBTITLES_VULKAN_DLL"],
                os.environ["LIVE_SUBTITLES_VULKAN_MODEL"],
                "Vulkan0"
            )

            if os.environ.get("LIVE_SUBTITLES_ENHANCE") == "1":
                try:
                    from .enhancement import Enhancer
                    model = Path(os.environ["LIVE_SUBTITLES_VULKAN_MODEL"]).with_name("dpdfnet2.onnx")
                    self.enhancer = Enhancer(model)
                    self.dry_leveler = Leveler() if self.leveler else None
                    logger.info("DPDFNet2 ready")
                except Exception:
                    logger.exception("DPDFNet2 disabled, using original audio")
            if os.environ.get("LIVE_SUBTITLES_DIARIZATION") == "1":
                try:
                    model = Path(os.environ["LIVE_SUBTITLES_VULKAN_MODEL"]).with_name(
                        "nemotron-3-diarization-f16.gguf")
                    if not model.is_file():
                        raise FileNotFoundError(model)
                    self.diarizer = Diarizer(
                        os.environ["LIVE_SUBTITLES_VULKAN_DLL"], model,
                        os.environ.get("LIVE_SUBTITLES_DIAR_DEVICE", "Vulkan0"),
                        int(os.environ.get("LIVE_SUBTITLES_DIAR_MODE", "3")))
                except Exception:
                    logger.exception("DIAR_DISABLED; ASR continues")
            self._start_stream()

            logger.info(
                "VULKAN_READY load_s=%.3f language=%s leveler=%s",
                time.perf_counter() - started,
                self.language,
                self.leveler is not None
            )

        except Exception:
            self.close()
            raise

    def _start_stream(self):
        self.stream_offset = self.samples / SAMPLE_RATE
        info = self.native.start(self.language)
        self.stream_open = True
        self._pending = []
        self._emitted = None
        self._quiet_samples = 0
        self._open_word = False
        self.has_audio = False
        self.idle_fed = 0.0

        logger.info("VULKAN_STREAM %s", info)

    def _timed(self, text, word):
        if self.diarizer is None or self.diarizer.failed or not word:
            return text
        return TimedWord(text, self.stream_offset + float(word["start"]),
                         self.stream_offset + float(word["end"]), self.diarizer.timeline)

    def _updates(self, result):
        committed = []

        for word in result["words"]:
            # ABI 11 drains an open EOU word again at the next word boundary.
            if self._emitted is not None:
                previous, self._emitted = self._emitted, None
                if _word_key(word["start"], word["w"]) == previous:
                    continue
            value = TAG.sub("", word["w"]).strip()

            if value:
                committed.extend(self._timed(t, word) for t in value.split())

        if os.environ.get("LIVE_SUBTITLES_VULKAN_TRACE") == "1":
            if result.get("text") or committed:
                logger.info(
                    "VULKAN_TEXT native=%r overlay=%r",
                    result.get("text", ""),
                    committed
                )

        updates = []

        pending = []

        details = result.get("pending_meta", {}).get("words", [])
        eou = max((e["t"] for e in result.get("events", []) if e["type"] == "eou"), default=-1)
        for i, word in enumerate(result.get("pending", [])):
            detail = details[i] if i < len(details) else None
            value = TAG.sub("", word).split()
            if detail and _word_key(detail["start"], word) == self._emitted:
                continue
            if detail and detail["end"] <= eou:
                self._emitted = _word_key(detail["start"], word)
                committed.extend(self._timed(t, detail) for t in value)
            elif os.environ.get("LIVE_SUBTITLES_VULKAN_PENDING", "1") == "1":
                pending.extend(self._timed(t, detail) for t in value)

        if self.primary is not None and self.diarizer and not self.diarizer.failed:
            self.primary.extend((w.text, w.start) for w in committed if isinstance(w, TimedWord))
            if self.diarizer.tracks:
                from .selective_overlap import novel
                history = [*self.primary, *((w.text, w.start) for w in pending if isinstance(w, TimedWord))]
                extra = novel(self.diarizer.tracks, history, self.samples / SAMPLE_RATE, self.diarizer.timeline)
                self.diarizer.tracks = []
                logger.info("OVERLAP additional_words=%d", len(extra))
                committed.extend(TimedWord(w, a, b, self.diarizer.timeline, speaker=k, verified=True)
                                 for w, a, b, k in extra)

        if committed or pending != self._pending:
            updates.append(
                (committed, pending, self.phrase)
            )

        self._pending = pending
        self._open_word = bool(result.get("pending")) and self._emitted is None

        if result.get("eou"):
            self.phrase += 1

        return updates

    def _feed(self, piece, dry):
        started = time.perf_counter()

        if self.diarizer is not None:
            self.diarizer.submit(dry)
        result = self.native.feed(piece)
        if self.diarizer is not None:
            self.diarizer.poll()

        if os.environ.get(
            "LIVE_SUBTITLES_VULKAN_PENDING", "1"
        ) == "1" and "pending" not in result:
            raise RuntimeError(
                "Native DLL does not expose pending words"
            )

        self.timings.append(
            (time.perf_counter() - started) * 1000
        )

        self.samples += piece.size
        self.calls += 1

        now = time.monotonic()

        if now - self.last_report >= 10:
            logger.info(
                "VULKAN_STATS audio_s=%.2f calls=%d "
                "feed_p95_ms=%.2f feed_max_ms=%.2f",
                self.samples / SAMPLE_RATE,
                self.calls,
                float(np.percentile(self.timings, 95)),
                max(self.timings)
            )

            self.timings.clear()
            self.last_report = now

        return self._updates(result)

    def _finish(self):
        phrase = self.phrase
        updates = self._updates(self.native.finalize())
        self.native.stop()
        self.stream_open = self.has_audio = False
        self.phrase = phrase + 1
        return updates

    def process(self, audio):
        if self.diarizer is not None:
            self.diarizer.poll()
        updates = []

        if audio is None:

            if not self.stream_open or not self.has_audio:
                return []

            remaining = FLUSH_SILENCE_S - self.idle_fed

            if remaining > 1e-6:
                duration = min(IDLE_POLL_S, remaining)

                audio = np.zeros(
                    round(duration * SAMPLE_RATE),
                    dtype=np.float32
                )

                self.idle_fed += duration

            else:
                return self._finish()

        else:
            if audio.size == 0:
                return []

            if not self.stream_open:
                self._start_stream()
            self.has_audio = True
            self.idle_fed = 0.0

        # Feed idle padding through the leveler too, draining its partial 20 ms frame.
        if self.enhancer:
            dry, audio = self.enhancer.push(audio)
            if self.dry_leveler:
                dry = self.dry_leveler.process(dry)
        if self.leveler is not None:
            audio = self.leveler.process(audio)
        if not self.enhancer:
            dry = audio
        for offset in range(0, audio.size, STEP):
            piece = audio[offset:offset + STEP]
            if not self.stream_open:
                self._start_stream()
            self.has_audio = True
            original = dry[offset:offset + STEP]
            updates.extend(self._feed(piece, original))
            self._quiet_samples = 0 if original.any() else self._quiet_samples + piece.size
            if self._open_word and self._quiet_samples >= round(FLUSH_SILENCE_S * SAMPLE_RATE):
                updates.extend(self._finish())

        return updates

    def close(self):
        self.enhancer = None
        try:
            if self.native is not None:
                self.native.close()
                self.native = None

            self.stream_open = False

        finally:
            if self.diarizer is not None:
                try:
                    self.diarizer.close()
                except Exception:
                    logger.exception("Diarization shutdown")
                self.diarizer = None
            if self.locked:
                self.locked = False
                _NATIVE_LOCK.release()
