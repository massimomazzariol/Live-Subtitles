from __future__ import annotations

import logging
import os
import re
import threading
import time

import numpy as np

from .parakeet_native import Parakeet
from .engines import (
    SAMPLE_RATE,
    IDLE_POLL_S,
    Leveler,
    FLUSH_SILENCE_S
)

logger = logging.getLogger(__name__)

STEP = 1280
TAG = re.compile(r"<[^>]*>")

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
        self.locked = False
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
        info = self.native.start(self.language)
        self.stream_open = True
        self._pending = []
        self.has_audio = False
        self.idle_fed = 0.0

        logger.info("VULKAN_STREAM %s", info)

    def _updates(self, result):
        committed = []

        for word in result["words"]:
            value = TAG.sub("", word["w"]).strip()

            if value:
                committed.extend(value.split())

        if os.environ.get("LIVE_SUBTITLES_VULKAN_TRACE") == "1":
            if result.get("text") or committed:
                logger.info(
                    "VULKAN_TEXT native=%r overlay=%r",
                    result.get("text", ""),
                    committed
                )

        updates = []

        pending = []

        if os.environ.get(
            "LIVE_SUBTITLES_VULKAN_PENDING", "1"
        ) == "1":
            for word in result.get("pending", []):
                value = TAG.sub("", word).strip()
                pending.extend(value.split())

        if committed or pending != self._pending:
            updates.append(
                (committed, pending, self.phrase)
            )

        self._pending = pending

        if result.get("eou"):
            self.phrase += 1

        return updates

    def _feed(self, piece):
        started = time.perf_counter()

        result = self.native.feed(piece)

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

    def process(self, audio):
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
                updates.extend(
                    self._updates(self.native.finalize())
                )

                self.native.stop()
                self.stream_open = False
                self.has_audio = False
                self.phrase += 1

                return updates

        else:
            if audio.size == 0:
                return []

            if not self.stream_open:
                self._start_stream()

            if self.leveler is not None:
                audio = self.leveler.process(audio)

            self.has_audio = True
            self.idle_fed = 0.0

        for offset in range(0, audio.size, STEP):
            piece = audio[offset:offset + STEP]
            updates.extend(self._feed(piece))

        return updates

    def close(self):
        try:
            if self.native is not None:
                self.native.close()
                self.native = None

            self.stream_open = False

        finally:
            if self.locked:
                self.locked = False
                _NATIVE_LOCK.release()

