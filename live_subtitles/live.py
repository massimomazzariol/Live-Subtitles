"""Live recogniser thread: pulls captured audio off the queue and runs a speech engine.

The engine (`engines.py`) holds all the decoding logic, so the benchmark can drive the
very same code on a simulated clock.
"""

from __future__ import annotations

import logging
import time
import queue
import threading
from typing import Callable

import numpy as np

from .engines import IDLE_POLL_S

logger = logging.getLogger(__name__)

# (newly committed words, words in progress, phrase id)
WordsCallback = Callable[[list[str], list[str], int], None]


class LiveRecognizer(threading.Thread):
    def __init__(self, engine, chunks: "queue.Queue[np.ndarray]",
                 on_words: WordsCallback, on_ready: Callable[[], None] | None = None,
                 on_error: Callable[[str], None] | None = None):
        super().__init__(name="live-recognizer", daemon=True)
        self.engine = engine
        self.chunks = chunks
        self.on_words = on_words
        self.on_ready = on_ready
        self.on_error = on_error
        self._stopping = threading.Event()

    def stop(self) -> None:
        self._stopping.set()

    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:
            logger.exception("Live recogniser crashed")
            if self.on_error:
                self.on_error(str(exc))
        finally:
            close = getattr(self.engine, "close", None)
            if close:
                close()

    def _run(self) -> None:
        self.engine.load()
        # Drop audio that queued up while the model loaded; captions should start "now".
        while not self.chunks.empty():
            self.chunks.get_nowait()
        if self.on_ready:
            self.on_ready()
        last_diag = 0.0
        while not self._stopping.is_set():
            try:
                parts = [self.chunks.get(timeout=IDLE_POLL_S)]
                while True:   # drain whatever else is waiting so decoding catches up in one go
                    try:
                        parts.append(self.chunks.get_nowait())
                    except queue.Empty:
                        break
                audio = np.concatenate(parts)

                started = time.perf_counter()
                updates = self.engine.process(audio)
                elapsed = time.perf_counter() - started

                if getattr(
                    self.engine, "backend_label", ""
                ).startswith("AMD Vulkan"):

                    now = time.monotonic()
                    queued = self.chunks.qsize()

                    if now - last_diag >= 5 or queued >= 10:
                        logger.info(
                            "VULKAN_QUEUE blocks=%d "
                            "audio_ms=%.1f processing_ms=%.1f "
                            "waiting_blocks=%d",
                            len(parts),
                            audio.size / 16,
                            elapsed * 1000,
                            queued
                        )
                        last_diag = now
            except queue.Empty:
                updates = self.engine.process(None)
            for update in updates:
                if self._stopping.is_set():
                    break
                self.on_words(*update)
