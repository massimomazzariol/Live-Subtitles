
"""Experimental isolated Sortformer worker and shared sample-time attribution."""
from __future__ import annotations

import ctypes as C
import logging
import multiprocessing as mp
import os
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
PALETTE = ("#86D8FF", "#FFD28A", "#B4EFA0", "#F1A9DE", "#C4B5FD", "#FFAE91", "#A0EEE3", "#EEEE91")


def overlap(a, b, x, y):
    return max(0.0, min(b, y) - max(a, x))


def choose_speaker(a, b, segments, frontier):
    """Assign only unambiguous intervals; allow conservative trailing-word tolerance."""
    if not (0 <= a < b):
        return None
    # Union overlapping intervals for each speaker instead of double-counting.
    grouped = {}
    for k, x, y in segments:
        grouped.setdefault(k, []).append((x, y))
    scores = {}
    for k, intervals in grouped.items():
        merged = []
        for x, y in sorted(intervals):
            if merged and x <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(y, merged[-1][1]))
            else:
                merged.append((x, y))
        scores[k] = sum(overlap(a, b, x, y) for x, y in merged)
    ranked = sorted(scores.items(), key=lambda p: p[1], reverse=True)
    duration = b - a
    if ranked and ranked[0][1] >= 0.6 * duration:
        winner = ranked[0][0]
        # A word crossing a new turn may have a delayed ASR timestamp.
        late_start = not any(k == winner and x <= a < y for k, x, y in segments)
        earlier_other = any(k != winner and a - .35 <= y <= a for k, x, y in segments)
        if late_start and earlier_other:
            return None
        if len(ranked) == 1 or ranked[1][1] < 0.3 * duration:
            return winner
        return None
    # Wait for the diarizer's right context before extending a previous voice.
    if frontier < b + 0.60:
        return None
    candidates = {k for k, x, y in segments if x <= a and a - .35 <= y <= b and b - y <= .35}
    nearby = {k for k, x, y in segments if overlap(a - .35, b + .12, x, y) > 0}
    if len(candidates) == 1 and nearby <= candidates:
        return next(iter(candidates))
    return None


class Timeline:
    def __init__(self, asr_delay=0.):
        self.asr_delay = asr_delay
        self.lock = threading.Lock()
        self.closed = []
        self.active = []
        self.frontier = 0.0
        self.enabled = True
        self.identities = None
        self.confirmed = {}
        self.revision = 0

    def ingest(self, end, closed, active, verified=None):
        with self.lock:
            self.revision += 1
            self.frontier = end
            if self.confirmed:
                self.confirmed = {key: k for key, k in self.confirmed.items() if key[1] >= end - 30}
            self.closed.extend(closed)
            self.closed = [s for s in self.closed if s[2] >= end - 60]
            self.active = active
            if verified is None:
                self.identities = None
            else:
                keys = {(k, x) for k, x, _ in self.closed + active}
                ids = self.identities or {}
                ids.update({(k, x): identity for k, x, identity in verified})
                self.identities = {key: ids[key] for key in keys if key in ids}

    def disable(self):
        with self.lock:
            self.enabled = False
            self.revision += 1

    def confirm(self, matches):
        with self.lock:
            self.confirmed.update(matches)
            self.revision += 1

    def resolve(self, a, b, text=None):
        with self.lock:
            if not self.enabled:
                return None
            if (text, a) in self.confirmed:
                return self.confirmed[text, a]
            a, b = max(0., a - self.asr_delay), b - self.asr_delay
            segments = [(k, x, y) for k, x, y in self.closed + self.active
                        if x <= b + .12 and y >= a - .35]
            slot = choose_speaker(a, b, segments, self.frontier)
            if self.identities is None or slot is None:
                return slot
            turns = [(overlap(a, b, x, y), x) for k, x, y in segments if k == slot and x <= b]
            return self.identities.get((slot, max(turns)[1])) if turns else None


@dataclass
class TimedWord:
    text: str
    start: float
    end: float
    timeline: Timeline
    speaker: int | None = field(default=None, compare=False)
    revision: int = field(default=-1, compare=False)
    verified: bool = field(default=False, compare=False)

    def __str__(self):
        return self.text

    def resolve(self):
        # Freeze old lines before the worker evicts their supporting segments.
        if self.revision >= 0 and self.timeline.frontier - self.end > 12:
            return self.speaker
        if not self.verified and self.revision != self.timeline.revision:
            self.revision = self.timeline.revision
            self.speaker = self.timeline.resolve(self.start, self.end, self.text)
        return self.speaker


class ColoredLine(str):
    def __new__(cls, runs):
        obj = super().__new__(cls, " ".join(text for text, _ in runs))
        grouped = []
        for text, speaker in runs:
            if grouped and grouped[-1][1] == speaker:
                grouped[-1] = (grouped[-1][0] + " " + text, speaker)
            else:
                grouped.append((text, speaker))
        obj.runs = tuple(grouped)
        return obj


def _worker(dll, model, device, mode, inbox, outbox):
    """Runs exclusively in the child process; native bindings match tested ABI 11."""
    ctx = stream = separator = None
    try:
        os.environ["PARAKEET_DEVICE"] = device
        handle = os.add_dll_directory(str(Path(dll).parent))
        lib = C.CDLL(dll)
        ptr = C.c_void_p
        pcm = C.POINTER(C.c_float)

        class Segment(C.Structure):
            _fields_ = [("speaker", C.c_int), ("start", C.c_float), ("end", C.c_float)]

        seg = C.POINTER(Segment)

        def bind(name, result, *params):
            fn = getattr(lib, "parakeet_capi_" + name)
            fn.restype = result
            fn.argtypes = list(params)
            return fn

        abi = bind("abi_version", C.c_int)
        load = bind("load", ptr, C.c_char_p)
        load_error = bind("load_error", C.c_char_p)
        error = bind("last_error", C.c_char_p, ptr)
        free = bind("free", None, ptr)
        kind = bind("model_kind", C.c_int, ptr)
        begin = bind("diarize_stream_begin_latency", ptr, ptr, C.c_int)
        feed = bind("diarize_stream_feed", C.c_int, ptr, pcm, C.c_int, C.c_int, C.POINTER(seg), C.POINTER(C.c_int))
        active = bind("diarize_stream_active", C.c_int, ptr, C.POINTER(seg), C.POINTER(C.c_int))
        free_segments = bind("free_diar_segments", None, seg)
        free_stream = bind("diarize_stream_free", None, ptr)
        if abi() != 11:
            raise RuntimeError("Unexpected diarization ABI")
        ctx = load(model.encode("utf-8"))
        if not ctx:
            raise RuntimeError(load_error())
        if kind(ctx) != 2:
            raise RuntimeError("Wrong model kind")
        stream = begin(ctx, mode)
        if not stream:
            raise RuntimeError(error(ctx))
        outbox.put(("ready", device, mode), timeout=1)

        def read(fn, *params):
            p, n = seg(), C.c_int()
            try:
                if fn(*params, C.byref(p), C.byref(n)):
                    raise RuntimeError(error(ctx))
                return [(p[i].speaker, p[i].start, p[i].end) for i in range(n.value)]
            finally:
                free_segments(p)

        memory = None
        if os.environ.get("LIVE_SUBTITLES_VOICE_MEMORY") == "1":
            try:
                from .speaker_identity import VoiceMemory
                memory = VoiceMemory()
                outbox.put(("memory", "CAM++ ready"), timeout=1)
                if os.environ.get("LIVE_SUBTITLES_OVERLAP") == "1":
                    from .selective_overlap import SelectiveOverlap
                    separator = SelectiveOverlap()
            except Exception as exc:
                outbox.put(("memory", f"CAM++ disabled: {exc}"), timeout=1)
        samples = 0
        while True:
            block = inbox.get()
            if block is None:
                break
            x = np.ascontiguousarray(block, dtype=np.float32)
            samples += x.size
            closed = read(feed, stream, x.ctypes.data_as(pcm), x.size, 0)
            opened = read(active, stream)
            verified = None
            if memory:
                try:
                    verified = memory.feed(x, samples / 16000, closed, opened)
                except Exception as exc:
                    memory = None
                    outbox.put(("memory", f"CAM++ disabled: {exc}"), timeout=1)
            outbox.put(("data", samples / 16000, closed, opened, verified), timeout=1)
            if separator and memory:
                try:
                    tracks = separator.poll(memory, opened, samples / 16000)
                    if tracks is not None:
                        outbox.put(("overlap", tracks), timeout=.5)
                except Exception as exc:
                    separator.close()
                    separator = None
                    outbox.put(("memory", f"Overlap disabled: {exc}"), timeout=.5)
    except Exception as exc:
        try:
            outbox.put(("error", str(exc)), timeout=.5)
        except Exception:
            pass
        raise
    finally:
        if separator:
            separator.close()
        if stream:
            free_stream(stream)
        if ctx:
            free(ctx)


class Diarizer:
    def __init__(self, dll, model, device="Vulkan0", mode=3):
        # Nemotron emits words about three 80 ms frames late (bench.speaker_delay).
        self.timeline = Timeline(asr_delay=.24)
        self.tracks = []
        self.failed = False
        self.context = mp.get_context("spawn")
        self.inbox = self.context.Queue(maxsize=64)
        self.outbox = self.context.Queue(maxsize=128)
        self.process = self.context.Process(target=_worker, args=(str(dll), str(model), device, mode, self.inbox, self.outbox), daemon=True)
        self.process.start()
        self.calls = 0

    def fail(self, reason):
        if not self.failed:
            log.warning("DIAR_DISABLED: %s; ASR continues", reason)
            self.failed = True
            self.timeline.disable()

    def poll(self):
        if self.failed:
            return
        try:
            while True:
                try:
                    item = self.outbox.get_nowait()
                except queue.Empty:
                    break
                if item[0] == "data":
                    self.timeline.ingest(*item[1:])
                elif item[0] == "ready":
                    log.info("DIAR_READY device=%s mode=%s", *item[1:])
                elif item[0] == "memory":
                    log.info("%s", item[1])
                elif item[0] == "overlap":
                    self.tracks = item[1]
                    log.info("OVERLAP verified_tracks=%d", len(self.tracks))
                else:
                    self.fail(item[1])
                    return
            if not self.process.is_alive():
                self.fail(f"worker exit {self.process.exitcode}")
        except Exception as exc:
            self.fail(str(exc))

    def submit(self, block):
        self.poll()
        if self.failed:
            return
        try:
            self.inbox.put_nowait(np.ascontiguousarray(block, dtype=np.float32).copy())
            self.calls += 1
            if self.calls % 200 == 0:
                log.info("DIAR_QUEUE blocks=%d audio_s=%.2f", self.inbox.qsize(), self.timeline.frontier)
        except Exception as exc:
            self.fail(f"input queue unavailable: {exc}")

    def close(self):
        self.timeline.disable()
        try:
            self.inbox.put_nowait(None)
        except Exception:
            pass
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1)
        for q in (self.inbox, self.outbox):
            q.cancel_join_thread()
            q.close()
