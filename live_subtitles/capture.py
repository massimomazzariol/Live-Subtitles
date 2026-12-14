"""System-audio capture: WASAPI loopback -> 16 kHz mono float32 chunks on a queue.

Windows only delivers loopback packets while something is playing, so silence shows
up as *no* chunks, not zero-filled ones. The live engine handles that gap.
"""

from __future__ import annotations

import logging
import queue
import threading

import numpy as np
import pyaudiowpatch as pyaudio
import soxr

logger = logging.getLogger(__name__)

TARGET_RATE = 16000
# PortAudio initialization and teardown share process-wide state with the settings UI.
_pa_lock = threading.Lock()


def _devices(pa):
    host = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    devices = [d for d in pa.get_device_info_generator() if d["hostApi"] == host["index"]]
    loops = [d for d in devices if d.get("isLoopbackDevice") and d["maxInputChannels"] > 0
             and d["defaultSampleRate"] > 0 and d["index"] >= 0]
    default = next((d for d in devices if d["index"] == host.get("defaultOutputDevice")
                    and not d.get("isLoopbackDevice") and d["maxOutputChannels"] > 0), None)
    return loops, default


def list_output_devices() -> list[str]:
    """Names of the loopback-capable output devices (what the user hears through)."""
    with _pa_lock, pyaudio.PyAudio() as pa:
        loops, _ = _devices(pa)
        return [d["name"] for d in loops]


def downmix(frames: np.ndarray, dialogue_boost: bool) -> np.ndarray:
    """(n, channels) -> (n,). On surround output, lean on the centre channel where dialogue lives."""
    channels = frames.shape[1]
    if channels == 1:
        return frames[:, 0]
    if dialogue_boost and channels >= 6:
        # WAVEFORMATEXTENSIBLE order: FL, FR, FC, LFE, then surrounds.
        return 0.6 * frames[:, 2] + 0.2 * (frames[:, 0] + frames[:, 1])
    if channels >= 6:
        return frames[:, [0, 1, 2]].mean(axis=1)
    return frames[:, :2].mean(axis=1)


class LoopbackCapture:
    def __init__(self, device_name: str = "", dialogue_boost: bool = True):
        self.device_name = device_name
        self.dialogue_boost = dialogue_boost
        self.chunks: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)
        self.device_label = ""
        self._pa: pyaudio.PyAudio | None = None
        self._stream = None
        self._resampler: soxr.ResampleStream | None = None
        self._channels = 2

    def start(self) -> None:
        with _pa_lock:
            if self._pa is not None:
                raise RuntimeError("Capture already started")
            self._pa = pyaudio.PyAudio()
            try:
                self._open()
            except Exception:
                self._close()
                raise

    def _open(self) -> None:
        assert self._pa is not None
        dev = self._pick_device()
        self._channels = int(dev["maxInputChannels"])
        rate = int(dev["defaultSampleRate"])
        self._resampler = soxr.ResampleStream(rate, TARGET_RATE, 1, dtype="float32", quality="HQ")
        self._stream = self._pa.open(
            start=False,
            format=pyaudio.paFloat32,
            channels=self._channels,
            rate=rate,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=int(rate * 0.05),
            stream_callback=self._callback,
        )
        self._stream.start_stream()
        self.device_label = dev["name"]
        logger.info("Capturing %s (%d ch @ %d Hz)", dev["name"], self._channels, rate)

    def stop(self) -> None:
        with _pa_lock:
            self._close()

    def _close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
            except Exception:
                logger.exception("Error stopping loopback stream")
            try:
                self._stream.close()
            except Exception:
                logger.exception("Error closing loopback stream")
            self._stream = None
        self._resampler = None
        if self._pa is not None:
            pa, self._pa = self._pa, None
            try:
                pa.terminate()
            except Exception:
                logger.exception("Error terminating PortAudio")

    def disconnected(self) -> bool:
        with _pa_lock:
            try:
                return self._stream is not None and not self._stream.is_active()
            except OSError:
                return True

    def _pick_device(self) -> dict:
        assert self._pa is not None
        loops, default = _devices(self._pa)
        if self.device_name:
            for dev in loops:
                if dev["name"] == self.device_name:
                    return dev
            logger.warning("Device %r not found; using the default output", self.device_name)
        if default:
            for dev in loops:
                if dev["name"].removesuffix(" [Loopback]") == default["name"]:
                    return dev
        if not default and len(loops) == 1:
            logger.warning("Invalid WASAPI default, using only loopback %s", loops[0]["name"])
            return loops[0]
        raise RuntimeError("No matching WASAPI loopback. Connect or select a playback device and restart captions.")

    def _callback(self, in_data, frame_count, time_info, status):
        try:
            frames = np.frombuffer(in_data, dtype=np.float32).reshape(-1, self._channels)
            mono = downmix(frames, self.dialogue_boost).astype(np.float32, copy=False)
            out = self._resampler.resample_chunk(mono)
            if out.size:
                try:
                    self.chunks.put_nowait(out)
                except queue.Full:  # the recogniser fell behind; drop the oldest audio
                    try:
                        self.chunks.get_nowait()
                    except queue.Empty:
                        pass
                    self.chunks.put_nowait(out)
        except Exception:
            logger.exception("Loopback callback failed")
        return (None, pyaudio.paContinue)
