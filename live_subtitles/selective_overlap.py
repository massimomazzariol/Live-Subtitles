"""Experimental two-voice recovery. DirectML runs in a separate interpreter."""
import contextlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import numpy as np

RATE = 16000
N = 4 * RATE
ROOT = Path(__file__).resolve().parents[1]


def simultaneous(segments, now, after):
    """Require sustained two-way overlap and exclude any third voice."""
    recent = [(k, max(start, now - 3.5, after), min(stop, now - .25))
              for k, start, stop in segments if stop > max(after, now - 3.5)]
    for k, a, b in recent:
        for j, x, y in recent:
            left, right = max(a, x), min(b, y)
            if k == j or right - left < 1.5 or now - right > .8:
                continue
            if any(s not in (k, j) and p < right and q > left for s, p, q in recent):
                continue
            return left, right
    return None


def load_models():
    import onnxruntime as ort
    from .parakeet_native import Parakeet

    model = Path(os.environ["LIVE_SUBTITLES_VULKAN_MODEL"])
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 2
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(model.with_name("mossformer2_ss_16k.onnx")), options,
                                   providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    if "DmlExecutionProvider" not in session.get_providers():
        raise RuntimeError("DirectML unavailable")
    return session, Parakeet(os.environ["LIVE_SUBTITLES_VULKAN_DLL"], model)


def separate(audio, session, asr):
    tracks = session.run(["sources"], {"mix": audio[None, :]})[0]
    if tracks.shape != (2, N) or not np.isfinite(tracks).all():
        raise ValueError(f"Invalid separator result {tracks.shape}")
    combined = tracks.sum(axis=0)
    tracks *= np.clip(combined @ audio / max(combined @ combined, 1e-9), -10, 10)
    results = []
    for track in tracks:
        asr.start(os.environ.get("LIVE_SUBTITLES_VULKAN_LANGUAGE", "auto"))
        words = asr.feed(track)["words"]
        words.extend(asr.finalize()["words"])
        results.append(words)
        asr.stop()
    return tracks, results


def verify(memory, tracks, results, start, left, right):
    accepted = []
    ids = set()
    for track, words in zip(tracks, results):
        clip = track[round((left-start)*RATE):round((right-start)*RATE)]
        if len(clip) < 24000 or np.mean(clip**2) < 1e-6:
            return []
        v = memory.embed(clip)
        if v is None:
            return []
        speaker, score, margin = memory.profiles.match(v)
        if speaker is None or speaker in ids or score < .45 or margin < .08:
            return []
        ids.add(speaker)
        selected = [w for w in words if w["w"].strip() and
                    left <= start+w["start"] < start+w["end"] <= right]
        # Reject the entire phrase instead of cutting low-scoring words out of it.
        if len(selected) < 2 or not np.mean([w.get("conf", 0) for w in selected]) >= .6:
            return []
        accepted.append([(w["w"].strip(), start+w["start"], start+w["end"], speaker)
                         for w in selected])
    return accepted


def novel(tracks, primary, now, timeline=None):
    """Only add a distinct missing phrase when one track corroborates primary ASR."""
    def token(w):
        return re.sub(r"[^\w]", "", w.casefold())
    if len(tracks) != 2 or any(len(row) < 2 for row in tracks):
        return []
    tokens = [[token(w) for w, *_ in row] for row in tracks]
    pairs = [set(zip(row, row[1:])) for row in tokens]
    if pairs[0] & pairs[1] or any("" in row for row in tokens):
        return []
    if any(now - row[-1][2] > 4 or row[-1][2] > now for row in tracks):
        return []
    for i, row in enumerate(tracks):
        hits = {(text, t): speaker for w, a, _, speaker in tracks[1-i] for text, t in primary
                if abs(a - t) < .5 and token(w) == token(text)}
        if len({token(w) for w, _ in hits}) >= 2 and not any(
                                 token(w) in tokens[i] and row[0][1]-.6 <= t <= row[-1][2]+.6
                                 for w, t in primary):
            if timeline is not None:
                timeline.confirm(hits)
            return row
    return []


class SelectiveOverlap:
    def __init__(self):
        self.after = 0.
        self.thread = self.proc = self.result = None

    def _load(self):
        try:
            self.proc = subprocess.Popen(
                [str(ROOT / ".venv-directml/Scripts/python.exe"), "-m", "live_subtitles.selective_overlap"],
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW)
            if self.proc.stdout.read(4) != b"RDY!":
                raise RuntimeError("separator startup failed")
        except Exception as exc:
            self.result = exc

    def _run(self, audio):
        try:
            self.proc.stdin.write(audio.tobytes())
            self.proc.stdin.flush()
            data = self.proc.stdout.read(8*N)
            tracks = np.frombuffer(data, "<f4").reshape(2, N).copy()
            self.result = tracks, json.loads(self.proc.stdout.readline())
        except Exception as exc:
            self.result = exc

    def poll(self, memory, active, end):
        if self.thread:
            if self.thread.is_alive():
                if time.monotonic() - self.started > 8:
                    raise TimeoutError("overlap worker timeout")
                return None
            self.thread = None
            if isinstance(self.result, Exception):
                raise self.result
            if self.result is None:
                return None
            if end - self.after > 4 or time.monotonic() - self.started > 4:
                return []
            return verify(memory, *self.result, self.start, self.left, self.after)
        if len(memory.profiles.centroids) < 2 or len(memory.audio) < N:
            return None
        if self.proc is None:
            self.started = time.monotonic()
            self.thread = threading.Thread(target=self._load, daemon=True)
            self.thread.start()
            return None
        interval = simultaneous(memory.closed + active, end, self.after)
        if interval:
            self.left, self.after = interval
            self.start = end - 4
            self.started = time.monotonic()
            self.thread = threading.Thread(target=self._run, args=(memory.audio[-N:].copy(),), daemon=True)
            self.thread.start()
        return None

    def close(self):
        if self.proc:
            if self.thread and self.thread.is_alive():
                self.proc.kill()
            else:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=.4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.thread:
            self.thread.join(.5)
        if self.proc:
            self.proc.stdin.close()
            self.proc.stdout.close()


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        session, asr = load_models()
    out = sys.stdout.buffer
    try:
        out.write(b"RDY!")
        out.flush()
        while data := sys.stdin.buffer.read(4*N):
            stems, hypotheses = separate(np.frombuffer(data, "<f4"), session, asr)
            out.write(stems.astype("<f4").tobytes() + json.dumps(hypotheses).encode() + b"\n")
            out.flush()
    finally:
        asr.close()
