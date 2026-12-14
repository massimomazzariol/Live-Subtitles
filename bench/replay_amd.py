"""Bounded local WAV replay through the actual Vulkan engine, without capture or GUI."""
import argparse
import json
import logging
import os
import time
import wave
from pathlib import Path

import numpy as np
import soxr

from live_subtitles.parakeet_engine import ParakeetVulkanEngine
from live_subtitles.speaker_captions import SpeakerCaptionBuilder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--seconds", type=int, choices=range(1, 61), default=30, metavar="1..60")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--rows", action="store_true")
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--enhance", action="store_true")
    parser.add_argument("--packet-ms", type=int, choices=(50, 80), default=80)
    args = parser.parse_args()
    with wave.open(str(args.wav)) as f:
        if f.getsampwidth() != 2:
            parser.error("Use a PCM16 WAV")
        rate = f.getframerate()
        complete = f.getnframes() <= rate * args.seconds
        pcm = np.frombuffer(f.readframes(rate * args.seconds), dtype="<i2")
        audio = pcm.astype(np.float32).reshape(-1, f.getnchannels()).mean(1) / 32768
    if not audio.size:
        parser.error("Empty WAV")
    if rate != 16000:
        audio = soxr.resample(audio, rate, 16000)
    lab = Path(__file__).resolve().parents[2] / "parakeet-vulkan-lab"
    os.environ.setdefault("LIVE_SUBTITLES_VULKAN_DLL", str(lab / "source/build-vulkan/RelWithDebInfo/parakeet.dll"))
    os.environ.setdefault("LIVE_SUBTITLES_VULKAN_MODEL", str(lab / "models/nemotron-3.5-asr-streaming-0.6b-f16.gguf"))
    os.environ.update(LIVE_SUBTITLES_DIARIZATION="1", LIVE_SUBTITLES_DIAR_MODE="3",
                      LIVE_SUBTITLES_VULKAN_PENDING="1",
                      LIVE_SUBTITLES_VOICE_MEMORY=str(int(args.memory or args.overlap)),
                      LIVE_SUBTITLES_OVERLAP=str(int(args.overlap)),
                      LIVE_SUBTITLES_ENHANCE=str(int(args.enhance)))
    os.environ["LIVE_SUBTITLES_VULKAN_LANGUAGE"] = args.language
    logging.basicConfig(level=logging.INFO)
    engine = ParakeetVulkanEngine()
    builder = SpeakerCaptionBuilder()
    builder.configure(speaker_rows=args.rows or args.overlap, speaker_labels=args.rows or args.overlap)
    print(f"LOCAL REPLAY {audio.size/16000:.2f}s, recording OFF", flush=True)
    costs = []
    words = []
    last = None
    try:
        engine.load()
        from bench.cpu import process_cpu_s
        if not engine.diarizer or (args.enhance and not engine.enhancer):
            raise RuntimeError("Requested replay model unavailable")
        pids = [os.getpid(), engine.diarizer.process.pid]
        print("ASR and diarizer PIDs", pids, flush=True)
        cpu = process_cpu_s(pids)
        peak_queue = late = 0
        packet = args.packet_ms * 16
        start = time.perf_counter()
        for i in range(0, audio.size + 32000, packet):
            time.sleep(max(0, start + i/16000 - time.perf_counter()))
            before = time.perf_counter()
            events = engine.process(audio[i:i+packet] if i < audio.size else np.zeros(packet, np.float32))
            costs.append((time.perf_counter() - before)*1000)
            peak_queue = max(peak_queue, engine.diarizer.inbox.qsize())
            late += time.perf_counter() > start + (i + packet)/16000
            for committed, pending, _ in events:
                words.extend(map(str, committed))
                builder.add(committed, pending, i/16000)
            builder.tick(i/16000, 3)
            lines = builder.display_lines()
            state = [getattr(line, "runs", line) for line in lines]
            if state != last:
                print(f"{i/16000:.2f}", state)
                last = state
        print("Committed:", " ".join(words), "Pending:", builder.pending)
        corpus = Path(__file__).resolve().parents[1] / "benchmark-results/extreme/audio"
        if complete and args.wav.resolve().parent == corpus and (corpus / "manifest.json").is_file():
            from lab.advanced_asr_lab import align
            for case in json.loads((corpus / "manifest.json").read_text(encoding="utf-8-sig")):
                if case["wav"] == args.wav.name:
                    ref = " ".join(s["text"] for s in case["segments"])
                    print("Sequential WER", align(ref, " ".join(words)))
        print(f"process p95={np.percentile(costs,95):.2f}ms max={max(costs):.2f}ms")
        cores = (process_cpu_s(pids) - cpu)/(time.perf_counter()-start)
        print(f"CPU cores={cores:.2f} late={late}/{len(costs)} diar peak={peak_queue} final={engine.diarizer.inbox.qsize()}")
        if engine.diarizer.failed or (args.enhance and engine.enhancer.filter is None):
            raise RuntimeError("Replay worker failed")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
