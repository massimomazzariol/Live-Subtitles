"""Local AMD acceptance fixtures and accelerated screening. No audio device access."""
import argparse
import csv
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import time

import numpy as np

from lab.advanced_asr_lab import read_wav
from live_subtitles.parakeet_engine import ParakeetVulkanEngine
from live_subtitles.speaker_captions import SpeakerCaptionBuilder

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT.parent / "parakeet-vulkan-lab"
DATA = ROOT / "benchmark-results"
EVIDENCE = DATA / "acceptance"
OUT = EVIDENCE / os.environ.get("AMD_ACCEPTANCE_RUN","")
if OUT.resolve() != EVIDENCE.resolve() and OUT.resolve().parent != EVIDENCE.resolve():
    raise ValueError("AMD_ACCEPTANCE_RUN must be a single run directory name")
RATE = 16000
SCREEN = ["tune_mf_fast", "tune_mm_noise5", "tune_mm_overlap"]
BASE = "auto-3-raw-slot"


def matrix():
    return ["-".join(x) for x in itertools.product(("auto", "de"), "3210", ("raw", "wet"),
                                                    ("slot", "memory", "overlap"))]


def configure(key):
    if key not in matrix():
        raise ValueError(key)
    lang, mode, fx, voice = key.split("-")
    os.environ.update(LIVE_SUBTITLES_VULKAN_DLL=str(LAB / "source/build-vulkan/RelWithDebInfo/parakeet.dll"),
                      LIVE_SUBTITLES_VULKAN_MODEL=str(LAB / "models/nemotron-3.5-asr-streaming-0.6b-f16.gguf"),
                      LIVE_SUBTITLES_VULKAN_LANGUAGE="de-DE" if lang == "de" else "auto",
                      LIVE_SUBTITLES_VULKAN="1", LIVE_SUBTITLES_VULKAN_PENDING="1",
                      LIVE_SUBTITLES_VULKAN_LEVELER="1", LIVE_SUBTITLES_DIARIZATION="1",
                      LIVE_SUBTITLES_DIAR_MODE=mode, LIVE_SUBTITLES_ENHANCE=str(int(fx == "wet")),
                      LIVE_SUBTITLES_VOICE_MEMORY=str(int(voice != "slot")),
                      LIVE_SUBTITLES_OVERLAP=str(int(voice == "overlap")))
    return voice != "slot"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fixture(name):
    if name.startswith("duet_"):
        folder = DATA / "overlap/audio"
        row = next(r for r in load(folder/"manifest.json") if r["id"] == name[5:])
        path = folder / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Fixture changed: {path}")
        with np.load(path,allow_pickle=False) as data:
            audio = data["mix"].astype(np.float32).reshape(-1)
        return audio,[dict(start=a/RATE,end=b/RATE,speaker=src["speaker"],text=src["reference"])
                      for (a,b),src in zip(row["intervals_samples"],row["origins"])]
    if name == "human_switch":
        german, turns = fixture("holdout_de")
        english, whispers = fixture("whisper")
        split = round(turns[2]["start"] * RATE)
        gap = np.zeros(RATE//2, np.float32)
        offset = (split+len(gap))/RATE
        refs = turns[:2] + [dict(t, speaker=2, start=t["start"]+offset, end=t["end"]+offset)
                            for t in whispers]
        shift = (len(english)+2*len(gap))/RATE
        refs.extend(dict(t, start=t["start"]+shift, end=t["end"]+shift) for t in turns[2:])
        return np.concatenate([german[:split], gap, english, gap, german[split:]]), refs
    for folder in ("extreme/audio", "advanced/audio", "acceptance/human"):
        base = DATA / folder
        if not (base / "manifest.json").exists():
            continue
        row = next((r for r in load(base / "manifest.json") if r["id"] == name), None)
        if row:
            path = base / row["wav"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Fixture changed: {path}")
            audio = read_wav(path)
            if "segments" in row:
                return audio, row["segments"]
            if not row["reference"]:
                return audio, []
            turns = [dict(speaker=1 if name == "short" else 0, start=.5,
                          end=row["target_end_samples"]/RATE, text=row["reference"])]
            if name == "mixed":
                turns = []
                pos = .5
                for k, item in enumerate(("de_male_normal","fr_female_normal","de_female_fast")):
                    track, ref = fixture(item)
                    end = pos+len(track)/RATE
                    turns.append(dict(speaker=k,start=pos,end=end,text=ref[0]["text"]))
                    pos = end
            turns.append(dict(speaker=0, start=row["probe_start_samples"]/RATE,
                              end=len(audio)/RATE-3.2, text=row["probe"]))
            return audio, turns
    base = DATA / "corpus"
    with (base / "manifest.csv").open(encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["id"] == name)
    audio = read_wav(base / (name + ".wav"))
    return audio, [dict(speaker=0, start=0, end=len(audio)/RATE, text=row["reference"])]


def playlist(names):
    parts, cases = [], []
    offset = 0
    for name in names:
        audio, ref = fixture(name)
        audio = np.pad(audio, (0, 32000 + (-len(audio)) % 800))
        cases.append(dict(name=name, start=offset/RATE, duration=len(audio)/RATE, ref=ref,
                          sha256=hashlib.sha256(audio.tobytes()).hexdigest()))
        parts.append(audio)
        offset += len(audio)
    return np.concatenate(parts), cases


def screen(key, names, path):
    rows = configure(key)
    audio, cases = playlist(names)
    engine = ParakeetVulkanEngine()
    builder = SpeakerCaptionBuilder()
    builder.configure(speaker_rows=rows, speaker_labels=rows)
    start = time.perf_counter()
    words, costs, paints = [], [], []
    try:
        engine.load()
        startup = time.perf_counter()-start
        diar = engine.diarizer
        if not diar or key.split("-")[2] == "wet" and not engine.enhancer:
            raise RuntimeError("model unavailable")
        peak = 0
        for i in range(0, len(audio), 800):
            # Keep accelerated replay from outrunning the worker at startup.
            limit = time.monotonic()+8
            while diar.inbox.qsize() > 15 and not diar.failed:
                diar.poll()
                if time.monotonic() > limit:
                    raise TimeoutError("diarizer stalled")
                time.sleep(.005)
            t = time.perf_counter()
            events = engine.process(audio[i:i+800])
            costs.append((time.perf_counter()-t)*1000)
            peak = max(peak, diar.inbox.qsize())
            now = (i+800)/RATE
            for committed, pending, _ in events:
                builder.add(committed, pending, now)
                words.extend((w, now) for w in committed)
            builder.tick(now, 4)
            lines = builder.display_lines()
            if not paints or paints[-1][1] != lines:
                paints.append([now, lines])
        deadline = time.monotonic()+5
        while diar.timeline.frontier < engine.samples/RATE-.001 and time.monotonic() < deadline and not diar.failed:
            diar.poll()
            time.sleep(.01)
        if diar.failed or diar.timeline.frontier < engine.samples/RATE-.001:
            raise RuntimeError("incomplete diarization")
        if rows and diar.timeline.identities is None or engine.enhancer and engine.enhancer.filter is None:
            raise RuntimeError("optional model failed")
        result = dict(key=key, kind="burst", cases=cases, startup=startup, queue_peak=peak,
                      words=[[str(w), w.start, w.end, w.resolve(), now, getattr(w,"verified",False)] for w, now in words],
                      segments=diar.timeline.closed + diar.timeline.active, costs=costs, paints=paints,
                      pending=builder.pending)
    finally:
        t = time.perf_counter()
        engine.close()
    result.update(shutdown=time.perf_counter()-t, worker_exit=diar.process.exitcode)
    save(path, result)
    print(key, len(words), round(np.percentile(costs, 95), 1), result["worker_exit"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", nargs="+", default=matrix(), choices=matrix())
    parser.add_argument("--cases", nargs="+", default=SCREEN)
    parser.add_argument("--out", default="screen")
    args = parser.parse_args()
    failed = []
    digest = hashlib.sha256()
    for folder in (ROOT/"live_subtitles", ROOT/"bench"):
        for src in sorted(folder.glob("*.py")):
            digest.update(src.read_bytes())
    source = digest.hexdigest()
    for key in args.keys:
        path = OUT / args.out / (key+".json")
        if path.exists():
            cached = load(path)
            if (cached.get("source") != source or cached["cases"] != playlist(args.cases)[1]
                    or cached["worker_exit"] != 0):
                raise ValueError("choose a fresh AMD_ACCEPTANCE_RUN for different code or fixtures")
            continue
        try:
            screen(key, args.cases, path)
            data = load(path)
            data["source"] = source
            save(path,data)
            if data["worker_exit"] != 0:
                raise RuntimeError("diarizer exit error")
        except Exception as exc:
            failed.append(key)
            logging.exception("screen %s", key)
            save(path.with_suffix(".error"), dict(key=key, error=repr(exc)))
    if failed:
        raise SystemExit("Failed configurations: " + ", ".join(failed))


if __name__ == "__main__":
    main()
