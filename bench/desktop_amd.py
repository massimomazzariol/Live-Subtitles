"""Exercise LiveRecognizer, Qt overlay and optional real WASAPI. No raw loopback audio is saved."""
import argparse
import logging
import os
import queue
import subprocess
import threading
import time
import inspect
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer, Qt, QObject, Signal
from PySide6.QtWidgets import QApplication

from bench.acceptance import OUT, BASE, RATE, configure, matrix, playlist, save
from bench.cpu import process_cpu_s
from live_subtitles.capture import LoopbackCapture
from live_subtitles.live import LiveRecognizer
from live_subtitles.overlay import CaptionOverlay
from live_subtitles.parakeet_engine import ParakeetVulkanEngine
from live_subtitles.renderer import text_width_fn
from live_subtitles.settings import Appearance, Layout
from live_subtitles.speaker_captions import SpeakerCaptionBuilder

clock = time.perf_counter


class Bridge(QObject):
    words = Signal(object, object)
    ready = Signal()


class ObservedOverlay(CaptionOverlay):
    after = None

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.after and self._opacity > .05:
            self.after(self.lines)


class Chunks(queue.Queue):
    def __init__(self):
        super().__init__(400)
        self.peak = self.drops = self.samples = 0

    def put_nowait(self, x):
        try:
            super().put_nowait(x)
        except queue.Full:
            self.drops += 1
            raise
        self.samples += len(x)
        self.peak = max(self.peak, self.qsize())


def sample(pids):
    cmd = ["powershell.exe", "-NoProfile", "-File", str(Path(__file__).with_name("sample_amd.ps1"))]
    # Windows PowerShell -File cannot bind array arguments. Query one PID per invocation.
    rows = []
    for pid in pids:
        result = subprocess.run(cmd + [str(pid)], capture_output=True, timeout=15, text=True,
                                creationflags=subprocess.CREATE_NO_WINDOW, check=True)
        rows.append([int(x) for x in result.stdout.split()])
    return rows


def play(audio, stop, state):
    import pyaudiowpatch as pa
    import soxr
    with pa.PyAudio() as api:
        device = api.get_default_wasapi_device(d_out=True)
        rate, channels = int(device["defaultSampleRate"]), int(device["maxOutputChannels"])
        x = soxr.resample(audio, RATE, rate) * .17
        output = np.zeros((len(x), channels), np.float32)
        output[:, :2] = x[:, None]
        stream = api.open(output=True, output_device_index=device["index"], rate=rate,
                          channels=channels, format=pa.paFloat32, frames_per_buffer=rate//20)
        try:
            state["play"] = clock()
            state["device_latency"] = stream.get_output_latency()
            for i in range(0, len(x), rate//20):
                if stop.is_set():
                    break
                stream.write(output[i:i+rate//20].tobytes(), exception_on_underflow=True)
        finally:
            stream.close()


def correlate(x, y):
    """Estimate the captured position of a known playback excerpt, using normalized correlation."""
    size = 1 << (len(x)+len(y)).bit_length()
    c = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(y[::-1], size), size)
    lag = int(np.argmax(c)) - len(y)+1
    a, b = max(0, lag), max(0, -lag)
    n = min(len(x)-a, len(y)-b)
    score = float(c[lag+len(y)-1]/max(np.linalg.norm(x[a:a+n])*np.linalg.norm(y[b:b+n]), 1e-10))
    return lag/RATE, score


def align_packets(packets, audio):
    return correlate(np.concatenate(packets),audio[:RATE*7])


def run(args):
    rows = configure(args.key)
    if not args.wasapi:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    audio, cases = playlist(args.cases)
    period = len(audio)/RATE
    duration = args.seconds or period
    if args.wasapi and (args.seconds or period > 65):
        raise ValueError("WASAPI requires one bounded playlist up to 65 s")
    path = OUT / args.out / (args.key+".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    layout = Layout(locked=True)
    ap = Appearance()
    overlay = ObservedOverlay(ap, layout)
    builder = SpeakerCaptionBuilder(fits=text_width_fn(ap, layout.width))
    if rows:
        builder.configure(speaker_rows=True, speaker_labels=True)
    chunks = Chunks()
    capture = LoopbackCapture() if args.wasapi else None
    engine = ParakeetVulkanEngine()
    bridge = Bridge()
    stop = threading.Event()
    start = clock()
    state = dict(kind="wasapi" if capture else "paced", key=args.key, cases=cases, duration=duration,
                 implementation=inspect.getfile(ParakeetVulkanEngine), simulated_callback=args.resample,
                 platform=app.platformName(), errors=[], frames=[], costs=[], samples=[], segments=[],
                 callbacks=0, status_flags=0, diar_peak=0, resource_errors=[], screenshots=[],
                 idle_during_feed=0, stale=[], period=period)
    observed, commits, pending, probe = {}, [], [], []
    source = engine.process
    last_closed = set()
    threads = []

    def process(x):
        before = clock()
        if x is None and "play" in state and .3 < before-state["play"] < duration-.1:
            state["idle_during_feed"] += 1
        if capture and x is not None and engine.samples < RATE*10:
            # Input is contiguous. engine.samples follows the leveler's buffered 20 ms frames.
            probe.append(x.copy())
        updates = source(x)
        state["costs"].append(round(1000*(clock()-before), 3))
        d = engine.diarizer
        if d is None or d.failed:
            raise RuntimeError("diarizer failed")
        state["diar_peak"] = max(state["diar_peak"], d.inbox.qsize())
        closed = set(d.timeline.closed)
        state["segments"].extend(sorted(closed-last_closed, key=lambda s:s[1]))
        last_closed.clear()
        last_closed.update(closed)
        if args.key.split("-")[2] == "wet" and (not engine.enhancer or engine.enhancer.filter is None):
            raise RuntimeError("enhancement failed")
        return updates

    engine.process = process

    def background(fn):
        def work():
            try:
                fn()
            except Exception as exc:
                state["errors"].append(repr(exc))
        th = threading.Thread(target=work, daemon=True)
        threads.append(th)
        th.start()

    def feed():
        if capture:
            play(audio, stop, state)
            return
        n = round(duration*20)
        if args.resample:
            import soxr
            loop = LoopbackCapture()
            loop.chunks = chunks
            loop._resampler = soxr.ResampleStream(48000, RATE, 1, dtype="float32", quality="HQ")
            stereo = np.repeat(soxr.resample(audio,RATE,48000)[:,None],2,axis=1)
        for i in range(n):
            if stop.wait(max(0, state["play"]+(i+1)/20-clock())):
                return
            pos = i*800 % len(audio)
            if args.resample:
                loop._callback(stereo[pos*3:pos*3+2400].tobytes(),2400,None,0)
                state["callbacks"] += 1
            else:
                chunks.put_nowait(audio[pos:pos+800])
        if args.resample:
            loop.stop()
        state["sent"] = n

    def monitor():
        pids = state["pids"]
        while not stop.is_set():
            t = clock()-state["ready"]
            stats = dict(t=t, cpu=process_cpu_s(pids), queue=chunks.qsize(),
                         audio_s=engine.samples/RATE, diar=engine.diarizer.timeline.frontier)
            try:
                stats["resources"] = sample(pids)
            except Exception as exc:
                state["resource_errors"].append(repr(exc))
            state["samples"].append(stats)
            print("heartbeat", round(t), stats, flush=True)
            save(path.with_suffix(".progress"), dict(samples=state["samples"], errors=state["errors"],
                                                     peak=chunks.peak, drops=chunks.drops, commits=len(commits),
                                                     idle=state["idle_during_feed"],stale=len(state["stale"])))
            if stop.wait(max(.5, t+60-(clock()-state["ready"]))):
                break

    def ready():
        try:
            state["startup"] = clock()-start
            state["ready"] = clock()
            state["pids"] = [os.getpid(), engine.diarizer.process.pid]
            state["cpu_start"] = process_cpu_s(state["pids"])
            if capture:
                capture.chunks = chunks
                callback = capture._callback

                def counted(data, n, info, flags):
                    state["callbacks"] += 1
                    state["status_flags"] += int(bool(flags))
                    return callback(data, n, info, flags)
                capture._callback = counted
                capture.start()
            state["play"] = clock()
            background(feed)
            background(monitor)
        except Exception as exc:
            state["errors"].append(repr(exc))

    def words(c, p):
        now = clock()
        builder.add(c, p, now)
        for w in c:
            commits.append((w, now))
        pending[:] = p
        overlay.set_lines(builder.display_lines())

    def painted(lines):
        now = clock()
        runs = [getattr(line, "runs", ((str(line), None),)) for line in lines]
        if not state["frames"] or runs != state["frames"][-1][1]:
            state["frames"].append([now, runs])
        visible = " ".join(lines).split()
        for w in reversed(builder.meta[-32:] + builder.pending_meta):
            if w is None or w.text not in visible:
                continue
            visible.remove(w.text)
            rec = observed.setdefault((w.start, w.text.rstrip(".,!?…;:")), {})
            if "last" in rec and now-rec["last"] > 4 and now-w.end-state["play"] > 4:
                # Ignore quiet periods with no repaints. Require an intervening different frame.
                if any(rec["last"] < t < now for t,_ in state["frames"][-10:]):
                    state["stale"].append([w.start,now-state["play"]])
            rec["last"] = now
            rec.setdefault("visible", now)
            if w in pending:
                rec.setdefault("pending", now)
            else:
                rec.setdefault("confirmed", now)
            who = w.resolve()
            if who is not None:
                rec.setdefault("assigned", now)
            rec["speaker"] = who

    def tick():
        now = clock()
        if now-start > duration+40:
            state["errors"].append("playback deadline exceeded")
        if state["errors"]:
            app.quit()
            return
        if "play" not in state:
            return
        if builder.tick(now, 4.) or builder.has_speakers():
            overlay.set_lines(builder.display_lines())
        if overlay.lines and overlay._opacity >= .95 and len(state["screenshots"]) < 2:
            if not state["screenshots"] or len(overlay.lines) >= 2:
                png = path.with_suffix(f".{len(state['screenshots'])}.png")
                if overlay.grab().save(str(png)):
                    state["screenshots"].append(png.name)
        if now-state["play"] > duration+3:
            app.quit()

    overlay.after = painted
    bridge.words.connect(words, Qt.ConnectionType.QueuedConnection)
    bridge.ready.connect(ready, Qt.ConnectionType.QueuedConnection)
    recognizer = LiveRecognizer(engine, chunks, lambda c,p,_: bridge.words.emit(c,p), bridge.ready.emit,
                                state["errors"].append)
    timer = QTimer(interval=100, timeout=tick)
    overlay.show()
    timer.start()
    recognizer.start()
    try:
        app.exec()
    finally:
        timer.stop()
        stop.set()
        if capture:
            capture.stop()
        diar = engine.diarizer
        if diar:
            state["segments"].extend(diar.timeline.active)
            state["diar_final"] = diar.inbox.qsize()
            state["profiles_available"] = getattr(diar.timeline,"identities",None) is not None
            state["cpu"] = (process_cpu_s(state["pids"])-state["cpu_start"])/max(.001,clock()-state["ready"])
        t = clock()
        recognizer.stop()
        recognizer.join(6)
        for th in threads:
            th.join(3)
        overlay.close()
        state.update(shutdown=clock()-t, worker_exit=diar.process.exitcode if diar else None,
                     alive=recognizer.is_alive() or any(th.is_alive() for th in threads),
                     queue_peak=chunks.peak, drops=chunks.drops, input_s=chunks.samples/RATE,
                     queue_final=chunks.qsize(), engine_s=engine.samples/RATE)
    origin = state.get("play", start)
    offset = 0.
    if probe:
        offset, state["correlation"] = align_packets(probe, audio)
        samples = np.concatenate(probe)
        state["probe_rms_dbfs"] = float(20*np.log10(max(1e-10,np.sqrt(np.mean(samples**2)))))
        state["probe_peak"] = float(np.max(np.abs(samples)))
        if not commits and any(c["ref"] for c in cases):
            state["errors"].append("no committed speech in loopback replay")
    state["offset"] = offset
    for frame in state["frames"]:
        frame[0] -= origin
    state["words"], state["latency"] = [], []
    for w, t in commits:
        if not hasattr(w, "start"):
            state["errors"].append("untimed word")
            continue
        r = observed.get((w.start,w.text.rstrip(".,!?…;:")), {})
        state["words"].append([w.text,w.start-offset,w.end-offset,r.get("speaker"),t-origin,getattr(w,"verified",False)])
        state["latency"].append({k:round((v-origin-(w.end-offset))*1000, 2)
                                 for k,v in r.items() if k not in ("speaker","last")})
    state["segments"] = [[s,a-offset,b-offset] for s,a,b in state["segments"]]
    state["pending"] = builder.pending
    if not capture and abs(chunks.samples-round(duration*20)*800) > (1600 if args.resample else 0):
        state["errors"].append("incomplete replay")
    save(path,state)
    print(path, len(commits), state.get("correlation"), state["errors"], flush=True)
    if state["errors"] or state["alive"] or state["worker_exit"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=matrix(), default=BASE)
    parser.add_argument("--cases", nargs="+", default=["de_male_normal","de_female_short"])
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--out", default="paced")
    parser.add_argument("--wasapi", action="store_true")
    parser.add_argument("--resample", action="store_true", help="simulate 48 kHz stereo callback packets")
    run(parser.parse_args())
