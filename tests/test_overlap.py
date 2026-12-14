import os
import time
import unittest
import wave
from unittest.mock import Mock

import numpy as np

from live_subtitles.selective_overlap import ROOT, SelectiveOverlap, simultaneous, novel, verify


class OverlapTest(unittest.TestCase):
    def test_gate(self):
        for segments in ([(0, 0, 4)], [(0, 0, 4), (0, 1, 4)],
                         [(0, 0, 2), (1, 1.8, 4)], [(0, 0, 4), (1, 1, 4), (2, 2, 3)]):
            self.assertIsNone(simultaneous(segments, 4, 0))
        pair = [(0, 0, 4), (1, 1, 4)]
        self.assertEqual(simultaneous(pair, 4, 0), (1, 3.75))
        self.assertIsNone(simultaneous(pair, 4, 3.75))

    def test_reconcile(self):
        from live_subtitles.diarization_live import Timeline, TimedWord
        from live_subtitles.speaker_captions import SpeakerCaptionBuilder
        a = [("Ich", 1, 1.2, 0), ("warte.", 1.3, 1.5, 0)]
        b = [("Nein", 1, 1.2, 1), ("stopp", 1.3, 1.5, 1)]
        primary = [("ich", 1.1), ("warte", 1.4)]
        t = Timeline()
        builder = SpeakerCaptionBuilder()
        builder.configure(speaker_rows=True)
        builder.add([TimedWord(w, x, x+.1, t) for w, x in primary], [], 2)
        self.assertEqual(novel([a, b], primary, 4, t), b)
        builder.add([TimedWord(w, x, y, t, speaker=k, verified=True) for w, x, y, k in b], [], 4)
        self.assertEqual([line.runs for line in builder.display_lines()],
                         [(("ich warte", 0),), (("Nein stopp", 1),)])
        self.assertEqual(novel([a, a], primary, 4), [])
        self.assertEqual(novel([a, b], primary + [("Nein!", 1)], 4), [])
        self.assertEqual(novel([a, b], primary, 6), [])
        self.assertEqual(novel([a, b], [], 4), [])

    def test_same_identity_rejected(self):
        memory = Mock()
        memory.profiles.match.return_value = (1, .9, .4)
        words = [dict(w="hi", start=.1, end=.5, conf=.9)] * 2
        self.assertFalse(verify(memory, np.ones((2, 64000)), [words, words], 0, 0, 2))

    def test_busy_and_failed(self):
        job = SelectiveOverlap()
        job.thread = Mock()
        job.started = time.monotonic()
        job.thread.is_alive.return_value = True
        self.assertIsNone(job.poll(None, [], 10))
        job.thread.is_alive.return_value = False
        job.result = RuntimeError()
        with self.assertRaises(RuntimeError):
            job.poll(None, [], 10)

    @unittest.skipUnless(__name__ == "__main__", "run python -m tests.test_overlap for local DirectML fixtures")
    def test_local_separator(self):
        import soxr
        from live_subtitles.speaker_identity import VoiceMemory, unit
        memory = VoiceMemory()
        for speaker in range(4):
            vectors = []
            for phrase in range(4):
                source = ROOT / f"benchmark-results/extreme/dry/s{speaker}-{phrase}-normal.wav"
                with wave.open(str(source)) as f:
                    pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32)/32768
                    vectors.append(memory.embed(soxr.resample(pcm, f.getframerate(), 16000)))
            memory.profiles.centroids.append(unit(np.mean(vectors, axis=0)))
        lab = ROOT.parent / "parakeet-vulkan-lab"
        os.environ["LIVE_SUBTITLES_VULKAN_DLL"] = str(lab / "source/build-vulkan/RelWithDebInfo/parakeet.dll")
        os.environ["LIVE_SUBTITLES_VULKAN_MODEL"] = str(lab / "models/nemotron-3.5-asr-streaming-0.6b-f16.gguf")
        job = SelectiveOverlap()
        self.addCleanup(job.close)
        job._load()
        if isinstance(job.result, Exception):
            raise job.result
        for pair in ("mm", "ff"):
            path = ROOT / f"benchmark-results/overlap/audio/holdout_{pair}_equal.wav"
            with wave.open(str(path)) as f:
                audio = np.frombuffer(f.readframes(64000), "<i2").astype(np.float32)/32768
            start = time.monotonic()
            job._run(audio)
            if isinstance(job.result, Exception):
                raise job.result
            tracks, rows = job.result
            duration = time.monotonic()-start
            matches = [memory.profiles.match(memory.embed(track[:32000])) for track in tracks]
            verified = verify(memory, tracks, rows, 0, 0, 2)
            print(pair, round(duration, 3), [len(r) for r in rows], matches, verified)
            self.assertEqual({m[0] for m in matches}, {0, 1} if pair == "mm" else {2, 3})
            self.assertEqual(len(verified), 2)
            self.assertTrue(all(w[0] for track in verified for w in track))
            self.assertEqual(tracks.shape, (2, 64000))
            self.assertTrue(all(rows))


if __name__ == "__main__":
    unittest.main()
