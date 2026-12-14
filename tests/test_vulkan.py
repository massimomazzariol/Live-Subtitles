import os
import queue
import unittest
from unittest.mock import Mock, patch

import numpy as np

from live_subtitles.diarization_live import Diarizer, Timeline
from live_subtitles.live import LiveRecognizer
from live_subtitles.parakeet_engine import ParakeetVulkanEngine

WORD = dict(w="Ja", start=.08, end=.16)
OPEN = dict(words=[], pending=["Ja"], pending_meta=dict(words=[WORD]))


class VulkanTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, LIVE_SUBTITLES_VULKAN_PENDING="1")
        env.start()
        self.addCleanup(env.stop)
        self.e = e = ParakeetVulkanEngine()
        e.native = Mock()
        e.native.feed.return_value = OPEN
        e.native.finalize.return_value = dict(words=[WORD], eou=True)
        e._start_stream()

    def test_silent_pcm_and_reset(self):
        e = self.e
        e.diarizer = Mock(failed=False, timeline=Timeline())
        first = e.process(np.ones(3200, np.float32))
        self.assertEqual(str(first[0][1][0]), "Ja")
        final = e.process(np.zeros(25600, np.float32))
        self.assertEqual([str(w) for c, _, _ in final for w in c], ["Ja"])
        self.assertEqual(final[-1][1], [])
        self.assertEqual(e.phrase, 1)
        next_word = e.process(np.ones(1280, np.float32))[0][1][0]
        self.assertAlmostEqual(next_word.start, 1.88)

    def test_idle_drains_short_frame(self):
        self.e.process(np.ones(12, np.float32))
        events = [event for _ in range(12) for event in self.e.process(None)]
        self.assertEqual(events, [([], ["Ja"], 0), (["Ja"], [], 0)])
        self.e.native.finalize.assert_called_once()

    def test_eou_echo_and_real_repeat(self):
        update = self.e._updates
        self.assertEqual(update(OPEN), [([], ["Ja"], 0)])
        self.assertEqual(update(dict(OPEN, eou=True, events=[dict(type="eou", t=.24)])),
                         [(["Ja"], [], 0)])
        self.assertEqual(update(OPEN), [])
        self.assertEqual(update(dict(words=[dict(WORD, w="Ja."), dict(WORD, start=.5, end=.6)])),
                         [(["Ja"], [], 1)])

    def test_language_switch(self):
        self.assertEqual(self.e._updates(dict(words=[dict(WORD, w="<de>Hallo"), dict(WORD, w="<ru>Привет")])),
                         [(["Hallo", "Привет"], [], 0)])

    def test_worker_backpressure_and_failure(self):
        d = Diarizer.__new__(Diarizer)
        d.timeline = Timeline()
        d.inbox, d.outbox = queue.Queue(1), queue.Queue()
        d.process = Mock()
        d.calls = 0
        for reason in ("full", "error"):
            d.failed = False
            if reason == "error":
                d.outbox.put(("error", "failed"))
            with self.assertLogs("live_subtitles.diarization_live", level="WARNING"):
                d.submit(np.zeros(20))
                d.submit(np.zeros(20))
            self.assertTrue(d.failed)
            self.assertFalse(d.timeline.enabled)

    def test_shutdown(self):
        engine = Mock()
        r = LiveRecognizer(engine, queue.Queue(), Mock())
        r.stop()
        r.start()
        r.join(2)
        self.assertFalse(r.is_alive())
        engine.close.assert_called_once()

    def test_imports(self):
        import live_subtitles.app, live_subtitles.settings_window, live_subtitles.transcribe
        import live_subtitles.unified, bench.run
