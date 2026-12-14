import unittest
from unittest.mock import Mock

import numpy as np

from live_subtitles.diarization_live import Timeline, TimedWord
from live_subtitles.speaker_identity import Profiles, VoiceMemory, unit


class MemoryTest(unittest.TestCase):
    def test_return_and_unknown(self):
        p = Profiles()
        a, b = np.eye(2)
        self.assertIsNone(p.observe(0, a, 2))
        self.assertEqual(p.observe(0, a, 4), 0)
        self.assertIsNone(p.observe(0, b, 40))
        self.assertEqual(p.observe(0, b, 42), 1)
        self.assertEqual(p.observe(3, a, 120), 0)
        self.assertIsNone(p.observe(3, unit(a + b), 125))
        np.testing.assert_array_equal(p.centroids, np.eye(2))
        self.assertIsNone(unit([np.nan]))
        self.assertIsNone(unit([0.]))

    def test_no_enrollment_during_overlap(self):
        m = VoiceMemory.__new__(VoiceMemory)
        m.closed, m.cursor, m.audio = [], {}, np.empty(0)
        m.profiles = Profiles()
        m.embed = Mock(return_value=np.ones(1))
        m.feed(np.ones(48000), 3, [], [(0, 0, 3), (1, .2, 2)])
        m.embed.assert_not_called()
        self.assertEqual(m.feed(np.ones(32000), 5, [], [(0, 0, 5)]), [(0, 0, None)])

    def test_turn_scoped_correction(self):
        t = Timeline()
        w = TimedWord("ja", .1, .3, t)
        t.ingest(.5, [], [(0, 0, .5)])
        self.assertEqual(w.resolve(), 0)
        t.ingest(.6, [], [(1, 0, .6)])
        self.assertEqual(w.resolve(), 1)
        t.ingest(1, [], [(1, 0, 1)], [])
        self.assertIsNone(w.resolve())
        t.ingest(2, [(1, 0, 1)], [(1, 1.5, 2)], [(1, 0, 4)])
        self.assertEqual(w.resolve(), 4)
        self.assertIsNone(t.resolve(1.6, 1.8))
        t.ingest(70, [], [], [])
        self.assertEqual(w.resolve(), 4)
