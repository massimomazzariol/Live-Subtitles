
import unittest
from live_subtitles.diarization_live import Timeline, TimedWord, choose_speaker
from live_subtitles.speaker_captions import SpeakerCaptionBuilder


class SpeakerTest(unittest.TestCase):
    def test_vulkan_delayed_last_word_belongs_to_previous_turn(self):
        t = Timeline(asr_delay=.24)
        t.ingest(6, [(1, 1.7, 4.13), (0, 4.14, 4.89)], [])
        word = TimedWord("sollst.", 4.08, 4.32, t)
        self.assertEqual(word.resolve(), 1)
        self.assertEqual(TimedWord("Nein", 4.56, 4.72, t).resolve(), 0)
        self.assertEqual((word.start, word.end), (4.08, 4.32))
        t.ingest(7, [(2, 3.8, 4.12)], [])
        self.assertIsNone(word.resolve())

    def test_silent_commit_does_not_restart_expiry(self):
        t = Timeline()
        for rows in (False, True):
            b = SpeakerCaptionBuilder()
            b.configure(speaker_rows=rows)
            b.add([], [TimedWord("müssen", 3.6, 3.8, t)], 3.95)
            b.add([TimedWord("müssen.", 3.6, 3.9, t)], [], 5.57)
            self.assertEqual(b.display_lines(), ["müssen."])
            b.tick(8, 4)
            b.add([], [TimedWord("Nein", 7.7, 7.9, t)], 8.16)
            self.assertEqual(b.display_lines(), ["Nein"])

    def test_completed_fragment_gets_full_read_time(self):
        t = Timeline()
        b = SpeakerCaptionBuilder()
        b.add([], [TimedWord("müs", 0, .1, t)], 0)
        b.add([TimedWord("müssen", 0, .3, t)], [], 1.6)
        b.tick(4.5, 4)
        self.assertEqual(b.display_lines(), ["müssen"])

    def test_neutral_tail(self):
        t = Timeline()
        t.ingest(.5, [], [(0, 0, .5)])
        b = SpeakerCaptionBuilder()
        b.configure(speaker_rows=True)
        b.add([TimedWord("Ich", .1, .2, t)], [TimedWord("bin", .6, .7, t)], 1)
        self.assertEqual(b.display_lines()[0].runs, (("Ich", 0), ("bin", None)))
        t.ingest(1, [], [(0, 0, 1)])
        self.assertEqual(b.display_lines()[0].runs, (("Ich bin", 0),))

    def test_independent_rows(self):
        t = Timeline()
        t.ingest(9, [(0, 0, 1), (1, 1, 2), (0, 2, 3), (1, 3, 5), (0, 6, 8)], [])
        b = SpeakerCaptionBuilder()
        b.configure(speaker_rows=True, speaker_labels=True, speaker_names="Anna, Max", clear_after_s=2)
        for i, word in enumerate(["Ich", "Nein!", "warte"]):
            b.add([TimedWord(word, i+.1, i+.3, t)], [], i*.5)
        self.assertEqual(b.display_lines(), ["Anna: Ich warte", "Max: Nein!"])
        b.add([], [TimedWord("Jetzt", 3.2, 3.4, t)], 2.4)
        self.assertEqual(b.display_lines(), ["Anna: Ich warte", "Max: Jetzt"])
        b.tick(3.1, 2)
        self.assertEqual(b.display_lines(), ["Max: Jetzt"])
        b.add([TimedWord("Jetzt.", 3.2, 3.4, t), TimedWord("Neu", 6.1, 6.4, t)], [], 3.3)
        self.assertEqual(b.display_lines(), ["Anna: Neu", "Max: Jetzt."])
        b.tick(7, 2)
        self.assertEqual(b.display_lines(), [])

    def test_expired_pending_does_not_return(self):
        t = Timeline()
        b = SpeakerCaptionBuilder()
        w = TimedWord("alt", 0, .2, t)
        b.add([], [w], 0)
        b.tick(5, 4)
        b.add([w], [TimedWord("neu", 6, 6.2, t)], 6)
        self.assertEqual(b.display_lines(), ["neu"])

    def test_tail_and_ambiguity(self):
        s = [(0,.22,3.51),(1,4.15,7.98),(0,8.59,11.40),(1,11.89,14.96)]
        for a,b,k in [(3.60,3.76,0),(7.92,8.16,1),(11.44,11.68,0),(14.80,15.12,1)]:
            self.assertEqual(choose_speaker(a,b,s,16),k)
        self.assertIsNone(choose_speaker(3.60,3.76,s,3.8))
        self.assertIsNone(choose_speaker(3.60,3.76,s+[(1,3.65,4.0)],16))
        self.assertIsNone(choose_speaker(2,2.2,[(0,1,3),(1,1,3)],16))

    def test_recolor_and_new_line(self):
        t = Timeline()
        b = SpeakerCaptionBuilder(max_lines=3, max_chars=80, sentence_breaks=False)
        b.add([TimedWord('Hallo',.2,.4,t)], [TimedWord('Ja',1.2,1.4,t)], 1)
        self.assertEqual(b.display_lines(), ['Hallo Ja'])
        t.ingest(2,[(0,0,.8)],[(1,1,1.6)])
        lines = b.display_lines()
        self.assertEqual(lines,['Hallo','Ja'])
        self.assertEqual(lines[0].runs,(('Hallo',0),))
        self.assertEqual(lines[1].runs,(('Ja',1),))
        b.add([TimedWord('Ja',1.2,1.4,t)], [], 2)
        self.assertEqual(b.display_lines(),['Hallo','Ja'])
        b.clear()
        b.add(['plain'],[],3)
        self.assertEqual(b.display_lines(),['plain'])
        self.assertFalse(b.has_speakers())

    def test_trim_alignment(self):
        b = SpeakerCaptionBuilder(max_lines=3, max_chars=12)
        t = Timeline()
        for i in range(600):
            b.add([TimedWord('word',i,i+1,t)],[],i)
        self.assertEqual(len(b.meta),len(b.raw))

if __name__ == '__main__':
    unittest.main()
