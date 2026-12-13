
import unittest
from live_subtitles.diarization_live import Timeline, TimedWord, choose_speaker
from live_subtitles.speaker_captions import SpeakerCaptionBuilder


class SpeakerTest(unittest.TestCase):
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
