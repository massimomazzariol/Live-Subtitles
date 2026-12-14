import unittest

import numpy as np

from unittest.mock import patch
from bench.acceptance import fixture, matrix
from bench.acceptance_metrics import cp_errors, der, distance, final_outcome
from bench.acceptance_report import BASE, WET, healthy, playback_stage, resources, rank, table
from bench.desktop_amd import align_packets, correlate


class AcceptanceTests(unittest.TestCase):
    def test_audio_recheck_requires_two_aligned_runs_on_same_material(self):
        state = dict(worker_exit=0,alive=False,errors=[],commits=5,drops=0,status_flags=0,
                     queue_final=0,diar_final=0,idle_during_feed=0,correlation=.98,
                     rendered=5,screenshots=["frame.png"],fixtures=["abc"])
        runs = {BASE:state}
        groups = {"audio-on":runs}
        self.assertEqual(playback_stage(groups),"wasapi")
        for change in (dict(correlation=.12),dict(fixtures=["other"]),dict(drops=1)):
            runs[WET] = dict(state,**change)
            self.assertEqual(playback_stage(groups),"wasapi")
        runs[WET] = state
        self.assertEqual(playback_stage(groups),"audio-on")

    def test_silent_worker_exit_is_not_a_playback_pass(self):
        state = dict(worker_exit=0,alive=False,errors=[],commits=0,drops=0,status_flags=0,
                     queue_final=0,diar_final=0,idle_during_feed=0)
        self.assertFalse(healthy(state))
        self.assertTrue(healthy(dict(state,commits=1)))
        self.assertFalse(healthy(dict(state,commits=1,drops=1)))

    def test_mute_blocks_playback(self):
        from bench.campaign import main
        with patch("sys.argv",["campaign","desktop"]), patch("bench.campaign.invoke") as run, \
                patch("bench.endpoint.output_level",return_value=dict(muted=True,percent=60)), \
                patch("bench.campaign.save"), patch("builtins.print"):
            with self.assertRaisesRegex(SystemExit,"BLOCKED"):
                main()
            run.assert_not_called()

    def test_final_edit(self):
        for expected, heard in (("deleted","a"),("substituted","ac"),("extra_tail","abc"),
                                ("matched","ab"),("deleted","")):
            self.assertEqual(final_outcome("ab",heard,distance("ab",heard)),expected)

    def test_report(self):
        rows = [dict(resources=[[1,2**20,0,i*2**20],[2,2**20,0,0]]) for i in range(11)]
        self.assertEqual(resources(rows)["gpu"],dict(n=11,peak=10,delta=5))
        self.assertEqual(resources(rows)["rss"]["peak"],2)
        self.assertIn("&lt;test&gt;",table("one",[["<test>"]]))
        data = dict(wer=5,der=2,cpwer=6,strict=7)
        self.assertEqual(rank(dict(screen={"a":data,"b":data},wasapi={"b":data})),["b","a"])

    def test_matrix(self):
        self.assertEqual(len(set(matrix())), 48)
        self.assertIn("auto-3-raw-slot", matrix())
        self.assertIn("de-0-wet-overlap", matrix())

    def test_overlap_fixture_when_available(self):
        from bench.acceptance import DATA
        if not (DATA/"overlap/audio/manifest.json").exists():
            self.skipTest("local overlap fixture unavailable")
        for name,n in (("mm_equal",2),("ff_equal",2),("single",1)):
            audio,ref = fixture("duet_holdout_"+name)
            self.assertEqual(len(audio),64000)
            self.assertEqual(len(ref),n)
            self.assertTrue(all(0 <= r["start"] < r["end"] <= 4 for r in ref))

    def test_permutation_and_overlap(self):
        ref = [dict(speaker=0, start=0, end=2, text="Hallo"),
               dict(speaker=1, start=1, end=2, text="Nein")]
        self.assertEqual(der(ref, [(2,0,2),(3,1,2)],2), (0,210))
        self.assertEqual(der(ref, [],2), (210,210))
        self.assertEqual(cp_errors(ref, [("Nein!",1,2,2),("Hallo",0,2,3)]),0)
        self.assertEqual(cp_errors(ref, [("Hallo",0,2,None)]),1)
        self.assertEqual(cp_errors(ref, [("Hallo",0,2,None)], strict=True),3)
        self.assertEqual(distance(["für","sie"], ["fur","sie"]),1)

    def test_playback_alignment(self):
        signal = np.random.default_rng(42).standard_normal(3200)
        lag, score = correlate(np.pad(signal*.1,(800,100)),signal)
        self.assertAlmostEqual(lag,.05)
        self.assertAlmostEqual(score,1.)
        # A partial leveler frame cannot move the next loopback packet.
        packets = np.split(np.pad(signal,(800,100)),[979,1958,2448,3427])
        lag, score = align_packets(packets,signal)
        self.assertAlmostEqual(lag,.05)
        self.assertAlmostEqual(score,1.)

    def test_language_splice_keeps_time_and_identity(self):
        de = [dict(start=i, end=i+1, speaker=i%2) for i in range(3)]
        en = [dict(start=0, end=1, speaker=0)]
        with patch("bench.acceptance.fixture", side_effect=[(np.zeros(48000),de),(np.ones(16000),en)]):
            audio, turns = fixture("human_switch")
        self.assertEqual(len(audio),80000)
        self.assertEqual([(t["start"],t["speaker"]) for t in turns], [(0,0),(1,1),(2.5,2),(4,0)])
