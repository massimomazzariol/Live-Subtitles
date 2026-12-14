import unittest

import numpy as np

from bench.acceptance import matrix
from bench.acceptance_metrics import cp_errors, der, distance
from bench.desktop_amd import correlate


class AcceptanceTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(set(matrix())), 48)
        self.assertIn("auto-3-raw-slot", matrix())
        self.assertIn("de-0-wet-overlap", matrix())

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

