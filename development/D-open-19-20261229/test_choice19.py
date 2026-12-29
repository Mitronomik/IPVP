"""Reconstruct choices from selected outcomes alone, independent of all test targets."""

import unittest
from pathlib import Path
import numpy as np
from choice19 import SEEDS, TRAIN, COUNT, Choice, report
from isolate19 import report as exploratory


class TestArchive(unittest.TestCase):
    def test_blind_replay(self):
        for s in SEEDS:
            with np.load(f"choice/choice{s}.npz") as f:
                features, fee, action, gain, probe, weights, inv, kind = [
                    f[k]
                    for k in (
                        "features",
                        "fee",
                        "action",
                        "gain",
                        "probe",
                        "weights",
                        "inv",
                        "kind",
                    )
                ]
            for i in range(10):
                for price in (0.005, 0.06):
                    np.testing.assert_array_equal(
                        np.bincount(kind[i, TRAIN:][fee[i, TRAIN:] == price]), [5] * 4
                    )
                for j in range(2):
                    a = Choice(s + 1700 + i, bool(j))
                    for t, u in enumerate(features[i]):
                        picked = a.choose(
                            u if not j else np.zeros_like(u), fee[i, t], probe[i, t]
                        )
                        self.assertEqual(picked, action[i, t, j])
                        if t < TRAIN:
                            a.feedback(gain[i, t, picked])
                        np.testing.assert_array_equal(a.w, weights[i, t, j])
                    np.testing.assert_array_equal(a.inv, inv[i, j])

    def test_results(self):
        self.assertEqual(report(), Path("choice/summary.json").read_text())
        self.assertEqual(exploratory(), Path("choice/exploratory.json").read_text())
        self.assertEqual(COUNT.tolist(), [0, 3, 6, 3, 6, 3, 6])
