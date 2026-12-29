import unittest
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from address21 import Router, episode
from chart21 import chart
from details21 import diagnostics


class AddressChecks(unittest.TestCase):
    def test_blind(self):
        a, b = [Router() for _ in range(5)], [Router() for _ in range(5)]
        words = ["CS", "MC", "QQ", "MSC", "QM", "SC"]
        p = episode(1, 1, words, a, np.arange(6), True)[0]
        q = episode(1, 1, words, b, np.roll(np.arange(6), 1), True)[0]
        np.testing.assert_array_equal(p[:, [2, 3, 6]], q[:, [2, 3, 6]])
        self.assertTrue((p[:, 2] != p[:, 3]).all())
        self.assertFalse(np.array_equal(a[0].w, b[0].w))

    def test_frozen(self):
        a = [Router() for _ in range(5)]
        a.append(a[0])
        words = ["CS", "MC", "QQ", "MSC", "QM", "SC"]
        for t in range(5):
            episode(1, t, words, a, np.roll(np.arange(6), 1), False)
        for v in a:
            np.testing.assert_array_equal(v.w, 0.6 * np.eye(6))

    def test_results(self):
        self.assertEqual(diagnostics(), Path("diagnostics.json").read_text())
        self.assertEqual(chart(), Path("effects.svg").read_text())
        ElementTree.parse("effects.svg")
