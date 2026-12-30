import unittest
from unittest.mock import patch
import life02 as L
from life02 import np


class Checks(unittest.TestCase):
    def test_gate(self):
        for history, ok in [
            ([], False),
            ([True, True], False),
            ([True, False, True], True),
            ([False, False, True], False),
        ]:
            self.assertEqual(L.permitted("v02", history, 15), ok)
        self.assertFalse(L.permitted("delay", [True] * 3, 12))
        self.assertTrue(L.permitted("delay", [], 13))
        self.assertTrue(L.permitted("open", [], 1))

    def test_archives(self):
        p = ([1, 0.94], [1, 0.99], [[1, 1.08], [1, 0.9]], 0)
        self.assertFalse(L.accepted(*p, False))
        self.assertTrue(L.accepted(*p, True))
        self.assertFalse(L.accepted([1, 0.96], [1, 0.99], [], 0, False))
        self.assertFalse(L.accepted([1, 0.90], [1, 1], [], 0, True))

    def test_hidden(self):
        a = L.simulate(100, 0, 6)
        zeros = (np.zeros((16, 10, 4)), np.zeros((16, 10, 2)))
        with patch.object(L.life, "exam", return_value=zeros), patch.object(
            L, "novel", return_value=zeros
        ):
            b = L.simulate(100, 0, 6)
        for key in ["weights", "widths"]:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["journal"], b["journal"]))

    def test_same_prefix_and_accounting(self):
        import json

        a = L.simulate(999, 1, 6)
        doc = json.loads(a["journal"].tobytes())
        for e in doc["events"][:3]:
            self.assertEqual(e["mse"][4], e["mse"][6])
            self.assertEqual(e["events"]["v02"]["probabilities"][0], 0.0)
        self.assertEqual(doc["events"][-1]["history"], [1, 3, 4, 5])
        self.assertLessEqual(max(max(e["mac"]) for e in doc["events"]), L.CAP)


if __name__ == "__main__":
    unittest.main()
