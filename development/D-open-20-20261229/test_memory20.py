import json
import unittest
import numpy as np
from memory20 import Memory
from agent20 import Ranker, rng
from world20 import stream
from itertools import islice


class MemoryCheck(unittest.TestCase):
    def test_api(self):
        a = Memory.saved()
        _, _, x, y, target = next(islice(stream(1510501, a.words), 121, 122))
        before = a.state()
        g, chosen = a.select(x[:48], y[:48])
        self.assertEqual(chosen, ["CSC", "QMC", "CMC"])
        self.assertAlmostEqual(
            float(np.mean((g.predict(x[64:]) - target) ** 2)), 0.0007306435203823341
        )
        with self.assertRaises(RuntimeError):
            a.state()
        a.finish()
        self.assertEqual(before, a.state())
        a.select(x[:48], y[:48])
        a.finish(x[48:64], y[48:64])
        self.assertNotEqual(before, a.state())
        b = Memory.load(json.loads(json.dumps(a.state())))
        self.assertEqual(a.state(), b.state())

    def test_limits(self):
        r = rng(54)
        x, y = r.normal(size=(48, 4)), r.normal(size=(48, 2))
        for words in ([], ["CS"], ["CS", "MM"]):
            a = Memory(words, Ranker(34))
            _, chosen = a.select(x, y)
            self.assertEqual(len(chosen), len(words))
            a.finish()
        with self.assertRaises(ValueError):
            Memory(["M?"], Ranker(1))
