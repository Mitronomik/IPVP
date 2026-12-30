import json
import unittest
import numpy as np
from agent18 import Search, Graph, expand, waves, Monitor, rng, make
from world18 import World, SEEDS, network
from measure18 import audit_row
from trial18 import record


class Tests(unittest.TestCase):
    def setUp(self):
        self.net = network(SEEDS[0])
        self.world = World(57, "mixed")

    def test_change_and_repair(self):
        x = rng(14, 318).uniform(-1, 1, (64, 4))
        w = np.vstack([np.zeros((4, 2)), np.eye(2), np.eye(2)])
        old = Graph((0, 1), w, (0, 0))
        for key, op in ((1, 5), (3, 6)):
            target = waves(x, (0,)) - waves(x, (key,))
            g, code, e = expand(x, target, [(12, old)], 16)
            self.assertEqual(code, op)
            self.assertEqual(g.keys, (0, key))
            self.assertLess(e, 1e-6)
            self.assertEqual(g.src, (12, 0))
            np.testing.assert_array_equal(old.block(1), np.eye(2))

    def test_prequential_and_delay(self):
        a = make("learn", self.net, 1)
        w = self.world
        for t, (x, y) in enumerate(zip(w.x, w.y)):
            a.step(x, y)
            if a.probe is not None and a.probe["n"] == 5:
                break
        self.assertIsNotNone(a.probe)
        self.assertEqual(a.monitor.updates, 0)
        b = Search.load(json.loads(json.dumps(a.state())), self.net)
        p = a.step(w.x[t + 1], w.y[t + 1])
        q = b.step(w.x[t + 1], w.y[t + 1] + 100)
        np.testing.assert_array_equal(p[0], q[0])
        self.assertEqual(a.monitor.updates, 1)

    def test_skipped_search_not_observed(self):
        for mode in ("narrow", "frozen"):
            a = make(mode, self.net, 3)
            for x, y in zip(self.world.x[:600], self.world.y[:600]):
                row = a.step(x, y)
                if mode == "narrow":
                    self.assertIsNone(row[-1])
            self.assertEqual(a.monitor.updates, 0)
            self.assertFalse(a.monitor.w.any())

    def test_restore(self):
        a = make("learn", self.net, 15)
        w = self.world
        for t in range(500):
            a.step(w.x[t], w.y[t])
        b = Search.load(json.loads(json.dumps(a.state())), self.net)
        for t in range(500, 850):
            p = a.step(w.x[t], w.y[t])
            q = b.step(w.x[t], w.y[t])
            np.testing.assert_array_equal(p[0], q[0])
            self.assertEqual(p[1], q[1])
            self.assertEqual(p[-1], q[-1])
        self.assertEqual(a.state(), b.state())

    def test_audit_no_effect(self):
        z = record(self.world, self.net, ("learn",))
        a = make("learn", self.net, 57)
        for x, y in zip(self.world.x, self.world.y):
            a.step(x, y)
        np.testing.assert_array_equal(
            a.monitor.w, z["monitor"][a.monitor.hidden.size :][: len(a.monitor.w)]
        )
        self.assertEqual(a.used, z["metrics"][0, 2])

    def test_threshold(self):
        z = np.zeros((4, 12))
        z[:, 10] = [1, 1, 1, 0]
        z[:, 3] = [1, 0, 1, 0]
        z[:, 7] = [0.02, 0.022, 0.019, 0.1]
        self.assertEqual(audit_row(z)[:5], [3, 2, 1, 1, 2])

    def test_memory(self):
        m = Monitor(23)
        z = m.project(np.ones(13))
        for _ in range(4):
            m.update(z, 0.15)
        self.assertGreater(m.w @ z, 0.1)
        with self.assertRaises(ValueError):
            Search("learn", self.net, 3, space=1)
