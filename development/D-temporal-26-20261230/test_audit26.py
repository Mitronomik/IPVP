"""Cross-check audit and descriptive tables on artificial trajectories only."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

import audit26 as audit
import export26 as export
import time26 as h
from test_time26 import fake


def artificial(s, n=4):
    d = fake(s, n)
    shape = n, 12, 8
    q = d["check"]
    q[..., 1] = (d["cue"] != d["sensor"])*2
    q[..., 2] = 0
    q[..., 3] = 2
    q[..., 5] = 2-np.arange(8) % 2
    d["action"].fill(0)
    d["J"].fill(.0012)
    d.update(scores=np.broadcast_to([1., 0., 2.], shape+(3,)),
             fork_J=np.full(shape+(3,), .0012),
             fork_post=np.repeat(d["post"][..., None, :], 3, axis=3),
             fork_verdict=np.repeat(d["verdict"][..., 0, None], 3, axis=3))
    d.update(base=np.zeros(shape, int), other=np.ones(shape, int),
             loss=np.zeros(shape+(9,)), target=np.zeros(shape, int))
    return d


class TestAudit(unittest.TestCase):
    def test_numeric(self):
        for s in (1, 2):
            d = artificial(s)
            z = audit.rebuild(d, s)
            audit.compare(z, h.metrics(d, s))
            audit.compare(dict(h.evaluate(z), input_sha256="trial"), audit.decide(z, "trial"))
            z["stages"][0, 0, 0, 3, 0] = False
            with self.assertRaises(AssertionError):
                audit.compare(z, h.metrics(d, s))

    def test_replay_corruption(self):
        d = artificial(1)
        audit.replay(d, 1)
        d["J"][1, 3, 5, 0] += .00001
        with self.assertRaises(AssertionError):
            audit.replay(d, 1)
        d["J"][1, 3, 5, 0] = .0012
        d["action"][0, 11, 6, 1] = 1
        with self.assertRaises(AssertionError):
            audit.replay(d, 1)

    def test_noisy_values(self):
        rng = np.random.default_rng(413)
        x = dict(seeds=fake(1, 128)["seeds"])
        for j in range(7):
            x[str(j)] = rng.normal(j/25, 1, 128)
        names = [str(j) for j in range(7)]
        a, b = audit.tests(x, names)
        u, v = h.family(x, names, x["seeds"][:, 0])
        audit.compare(u, a)
        self.assertEqual(b, v)

    def test_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            for s, panel in enumerate(h.PANELS, 1):
                np.savez_compressed(src / (panel + ".npz"), **artificial(s, 128))
            with redirect_stdout(io.StringIO()):
                h.main(src, src / "out")
                audit.audit(src, src / "out")
                export.main(src, src / "out", src / "tables")
            def table(name):
                with open(src / "tables" / (name + ".csv")) as f:
                    return list(csv.DictReader(f))
            self.assertEqual(len(table("tests")), 18)
            self.assertEqual(len(table("decisions")), 2*12*8*14)
            events = table("transitions")
            self.assertEqual(len(events), 104)
            self.assertTrue(all(int(e["whole"]) == 128 for e in events if e["policy"] == "full"))
            self.assertTrue(all(int(e["whole"]) == 0 for e in events if e["policy"] != "full"))


if __name__ == "__main__":
    unittest.main()
