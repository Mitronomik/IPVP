"""Artificial data with shared prefixes, a known fault and deliberate failures."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import time25 as h


def fake(s=1, n=4):
    shape = n, 12, 8
    fault = np.zeros(shape, int)
    fault[:, :, s:5] = np.repeat([0, 1, 2, 3, 1, 2], 2)[:, None]
    fault[:, :, 6:] = np.repeat([0, 1, 2, 3, 2, 1], 2)[:, None]
    old = (fault == 1).astype(int)
    cause = np.isin(fault, (1, 3)).astype(int)
    sensor = (fault > 0).astype(int)
    answer = np.stack((sensor, old, cause), axis=-1)
    verdict = np.zeros(shape+(12,), int)
    verdict[..., 0] = fault
    verdict[:, :, s, 0] = 0
    check = np.ones_like(verdict)
    return dict(seeds=np.array([[(251101 if s == 1 else 251201)+i % 4, i//4] for i in range(n)]),
                modes=np.array(h.MODES), alarm=np.zeros(shape+(2,)), sigma=np.zeros(shape+(3,)),
                sensor=sensor, cue=np.zeros(shape, int), cause=cause, old=old, fault=fault,
                answer=answer, verdict=verdict, check=check, route=np.zeros_like(verdict),
                loc=np.zeros(shape, int), action=np.zeros_like(verdict), J=np.zeros_like(verdict, float),
                pre=np.full(shape+(4,), .25), post=np.eye(4)[verdict[..., 0]])


class TestOnset(unittest.TestCase):
    def test_exact(self):
        z = h.metrics(fake(), 1)
        self.assertTrue(h.evaluate(z)["practical"])
        np.testing.assert_array_equal(z["memory_sensor"], 1.)
        np.testing.assert_array_equal(z["memory_physical"], 1.)
        np.testing.assert_array_equal(z["sensor_physical"], 1.)
        np.testing.assert_array_equal(z["same_onset"][0, :, 0], [False, False, True])
        np.testing.assert_array_equal(z["same_return"], False)

    def test_first_input_leak(self):
        d = fake()
        d["pre"][1, 6, 1, 0] += .1
        with self.assertRaises(AssertionError):
            h.metrics(d, 1)

    def test_return_leak(self):
        d = fake()
        d["check"][1, 10, 6, 0] = 2
        with self.assertRaises(AssertionError):
            h.metrics(d, 1)

    def test_answer_leak(self):
        d = fake()
        d["post"][1, 6, 1] = [.5, .5, 0, 0]
        with self.assertRaises(AssertionError):
            h.metrics(d, 1)

    def test_stay_does_not_count_as_switch(self):
        d = fake()
        d["verdict"][:, 8:, 6:] = d["verdict"][:, 2:6, 6:]
        z = h.metrics(d, 1)
        self.assertFalse(z["success"].any())
        self.assertFalse(h.evaluate(z)["practical"])

    def test_recovery_required(self):
        d = fake()
        d["verdict"][:, :, 5, 0] = 2
        z = h.metrics(d, 1)
        self.assertFalse(z["success"].any())
        self.assertTrue(h.evaluate(z)["primary"])

    def test_lost_pair(self):
        d = fake()
        d["post"][:, 6:8, 4] = d["post"][:, 4:6, 4]
        z = h.metrics(d, 1)
        self.assertFalse(h.evaluate(z)["primary"])
        self.assertEqual(h.evaluate(z)["tests"]["sensor_physical"]["p"], 1.)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            for s, panel in enumerate(h.PANELS, 1):
                np.savez_compressed(src / (panel + ".npz"), **fake(s, 128))
            with redirect_stdout(io.StringIO()):
                h.main(src, src / "out")
            self.assertTrue(json.loads((src / "out/summary.json").read_text())["passed"])


if __name__ == "__main__":
    unittest.main()
