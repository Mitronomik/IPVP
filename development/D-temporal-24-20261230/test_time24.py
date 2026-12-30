"""Synthetic tests only. No Life-H24 inputs."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import time24 as h


def artificial(n=4):
    shape = n, 12, 48
    def zeros(k=(), typ=int):
        return np.zeros(shape+k, typ)
    d = dict(bounds=np.tile([12, 33], (n, 1)),
             seeds=np.stack((241101+np.arange(n) % 4, np.arange(n)), 1),
             cause=zeros(), cue=zeros(), alarm=zeros((2,), float), diag=zeros((2,)),
             route=zeros((12,)), J=zeros((12,), float), action=zeros((12,)),
             pred=zeros((3,), float)+.8, pred_change=zeros((), float)+.25,
             modes=np.array(h.MODES), loss=zeros((9,), float))
    d["route"][:] = np.where(h.PAID, h.OLD, 1)[None, :, :, None]
    d["cue"][..., 0] = -1
    d["cause"][:, 6:8, 12:33] = 1
    d["cue"][:, 6:8, 13:34] = 1
    d["diag"][:, 6:8, 12:33] = 1
    d["loss"][:, 6:8, 12:33, 0] = .02
    d["loss"][:, :2, 12:33, 1] = .04
    d["action"][:, 6:8, 12:33] = 1
    d["diag"][:, 2:4, 12:33] = 2
    d["cue"][:, 4:6, 12:33] = 2
    d["pred"][:, 4:6, 12:33, 0] = .4
    for i in [2, 3]:
        d["pred"][:, i, 13:33, i-1] = .35
        d["route"][:, i, 15:33:3] = 3-(i % 2)
    d["route"][:, 4:6, 12:33][d["route"][:, 4:6, 12:33] == 1] = 0
    return d


class TestClock(unittest.TestCase):
    def test_selective(self):
        d = artificial()
        z = h.metrics(d)
        np.testing.assert_allclose(z["sensor_localization"], .2)
        np.testing.assert_allclose(z["memory_localization"], .4)
        np.testing.assert_allclose(z["physical_exchange"], .03)
        np.testing.assert_array_equal(z["first"][0], [-1, -1, 13, 13, 12, 12, 13, 13, -1, -1, -1, -1])
        self.assertTrue(h.evaluate(z)["practical"])

    def test_same_history(self):
        d = artificial()
        d["pred_change"][0, 3, 12] += .1
        with self.assertRaises(AssertionError):
            h.first_available(d)

    def test_unpurchased_message(self):
        d = artificial()
        d["diag"][0, 8, 12, 1] = 2
        self.assertEqual(h.first_available(d)[0, 8], -1)
        d["diag"][0, 8, 18, 0] = 1
        self.assertEqual(h.first_available(d)[0, 8], 19)

    def test_time_and_streak(self):
        d = artificial()
        z = h.metrics(d)
        t = h.reaction_times(d, z)
        self.assertEqual(t["memory_boundary_twice"][0, 0], 14)
        self.assertEqual(t["swap_available_once"][0, 0], 15)
        self.assertEqual(t["swap_boundary_twice"][0, 0], 18)
        self.assertEqual(t["reset_boundary_twice"][0, 1], 36)
        self.assertEqual(t["physical_boundary_once"][0, 0], 12)
        self.assertEqual(t["physical_available_once"][0, 0], 13)
        d["route"][:, 2, 18:33:3] = 2
        self.assertEqual(h.reaction_times(d, z)["swap_available_twice"][0, 0], -1)

    def test_inertia_fails(self):
        d = artificial()
        d["route"][:, 2, 39:48:3] = 3
        row = h.evaluate(h.metrics(d))
        self.assertTrue(row["primary"])
        self.assertFalse(row["practical"])
        self.assertFalse(row["checks"]["sensor_upper"]["passed"])

    def test_flat_zero(self):
        stats = h.paired(np.zeros(4), np.arange(4))
        self.assertEqual(stats["p"], 1.)
        self.assertEqual(stats["low"], 0.)

    def test_perfect_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            d = artificial(n=128)
            for panel in h.PANELS:
                np.savez_compressed(src / (panel + ".npz"), **d)
                d["seeds"][:, 0] += 100
            with redirect_stdout(io.StringIO()):
                h.main(src, src / "out")
            self.assertTrue(json.loads((src / "out/summary.json").read_text())["passed"])


if __name__ == "__main__":
    unittest.main()
