import unittest
import numpy as np
from scope09 import FITS, base, panel, stream, archive, local, live, observed_delta
from gate09 import Evidence
from score09 import rank_auc


class TestScope(unittest.TestCase):
    def setUp(self):
        self.z = panel(range(100, 109))
        self.domain = np.zeros(9, int)
        _, self.y = stream(self.z, self.domain)

    def test_twin(self):
        z = self.z
        _, glitch = stream(z, self.domain + 2)
        _, back = stream(z, self.domain + 1)
        for i, s in enumerate(z["s"]):
            self.assertEqual(z["held"][i].sum(), 8)
            self.assertEqual((z["held"][i] & z["change"][i]).sum(), 4)
            self.assertFalse(z["held"][i, z["x"][i, s : s + 48]].any())
            np.testing.assert_equal(self.y[i, : s + 8], glitch[i, : s + 8])
            np.testing.assert_equal(self.y[i, : s + 24], back[i, : s + 24])

    def test_exclusive(self):
        x = np.zeros((1, 140), int)
        old = archive(x, np.arange(140)[None, :] + 1)
        self.assertEqual(old[0, 79, 0], 0)
        self.assertEqual(old[0, 80, 0], 1)
        self.assertEqual(old[0, 100, 0], 21)
        x[0, 1:] = 1
        new = local(x, np.ones_like(x))
        self.assertEqual(new[0, 0, 0], 0)
        self.assertEqual(new[0, 24, 0], 0.68)
        self.assertEqual(new[0, 25, 0], 0)

    def test_future_and_control(self):
        z = self.z
        i = np.arange(9)
        t = z["s"] + 8
        o = np.argmax(z["held"], axis=1)
        y = self.y.copy()
        model = base(FITS[0])
        x = z["x"]
        current, refs, _ = live(model, x, y, z["attr"], z["s"])
        before = Evidence(x, y, z["attr"], current).features(i, t, o)
        y[np.arange(x.shape[1]) >= t[:, None]] *= -1
        alt, probes, _ = live(model, x, y, z["attr"], z["s"])
        after = Evidence(x, y, z["attr"], alt).features(i, t, o)
        np.testing.assert_equal(refs[1], probes[1])
        np.testing.assert_allclose(current[i, t], refs[1, i, x[i, t]], atol=1e-14)
        for a, b in zip(before, after):
            np.testing.assert_equal(a, b)
        blank = Evidence(x, self.y, np.zeros_like(z["attr"]), current).features(i, t, o)
        np.testing.assert_equal(before[0][:, :16], blank[0][:, :16])
        self.assertTrue(
            np.all(
                Evidence(x, self.y, z["attr"], current).recent[i, z["s"] + 24, o] == 0
            )
        )

    def test_auc(self):
        d = observed_delta(
            np.array([[1, -1, 1]]), np.zeros((1, 3)), np.array([[1, 1, 1]])
        )
        h = np.ones_like(d, bool)
        self.assertEqual(rank_auc(d, d, h)[0], 1)
        self.assertEqual(rank_auc(d, -d, h)[0], 0)
        self.assertEqual(rank_auc(d, d * 0, h)[0], 0.5)
        self.assertTrue(np.isnan(rank_auc(np.abs(d), d, h)[0]))
