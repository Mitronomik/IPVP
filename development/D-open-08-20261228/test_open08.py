import unittest
import numpy as np
from world08 import panel, observations, S, FITS, pretrained, rng
from reader08 import play, probe
from trial08 import forecasts
from bank import rollout
from streams import tape
from score08 import slot


class Checks(unittest.TestCase):
    def test_world(self):
        z = panel(range(100, 136))
        self.assertTrue(np.all((z["rules"][:, 0] != z["laws"][:, 0]).sum(1) == 3))
        for i, held in enumerate(z["held"]):
            self.assertFalse(np.isin(z["x"][i, 4:, S : S + 32], held).any())
            self.assertTrue((z["laws"][i, 0, held] != z["laws"][i, 1, held]).all())
            self.assertEqual(len(np.unique(z["feat"][i, held], axis=0)), 4)
            for j in (4, 5, 6):
                self.assertEqual(
                    (z["rules"][i, j, held] == z["laws"][i, 0, held]).sum(), 2
                )
        for shift in (0, 1):
            y = observations(z, shift)
            self.assertTrue(np.all(y[:, :, :S] == y[:, :1, :S]))
            self.assertTrue(np.all(z["x"][:, 4:] == z["x"][:, 4:5]))

    def test_no_future_or_probe_write(self):
        z = panel(range(9, 12))
        x = z["x"][:, 0, :80]
        y = observations(z, 0)[:, 0, :80]
        w = pretrained(FITS[0])
        a, t, c = play(w, x, y, z["feat"], [31, 45, 60])
        b, _, _ = play(w, x, y, z["feat"])
        np.testing.assert_equal(a, b)
        y[:, 45:] *= -1
        b, u, d = play(w, x, y, z["feat"], [45])
        np.testing.assert_equal(a[:, :46], b[:, :46])
        for i in (0, 1):
            np.testing.assert_equal(t[45][i], u[45][i])
        for v, q in zip(probe(c[45], z["feat"]), probe(d[45], z["feat"])):
            np.testing.assert_equal(v, q)

    def test_base_and_delay(self):
        z = panel(range(10, 14))
        x = z["x"][:, 0, :128]
        y = observations(z, 0)[:, 0, :128]
        w = pretrained(FITS[1])
        a, tr, cache = play(w, x, y, z["feat"], [80])
        actions, pred, snap, _ = rollout(w, tape(x, y), cut=np.full(len(x), 32))
        np.testing.assert_equal(a, actions)
        np.testing.assert_equal(cache[80][0], snap)
        np.testing.assert_equal(
            np.sign(np.stack([v[:, 4] for _, v, _ in tr], 1)), np.sign(pred)
        )

    def test_block_and_slots(self):
        r = rng(112)
        s = dict(
            mu=0.0,
            sd=1.0,
            a=r.normal(size=(20, 32)),
            b=np.zeros(32),
            c=r.normal(size=32),
        )
        f = r.normal(size=(4, 16, 7, 20))
        v = r.normal(size=(4, 16, 7))
        signs, p = forecasts(s, f, v)
        np.testing.assert_allclose(p.sum(-1), 1)
        v[:, :, :4] *= -1
        f[:, :, :4] *= -1
        np.testing.assert_equal(signs[-1], forecasts(s, f, v)[0][-1])
        np.testing.assert_equal(slot(p, np.arange(4)), p[np.arange(4), :, np.arange(4)])
