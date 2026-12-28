import unittest
import numpy as np
from worlds import generate, episodes, restore, STEPS, rng
from observer import training, ask, observations, controls, BITS


class Tests(unittest.TestCase):
    def test_paired(self):
        for shift in (True, False):
            (old, now, _, exam), probes, sig, (m, w, b) = generate(53, shift)
            self.assertTrue(np.all(sig == sig[0]))
            for model in (w, b):
                np.testing.assert_allclose(
                    m.forward(now[0])[0], model.forward(now[0])[0], atol=1e-14
                )
            np.testing.assert_equal(now[1][0], now[1][2])
            np.testing.assert_equal(now[1][3], now[1][5])
            self.assertFalse(np.allclose(old[1][3], old[1][5]))
            self.assertFalse(np.allclose(old[0][0], old[0][1]))
            np.testing.assert_allclose(
                probes[:, 3], np.tile(probes[0, 3], (6, 1)), atol=1e-14
            )

    def test_mask(self):
        r = rng(14)
        d = {
            "signal": r.random((36, 1)),
            "history": r.random((36, 2)),
            "probes": r.random((36, 4, 2)),
            "future": r.random((36, 5)),
        }
        state = training(d, 11)
        obs = observations(d)
        path = ask(state, obs)
        masks = path["masks"]
        self.assertTrue(np.all(BITS[masks].sum(-1) == [0, 1, 2]))
        other = obs.copy()
        other[:, 3:] = np.where(
            np.repeat(BITS[masks[:, -1]], 2, axis=1), other[:, 3:], np.nan
        )
        for k, v in ask(state, other).items():
            np.testing.assert_equal(v, path[k])
        alt = controls(state, obs, path)
        np.testing.assert_allclose(
            alt["pairs"][np.arange(len(obs)), masks[:, 2] - 5], path["posterior"][:, 2]
        )
        np.testing.assert_allclose(path["posterior"].sum(2), 1.0)

    def test_budget(self):
        cost = [STEPS[n] * n * (n + 6) * 3 * 48 for n in STEPS]
        self.assertLessEqual(max(cost), 145152)
        self.assertLess(max(cost) / min(cost), 1.01)

    def test_roundtrip(self):
        d = episodes([71])
        obs = observations(d)
        np.testing.assert_equal(obs[0::2, 3:], obs[1::2, 3:])
        _, y = generate(71, False)[0][3]
        x = generate(71, False)[0][3][0]
        for j in range(5):
            for i in range(12):
                n = i % 2 + 1
                m = restore(d[f"weights{n}_{j}"][i // 2], n + int(j >= 3))
                self.assertAlmostEqual(
                    m.loss((x[i // 2, :, None], y[i // 2, :, None])),
                    d["exam"][i, j],
                    places=12,
                )


if __name__ == "__main__":
    unittest.main()
