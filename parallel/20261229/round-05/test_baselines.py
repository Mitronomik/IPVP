"""Checks on the information boundary and exact, shared tie breakers."""
import unittest
import numpy as np
from baselines import LastTwelve, both


class Baselines(unittest.TestCase):
    def test_window(self):
        memory = LastTwelve(5)
        rng = np.random.default_rng(6254)
        logs = [[] for _ in range(5)]
        for t in range(96):
            tie = rng.integers(2, size=5)
            want = []
            for i, log in enumerate(logs):
                score = []
                for address in range(2):
                    y = [s for a, s in log[-12:] if a == address]
                    score.append((1+sum(y))/(2+len(y)))
                want.append(tie[i] if score[0] == score[1] else np.argmax(score))
            np.testing.assert_array_equal(memory.choose(tie), want)
            action = rng.integers(-1, 2, size=5)
            bit = rng.integers(2, size=5)
            memory.record(action, bit)
            for i in np.flatnonzero(action >= 0):
                logs[i].append((action[i], bit[i]))

    def setUp(self):
        rng = np.random.default_rng(901)
        self.seed = 850500
        self.buy = rng.random((48, 192)) < .55
        self.addr = rng.integers(0, 2, size=self.buy.shape)
        self.data = rng.integers(0, 4, size=(4, 48, 192))
        self.base = both(self.seed, self.buy, self.addr, *self.data)

    def test_no_future_or_instant_feedback(self):
        self.data[:, :, 80:] = (self.data[:, :, 80:]+np.arange(4)[:, None, None]) % 4
        self.addr[:, 80:] ^= 1
        changed = both(self.seed, self.buy, self.addr, *self.data)
        np.testing.assert_array_equal(changed[:, :, :81], self.base[:, :, :81])
        self.assertTrue((changed[:, :, 81:] != self.base[:, :, 81:]).any())

    def test_hidden_sensor_and_irrelevant_fields(self):
        for j in (0, 1):
            I, C, L, truth = self.data.copy()
            chosen = self.base[j]
            I[chosen != self.addr] = (I[chosen != self.addr]+1) % 4
            C[chosen == self.addr] = (C[chosen == self.addr]+1) % 4
            if j:
                truth[:] = 0
            else:
                L[:] = 0
            new = both(self.seed, self.buy, self.addr, I, C, L, truth)
            np.testing.assert_array_equal(new[j], chosen)
            np.testing.assert_array_equal(chosen >= 0, self.buy)

    def test_ties(self):
        z = np.zeros_like(self.addr)
        first = both(self.seed, self.buy, self.addr, z, z, z, z)
        tie = np.random.default_rng([self.seed, 5105]).integers(2, size=(48, 192), dtype=np.int8)
        rows = np.arange(48)
        steps = self.buy.argmax(1)
        for arm in first:
            np.testing.assert_array_equal(arm[rows, steps], tie[rows, steps])


if __name__ == '__main__':
    unittest.main()
