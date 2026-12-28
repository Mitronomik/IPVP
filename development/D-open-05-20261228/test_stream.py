import unittest
import numpy as np
from stream import Ledger, environments
from sources import test_set as panel, unpack
from doubt import memory


class Checks(unittest.TestCase):
    def test_selective(self):
        d = environments()
        x, y = d["switch"], d["truth"]
        a = np.full(64, 1)
        b = a + 1
        left = Ledger(x[:, :48], y[:, :48])
        right = Ledger(x[:, :48], y[:, :48])
        alt = x[:, 48].copy()
        alt[:, 3:] ^= 1
        left.update(alt, None, a, b, "no_endpoint")
        right.update(x[:, 48], None, a, b, "no_endpoint")
        for v, w in zip(left.memory(), right.memory()):
            np.testing.assert_equal(v, w)
        np.testing.assert_equal(left.memory()[0], memory(x[:, :48], y[:, :48])[0])
        self.assertTrue(np.all(x[:, :96] == d["stable"][:, :96]))
        self.assertTrue(np.all(x[:, 168:] == d["stable"][:, 168:]))

    def test_full_update(self):
        d = panel(71, "D")
        h, t, c, _ = unpack(d, "D")
        ledger = Ledger(h[::49], t[::49])
        for j in range(49):
            for v, w in zip(ledger.memory(), memory(h[j::49], t[j::49])):
                np.testing.assert_equal(v, w)
            ledger.update(c[j::49], d["truth"][:, 48 + j], 1, 2, "full")


if __name__ == "__main__":
    unittest.main()
