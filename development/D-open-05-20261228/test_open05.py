import unittest
import numpy as np
from sources import test_set as make_data, unpack, rng
from doubt import memory, row, path, ACTIONS, INDEX


class Test(unittest.TestCase):
    def test_equal_frequency(self):
        d = make_data(11, "E")
        h, t, c, y = unpack(d, "E")
        m, p = memory(h, t)
        family = np.repeat(d["family"], 32, axis=0)
        np.testing.assert_allclose(m[family >= 0], 1 / 6)
        np.testing.assert_allclose(m[family < 0], 0.5)
        self.assertTrue((p[:, 0][family == 0] == 0).all())
        self.assertTrue((c[family == 0] == np.repeat(c[:, 0], 3)).all())
        np.testing.assert_equal(
            np.take_along_axis(d["family"], d["twin"], axis=1) == 0,
            np.column_stack([np.ones(64, bool), d["family"][:, 1:] > 0]),
        )

    def test_impossible(self):
        d = make_data(51, "U")
        h, t, c, y = unpack(d, "U")
        for a in (h, t, c):
            np.testing.assert_equal(a[::2], a[1::2])
        np.testing.assert_equal(y[::2], 1 - y[1::2])

    def test_no_future(self):
        d = make_data(91, "D")
        h, t, c, y = unpack(d, "D")
        d["truth"][:, 60:] ^= 1
        d["reports"][:, 61:] ^= 1
        hh, tt, cc, yy = unpack(d, "D")
        ix = np.arange(len(t)) % 49 <= 12
        for a, b in [(h, hh), (t, tt), (c, cc)]:
            np.testing.assert_equal(a[ix], b[ix])
        self.assertFalse(np.all(y == yy))

    def test_no_peeking(self):
        r = rng(14)
        h, t, c, y = unpack(make_data(10, "T"), "T")
        mem = memory(h, t)
        s = {}
        for key, d, k in [("p_", 16, 2), ("v_", 15, 1), ("w_", 15, 1)]:
            for a, x in dict(
                a=r.normal(size=(d, 4)),
                b=np.zeros(4),
                c=r.normal(size=(4, k)),
                e=np.zeros(k),
                mean=np.zeros(d),
                std=np.ones(d),
            ).items():
                s[key + a] = x
        original = path(s, mem, c)
        new = c.copy()
        idx = np.arange(len(y))
        new[idx, original["b"]] ^= 1
        changed = path(s, mem, new)
        for k in ("a", "b", "g", "h", "count"):
            np.testing.assert_equal(original[k], changed[k])
        for k in (1, 2, 3, 4, 5):
            np.testing.assert_equal(
                row(mem, c, 0, k, True), row(mem, 1 - c, 0, k, True)
            )
        self.assertTrue(np.all(original["a"] != original["b"]))
        for j, (a, b) in enumerate(ACTIONS):
            self.assertEqual(j, INDEX[a, b])


if __name__ == "__main__":
    unittest.main()
