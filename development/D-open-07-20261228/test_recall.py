import unittest
import numpy as np
from streams import exam, rng, tape
from bank import Bank, rollout, scores


class Checks(unittest.TestCase):
    def test_world(self):
        for seed in range(32):
            x, y, noise, ends, laws = exam(seed)
            s = ends[-1]
            self.assertTrue(np.all(y[:4, :s] == y[0, :s]))
            np.testing.assert_equal(laws @ laws.T, 16 * np.eye(4))
            np.testing.assert_equal(y[:4, s:], laws[[0, 1, 3, 2]][:, x[s:]])

    def test_no_future(self):
        r = rng(14)
        x = r.integers(16, size=(4, 112))
        y = r.choice([-1, 1], (4, 112))
        w = r.normal(size=30)
        t = tape(x, y)
        y[:, 13:] *= -1
        u = tape(x, y)
        for a, b in zip(t[2:], u[2:]):
            np.testing.assert_equal(a[:14], b[:14])
        a = rollout(w, t, cut=np.full(4, 16))
        b = rollout(w, u, cut=np.full(4, 16))
        for i in (0, 1):
            np.testing.assert_equal(a[i][:, :14], b[i][:, :14])

    def test_equivalent(self):
        r = rng(1234)
        w = r.normal(size=(5, 30))
        x = r.normal(size=(15, 4, 4))
        np.testing.assert_allclose(
            scores(x, w),
            np.vstack([scores(xx, v) for xx, v in zip(np.split(x, 5), w)]),
            atol=1e-12,
        )

    def test_erase(self):
        m = Bank(2)
        m.active[:] = [1, 2]
        m.tables.fill(3)
        m.last.fill(1)
        m.erase_dormant(np.array([True, False]))
        np.testing.assert_equal(m.tables[:, :, 0], [[0, 3, 0, 0], [3, 3, 3, 3]])
        np.testing.assert_equal(m.last, [[-1, 1, -1, -1], [1, 1, 1, 1]])


class Scoring(unittest.TestCase):
    def test_identity(self):
        from metrics import same

        np.testing.assert_equal(
            same(np.array([[0, 1, 0, 4, 0, 0]]), np.array([0])), [[1, 0, 1, 0, 0, 0]]
        )

    def test_joint_assignment(self):
        from metrics import assignment

        laws = np.stack([exam(122)[-1]])
        valid = np.array([[True, True, True, False]])
        ids, good = assignment(laws[:, [2, 0, 1, 3]], valid, laws)
        np.testing.assert_equal(ids, [[1, 2, 0]])
        self.assertTrue(good.all())
        valid[:, 1] = False
        self.assertFalse(assignment(laws, valid, laws)[1].any())
