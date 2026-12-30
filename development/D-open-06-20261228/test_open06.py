import unittest
import numpy as np
from agent import adjust, Memory, pack, unpack, top, read, periodic, votes
from panels import exam, stack, rng


class Check(unittest.TestCase):
    def test_pairing(self):
        a, y, roles, s = exam(900)
        self.assertTrue(np.all(a[:, : 48 + s] == a[0, : 48 + s]))
        self.assertTrue(np.all(a[:, 128 + s :] == a[0, 128 + s :]))
        self.assertTrue(np.all((a[0, :48] != y[:48, None]).sum(0) == 8))
        self.assertFalse((roles[0, s + 48] & roles[1, s + 48]).any())
        self.assertEqual((roles[0, s + 48] & roles[2, s + 48]).sum(), 1)
        self.assertTrue(np.all(roles[0] <= roles[3]))
        self.assertTrue(np.all((a[0] != a[3])[:, 1:] <= (roles[0] != roles[3])))

    def test_access(self):
        panels, _, _, _ = stack(exam(i) for i in range(3))
        m = Memory(panels[:, 0, :48])
        before = m.local.copy()
        q = np.array([[0, 1], [1, 2], [3, 2]])
        now = panels[:, 0, 48].copy()
        d = read(now, q)
        now[:, 5] ^= 1
        np.testing.assert_equal(read(now, q), d)
        m.update(q, d)
        np.testing.assert_equal(before[:, 4], m.local[:, 4])
        np.testing.assert_equal(m.local[np.arange(3)[:, None], q, -1], d)
        np.testing.assert_equal(unpack(pack(q)), q)
        self.assertTrue(np.all(m.age[:, 4] == 1))

    def test_gradient_and_vote(self):
        h = rng(5).normal(size=(2, 5, 49))
        p = np.full((2, 5), 0.5)
        q = top(p)
        w = np.zeros((2, 49))
        d = np.ones((2, 2))
        u = adjust(w, h, p, q, d)
        h[:, 2:] += 100
        np.testing.assert_equal(u, adjust(w, h, p, q, d))
        self.assertTrue((periodic(q, np.zeros_like(p, int))[:, 1] != q[:, 0]).all())
        panel = np.array([[[0, 1, 1, 0, 0, 0]], [[1, 0, 0, 1, 1, 1]]])
        np.testing.assert_equal(votes(panel, q[:, None]), [[1], [0]])
