import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import life


class Pilot(unittest.TestCase):
    def test_growth(self):
        r = np.random.default_rng(42)
        before = life.d0.RNN.new(9, r)
        after = before.grow(3, r, cap=12)
        x, _ = life.d0.world(r, 4, 1)
        np.testing.assert_allclose(before.forward(x)[0], after.forward(x)[0], atol=1e-12)
        with self.assertRaises(ValueError):
            after.grow(1, r, cap=12)
        state = life.initial(1, 1)["population"][0]
        self.assertEqual(life.propose(after, state, r)[3][0], 0.)

    def test_gates(self):
        self.assertTrue(life.passes([1, .95], [1, .99], [1, 1.04]))
        self.assertFalse(life.passes([1, .95], [1, 1.01], [1, 1]))
        self.assertFalse(life.passes([1, .95], [1, .99], [1, 1.06]))
        self.assertFalse(life.passes([1, .999], [1, .8], None))

    def test_resume(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            a = life.initial(1, 2)
            for _ in range(5):
                life.advance(a)
            self.assertEqual(a["memory"], [1, 3, 4, 5])
            p = life.save(folder, a)
            with self.assertRaises(FileExistsError):
                life.save(folder, a)
            b = life.read(p)
            life.advance(a)
            life.advance(b)
            self.assertEqual(life.encode(a), life.encode(b))
            p.write_bytes(p.read_bytes()[:50])
            with self.assertRaises((OSError, EOFError)):
                life.read(p)

    def test_exam_not_inherited(self):
        a = life.initial(11, 2)
        b = copy.deepcopy(a)
        for _ in range(3):
            life.advance(a)
            with patch.object(life, "exam", return_value=life.observed(55, 1, 1)):
                life.advance(b)
            self.assertEqual(a["population"], b["population"])
            for left, right in zip(a["events"], b["events"]):
                self.assertNotEqual(left.pop("mse"), right.pop("mse"))
                self.assertEqual(left, right)

    def test_no_growth_when_rejected(self):
        s = life.initial(10, 1)
        parent = life.d0.RNN.from_serial(s["population"][0]["models"]["life"])
        child = parent.grow(3, np.random.default_rng(1))
        child.c += 100
        with patch.object(life, "propose", return_value=(0, child, .06, [1.,0.,0.])):
            life.advance(s)
        self.assertFalse(s["events"][0]["accepted"])
        self.assertEqual(len(s["population"][0]["models"]["life"]["b"]), 3)


if __name__ == "__main__":
    unittest.main()
