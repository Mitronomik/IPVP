"""Negative controls for independent chronology and censoring checks."""
from contextlib import redirect_stdout
from io import StringIO
import unittest
import numpy as np
from test_time23 import calc,fixture
import audit23
import visibility23


class Audit(unittest.TestCase):
    def test_artificial_ledger(self):
        data = fixture()
        data['route'][:,[0,7],12,0] = 2
        data['route'][:,6,14,0] = 3
        data['route'][:,9,22,0] = 4
        data['J'] += .0006*(data['route']>=2)
        calc.validate(data,'test')
        r,z = calc.analyze(data)
        with redirect_stdout(StringIO()):
            audit23.evaluate(data,z,r)

    def test_saturated_errors(self):
        data = fixture(1)
        # Different raw MSE at 21, both clipped. Only on the following tick
        # can the clipped inputs differ.
        data['loss'][0,9,22:,0] = .05
        z = calc.hidden_feedback(data)
        self.assertEqual(z['feedback'][0,0],21)
        with redirect_stdout(StringIO()):
            t = visibility23.input_timing(data,z)
        self.assertEqual(t[0,0],22)

    def test_illegal_early_purchase(self):
        data = fixture(1)
        data['route'][0,9,22,0] = 2
        data['diag'][0,9] = -1
        z = calc.hidden_feedback(data)
        with self.assertRaises(AssertionError):
            visibility23.input_timing(data,z)

    def test_carry_price(self):
        data = fixture(1)
        data['J'][0,7,12,0] += .00025
        with self.assertRaises(AssertionError):
            audit23.replay(data)

    def test_stable_suffix(self):
        d = fixture(1)
        d['action'][0,0,17:30,1] = 7
        d['action'][0,0,24,1] = 8
        d['J'][0,0,:,1] = .3
        z = audit23.retention(d,d['action'],d['J'])
        self.assertEqual(z['first_stable'][0,1],13)
        self.assertEqual(z['first_hit'][0,1],5)
        self.assertTrue(z['flags'][0,1,6])
        for k,r in calc.physical(d).items():
            audit23.check(r,z[k])


if __name__=='__main__':
    unittest.main()
