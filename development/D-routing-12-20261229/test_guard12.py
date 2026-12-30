"""Regression tests for the reporting guard, separate from the training runs."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import finalize12 as fix
import route12 as r


class Guard(TestCase):
    def test_allowed_difference_only_on_copy(self):
        top = np.nextafter(.1, np.inf)
        z = dict(b0=np.array([top]),d0=np.array([.1]),b=np.array([.1]))
        with patch.object(fix,'original') as check:
            fix.validate(z, r.HALF)
            copy, table = check.call_args.args
            self.assertIs(table,r.HALF)
            self.assertEqual(copy['b0'][0],.1)
            self.assertEqual(z['b0'][0],top)
            self.assertIs(copy['b'],z['b'])

    def test_larger_or_invalid_difference_rejected(self):
        for value in (np.nextafter(np.nextafter(.1,np.inf),np.inf),-1.e-50,np.nan,np.inf):
            for name in ('b0','d0'):
                z = dict(b0=np.array([.1]),d0=np.array([.1]))
                z[name][0] = value
                with self.assertRaises(ValueError):
                    fix.validate(z,r.HALF)

    def test_technical_trajectory_predictions_strict(self):
        z = r.v.stack([r.compact(r.life(89100001,0,r.HALF))])
        valid = z['base']!=z['candidate']
        self.assertTrue(valid.any())
        for key in ('d','b'):
            altered = dict(z)
            altered[key] = z[key].copy()
            altered[key][valid] = np.nextafter(.1,np.inf)
            with self.assertRaises(AssertionError):
                fix.validate(altered,r.HALF)
        for key in ('d0','b0'):
            altered = dict(z)
            altered[key] = z[key].copy()
            altered[key][valid] = np.nextafter(.1,np.inf)
            with self.assertRaises(AssertionError):
                r.validate(altered,r.HALF)
            fix.validate(altered,r.HALF)
            np.testing.assert_array_equal(altered[key][valid],np.nextafter(.1,np.inf))
