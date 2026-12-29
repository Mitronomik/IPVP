"""Use only off-protocol seeds for development and unit tests."""
import io
import unittest
import numpy as np
from acquire import select, inspect_window, restore, TOL
from run_acquire import life, check_sources, library, world
from routing import deploy
from run20 import stack
from score_acquire import choices, take


class AcquisitionTest(unittest.TestCase):
    def test_select(self):
        for d in [np.zeros(120),np.full(120,TOL)]:
            a,u = select(d,5003)
            np.testing.assert_array_equal(a,u)
        a,u = select(np.arange(120),5003)
        np.testing.assert_array_equal(a,np.arange(90,120))
        self.assertEqual(len(set(u)),30)
        with self.assertRaises(ValueError):
            select(np.zeros(119),5003)

    def test_off_protocol(self):
        check_sources()
        z = stack([life(521013,0)])
        self.assertEqual(z['pool_feedback'].shape,(1,4,2,30,3))
        self.assertEqual(z['mse'].shape,(1,3,72,3))
        np.testing.assert_array_equal(z['scores'].argmin(-1),z['choice'])
        np.testing.assert_array_equal(np.sort(z['choice'][...,0],axis=2),
                                      np.sort(z['frequency'],axis=2))
        np.testing.assert_array_equal(take(z['mse'],choices(z)['oracle']),
                                      z['mse'].min(-1))
        seed = int(z['seeds'][0,5])
        book = library(seed)
        _,_,x,y,target = world(seed,book,True)[0][0]
        for j,k in ((0,0),(1,2)):
            ranker, gate = restore(z,0,j)
            g, route, c = deploy(book,x[:48],y[:48],ranker,gate)
            self.assertEqual(route,z['choice'][0,0,0,k])
            self.assertEqual(c,z['cost'][0,0,0,route])
            self.assertEqual(np.mean((g.predict(x[64:])-target)**2),z['mse'][0,0,0,route])
            with self.assertRaises(ValueError):
                inspect_window(book,ranker,x[:64],y[:64])
        f=io.BytesIO()
        np.savez_compressed(f,**z)
        print('single trajectory bytes',f.tell())


if __name__=='__main__':
    unittest.main()
