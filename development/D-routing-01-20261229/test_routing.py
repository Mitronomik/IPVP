"""Smoke and checks on non-exam seeds."""
import unittest
from unittest.mock import patch
import numpy as np
from routing import Window, restore, deploy
from trial_route import library, life, stream, TRAIN, stack
from analysis import describe
from run20 import code


class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = 470001
        cls.a = stack([life(cls.s, 0)])

    def test_sizes_and_separation(self):
        z = self.a
        self.assertEqual(len(set(z['seeds'][0])), 3)
        for seed, words in zip(z['seeds'][0], z['books'][0]):
            self.assertListEqual(words.tolist(), library(int(seed)))
            self.assertEqual(24, len(set(words)))
        self.assertEqual(z['feedback'].shape, (1, 120, 3))
        self.assertTrue(np.all(np.diff(np.sort(z['ids'],axis=-1),axis=-1)>0))
        self.assertTrue(np.array_equal(z['ids'][0,:,2,1], z['ids'][0,:,1,1]))
        self.assertTrue(np.all(z['ids'][:,:,:,0] == z['ids'][:,:,:1,0]))

    def test_restore_and_cost(self):
        z = self.a
        words = z['books'][0, 2].tolist()
        net, gate = restore(z, 0)
        counts = []
        method = Window.scores

        def inspect(w, choices):
            counts.append(len(choices))
            return method(w, choices)

        with patch.object(Window, 'scores', inspect):
            for ix, (_, _, x, y, target) in enumerate(stream(int(z['seeds'][0,2]), words)):
                if ix < TRAIN:
                    continue
                t = ix - TRAIN
                g, route, cost = deploy(words, x[:48], y[:48], net, gate)
                self.assertEqual(route, z['chosen'][0,t,0])
                self.assertEqual(cost, z['cost'][0,t,route])
                np.testing.assert_array_equal(code(g.keys,words), z['active'][0,t,route])
                self.assertAlmostEqual(np.mean((g.predict(x[64:])-target)**2),
                                       z['mse'][0,t,route], places=12)
        self.assertListEqual(counts, [61]*72)

    def test_criteria(self):
        v = describe(self.s, self.a)
        self.assertEqual(sum(v['cases']['pair']['gate']['routes']), 24)
        self.assertEqual(v['passed'], all(v['checks'].values()))
        self.assertEqual(v['cases']['all']['gate']['routes'],
                         v['cases']['all']['frequency']['routes'])
        self.assertLessEqual(v['cases']['pair']['oracle']['mse'],
                             v['cases']['pair']['gate']['mse'])


if __name__ == '__main__':
    unittest.main()
