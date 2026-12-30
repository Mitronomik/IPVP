from itertools import combinations
from unittest import TestCase
import numpy as np
import route6 as r


class Replication(TestCase):
    def test_match_exact(self):
        cost = np.array([[[[2, 5, 6], [3, 6, 8], [5, 8, 8], [4, 7, 9], [1, 4, 6]]]])
        mse = np.array([[[[1.,3.,1.],[6.,1.,1.],[5.,4.,1.],[5.,3.,1.],[0.,1.,2.]]]])
        kind = np.array([[[1,1,1,1,2]]])
        base = np.zeros_like(kind)
        candidate = np.ones_like(kind)
        sel = np.array([[[1,0,1,0,1]]])
        fraction, best, _ = r.match(kind, cost, mse, base, candidate, sel)
        choices = []
        for pair in combinations(range(4), 2):
            idx = np.array([int(i in pair) for i in range(4)]+[1]).reshape(kind.shape)
            self.assertEqual(r.take(cost,idx).sum(), r.take(cost,sel).sum())
            choices.append(r.take(mse,idx))
        np.testing.assert_array_equal(np.mean(choices, axis=0),
                                      fraction*mse[...,1]+(1-fraction)*mse[...,0])
        self.assertEqual(min(x.sum() for x in choices), r.take(mse,best.astype(int)).sum())

    def test_strict_cutoff(self):
        q = dict(ci95=[0.,.1],wins=3)
        self.assertFalse(r.passes(q))
        self.assertFalse(r.passes(dict(ci95=[.001,.1],wins=1)))
        self.assertTrue(r.passes(dict(ci95=[.001,.1],wins=2)))

    def test_stratified(self):
        gain = np.repeat(np.array([-1., 3., 4.]), 3)
        result = r.reporter(9)(gain[:,None])
        self.assertEqual(result['ci95'],[2.,2.])
        self.assertEqual(result['wins'],2)

    def test_frozen_policy(self):
        r.verify_sources()
        output = [r.prior.life(seed, 0) for seed in (161901,163901,165901)]
        z = r.v.stack([r.compact(sample) for sample in output])
        np.testing.assert_array_equal(z['decision'][0,...,0],output[0]['decision'][...,7])
        self.assertEqual(len(r.aggregate(z)['panels']), 3)
        ranker, model = r.prior.restore(z, 0)
        del model.table
        seed = int(z['seeds'][0, 5])
        book = r.v.library(seed)
        rows, _ = r.v.world(seed, book, True)
        for t, (_, _, x, y, target) in enumerate(rows):
            self.assertRaises(ValueError, r.deploy, book, x, y, ranker, model, .003)
            pick, alt, graph, price = r.deploy(book, x[:48], y[:48], ranker, model, .003)
            self.assertEqual(pick, z['decision'][0,0,t,1,0])
            self.assertEqual(alt, z['candidate'][0,0,t,1])
            self.assertEqual(price, z['cost'][0,0,t,pick])
            self.assertEqual(np.mean((graph.predict(x[64:])-target)**2), z['mse'][0,0,t,pick])
