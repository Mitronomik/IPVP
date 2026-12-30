import tempfile
from pathlib import Path
from unittest import TestCase
import numpy as np
import route14 as r


def artificial():
    x = np.zeros((128,18))
    y = np.full(128,-.0005)
    return x,y


class Decision(TestCase):
    def test_hash_chain(self):
        net = r.earlier()
        self.assertEqual(net['training_seeds'].shape,(336,9))

    def test_fit_strict_boundary(self):
        x,y = artificial()
        y[:5] = [0,.001,-1.e-10,-.001,-.002]
        net = r.learn(x,y)
        self.assertEqual(net['positives'].tolist(),[1,125])

    def test_fee_and_restart(self):
        x,y = artificial()
        net = r.learn(x,y)
        item = x[0]
        self.assertEqual((r.probability(net,item)>.5).tolist(),[False,True])
        self.assertLess(r.probability(net,item,.001).item(),.5)
        self.assertGreater(r.probability(net,item,0.).item(),.5)
        self.assertEqual(r.probability(net,item,.001),r.probability(net,item,.001))

    def test_no_order_input(self):
        x,y = artificial()
        net = r.learn(x,y)
        a = r.probability(net,x[0],np.array([.001,0.,.001]))
        b = r.probability(net,x[0],np.array([0.,.001,.001]))
        np.testing.assert_array_equal(a,b[[1,0,2]])

    def test_hidden_shape(self):
        x,y = artificial()
        model = r.learn(x,y)
        self.assertEqual(model['hidden'].size+model['coef'].size-1,960)
        for k,m in r.learn(x,y).items():
            np.testing.assert_array_equal(m,model[k])

    def test_empty_training(self):
        with self.assertRaises(ValueError):
            r.learn(np.empty((0,18)),np.empty(0))

    def test_disabled_offer(self):
        item=r.encode(None,None,None,None,None,2,2,False,0)
        self.assertFalse(item.any())

    def test_unavailable_offer_shapes(self):
        for x,y in [(np.zeros((47,4)),np.zeros((48,2))),(np.zeros((48,4)),np.zeros((49,2)))]:
            with self.assertRaises(ValueError):
                r.deploy(None,x,y,None,None,None,.001)

    def test_price_input_validation(self):
        with self.assertRaises(ValueError):
            r.deploy(None,np.ones((48,4)),np.ones((48,2)),None,None,None,np.nan)

    def test_independent_fee_effect(self):
        x,y = artificial()
        x[:,9]=200000
        net = r.learn(x,y)
        self.assertFalse(net['positives'].any())


class Cases(TestCase):
    def test_none_and_ties(self):
        cases = r.report_cases(np.array([False,True,True,True]),np.array([-.1,0,.001,-1e-10]),np.zeros((4,2),bool))
        self.assertEqual(cases['stop']['n'],2)
        self.assertEqual(cases['hold']['n'],0)
        self.assertEqual(cases['resume']['n'],0)

    def test_joint_success(self):
        actions = np.array([[True,True],[False,False],[False,True],[True,False]])
        out = r.report_cases(np.ones(4,bool),np.full(4,.0005),actions)
        self.assertEqual(out['resume'],dict(n=4,success=1,second=2))
        self.assertEqual(out['stop']['success'],2)

    def test_still_bad(self):
        actions = np.array([[True,True],[False,False],[False,True],[True,False]])
        out = r.report_cases(np.ones(4,bool),np.full(4,-.01),actions)
        self.assertEqual(out['hold'],dict(n=4,success=1,second=2))

    def test_zero_denominator(self):
        report = r.reporter(3)
        empty = np.zeros((3,96),bool)
        row = report(empty,empty)
        self.assertEqual(row['mean'],0.)
        self.assertEqual(row['wins'],0)

    def test_ratio_weighting(self):
        report = r.reporter(3)
        num = np.zeros((3,96),bool)
        num[1,:] = True
        den = num.copy()
        den[:,0] = True
        row = report(num,den)
        self.assertAlmostEqual(row['mean'],96/98)
        self.assertEqual(row['wins'],1)

    def test_permutation_preserves_status_and_price(self):
        b = np.zeros((1,1,6),int)
        z = dict(base=b,candidate=b+1,kind=b+1,decision=np.zeros((1,1,6,6,2),int),
                 mse=np.zeros((1,1,6,3)),cost=np.zeros((1,1,6,3)))
        z['decision'][0,0,0,0,1] = 1
        z['decision'][0,0,2,0,0] = 1
        z['cost'][0,0,3,1] = 1
        z['kind'][0,0,4] = 0
        z['candidate'][0,0,5] = 2
        z['mse'][0,0,0,0]=1.
        z['mse'][0,0,1,1]=1.
        gain,details = r.shuffle(z)
        self.assertEqual(details,dict(members=2,groups=1,different=1,effective=1))
        np.testing.assert_array_equal(gain.ravel(),[.25,.25,0,0,0,0])
        z['mse'][...]=.5
        gain,details = r.shuffle(z)
        self.assertEqual(gain.sum(),0.)

    def test_replay_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as loc:
            p = Path(loc)/'batch.npz'
            x = dict(a=np.ones(3))
            r.save(p,x,False)
            r.save(p,x,True)
            with self.assertRaises(AssertionError):
                r.save(p,dict(a=np.zeros(3)),True)
            with self.assertRaises(FileExistsError):
                r.save(p,x,False)
