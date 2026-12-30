"""Boundary and tamper tests without running any fresh experimental series."""
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import depth23 as d
import audit23 as audit

ROOT = Path(__file__).parent/'results'


class Policies(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2,4,3))
        self.small = np.zeros((4,2))
        self.valid = np.ones(4,bool)

    def choose(self,m='full',t=0,threshold=0.):
        return d.choose(m,t,self.x,self.small,self.valid,threshold)

    def test_keep_without_gain(self):
        self.assertEqual(self.choose(),0)

    def test_fee_paid_once(self):
        self.x[0,2] = .0001
        self.assertEqual(self.choose(),2)
        self.assertEqual(self.choose('frozen'),0)
        self.assertEqual(self.choose(t=4),0)

    def test_last_not_using_future(self):
        self.x[0,1] = [.01,-100,-100]
        self.x[0,2] = [0.,100,100]
        self.assertEqual(self.choose(t=5),1)

    def test_growth_disabled(self):
        self.x[0,2] = 1.
        self.assertEqual(self.choose('nogrow'),0)
        self.valid[2] = False
        self.assertEqual(self.choose(),0)

    def test_checkpoint_disabled(self):
        self.x[0,3] = 1.
        self.assertEqual(self.choose('norollback'),0)
        self.assertEqual(self.choose('blocked',t=3),0)
        self.assertEqual(self.choose('challenge',t=3),3)
        self.valid[3] = False
        self.assertEqual(self.choose(),0)

    def test_forced_change(self):
        self.assertEqual([self.choose('challenge',i) for i in range(3)],[1,1,2])
        self.assertEqual([self.choose('blocked',i) for i in range(3)],[1,1,2])

    @patch.object(d,"B",audit,create=True)
    def test_threshold_ignores_forecast(self):
        self.small[1] = -.005
        self.x[0,2] = 100
        self.assertEqual(self.choose('threshold'),1)
        self.assertEqual(self.choose('threshold',threshold=.01),0)

    def test_protected_then_spent(self):
        a,b,c = object(),object(),object()
        child = d.advance(a,-1,None,[a,None,b],2,2)
        self.assertEqual(child,(b,2,(a,-1)))
        newer = d.advance(*child,[b,c],1,3)
        self.assertEqual(newer,(c,3,(a,-1)))
        self.assertEqual(d.advance(*newer,[],0,4),newer)
        self.assertEqual(d.advance(*newer,[],3,5),(a,-1,None))

    def test_growth_replaces(self):
        child = d.advance(1,0,(0,-1),[1,None,2],2,1)
        self.assertEqual(child,(2,1,(1,0)))

    def test_empty_checkpoint(self):
        with self.assertRaises(ValueError):
            d.advance(object(),0,None,[],3,1)

    def test_fixed_controls(self):
        self.x[0,2] = 100
        self.assertEqual(self.choose('K'),0)
        self.assertEqual(self.choose('F'),1)

    def test_damage_eligibility(self):
        data = {str(i):np.ones(128) for i in range(8)}
        for n,eligible in [(0,False),(23,False),(24,True)]:
            v = np.full(128,np.nan)
            v.reshape(4,32).T.flat[:n] = 1.
            row = d.family(dict(data,damage=v))['damage']
            self.assertEqual(row['eligible'],eligible)
            self.assertEqual(row['passed'],eligible)


class Tampering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = audit.panel(ROOT,233101)
        cls.models = audit.read(ROOT/'models.npz')

    def check(self,key,at,action=False):
        trial = self.base.copy()
        changed = trial[key] = trial[key].copy()
        changed[at] += 1
        with self.assertRaises(AssertionError):
            if action:
                audit.replay_actions(trial,self.models)
            else:
                audit.common(trial)

    def test_changed_parent(self):
        self.check('weights',(0,0,0,0,0))

    def test_changed_descendant(self):
        self.check('after',(0,0,0,0,0))

    def test_missing_mac(self):
        self.check('mac',(0,0,0,0,1))

    def test_changed_forecast(self):
        self.check('pred',(0,0,0,0,0,2,1),True)

    def test_changed_heldout_loss(self):
        self.check('test_loss',(0,0,0,0,0))

    def test_changed_prefix(self):
        self.check('code',(0,1,0,0),True)

    def test_future_targets_cannot_change_forecast(self):
        trial = self.base.copy()
        for k in ('truth','fixed','test_loss','weights','motor','law','seeds'):
            trial[k] = np.full(trial[k].shape,np.nan)
        audit.replay_actions(trial,self.models)


if __name__=='__main__':
    unittest.main()
