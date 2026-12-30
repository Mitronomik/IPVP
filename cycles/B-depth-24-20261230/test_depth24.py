"""State, policy, budget and verification checks for the released B-depth-24 data."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import audit24 as audit
from compare24 import compare
import depth24 as d
from paths24 import counterfactual, FEE

HERE = Path(__file__).parent/'results'
eq = np.testing.assert_array_equal


class Logic(unittest.TestCase):
    def test_shift_with_closed_growth(self):
        raw = np.arange(16.).reshape(2,4,2)
        valid = np.array([True,True,False,True])
        changed = d.shifted(raw,valid,0)
        eq(changed[0],raw[0,[3,0,2,1]])
        eq(changed[1],raw[1])
        eq(d.shifted(changed,valid,0,-1),raw)

    def test_history_swap_symmetric(self):
        pair = d.history([[3,5],[2,4],[1,8]])
        eq(pair,[[1,8,2,4,1,1],[8,1,4,2,1,1]])

    def test_empty_history_has_no_preference(self):
        eq(d.history([]),np.zeros((2,6)))

    def test_history_mask_distinguishes_zero_error(self):
        eq(d.history([[0,0]])[:,-2:],[ [1,0],[1,0] ])

    def test_report_replaces_previous_scores(self):
        x = np.arange(76.).reshape(4,19)
        other = np.arange(8.).reshape(4,2)
        z = d.inputs(x,other)
        eq(z[:,:2],other-other[0])
        eq(z[:,6:8],np.tile(other[0],(4,1)))
        eq(z[:,8:],x[:,8:])

    def test_horizon_last_step(self):
        pred = np.zeros((4,3))
        pred[2] = [.1,-.2,0]
        self.assertEqual(d.choose('full',5,pred,np.ones(4,bool)),0)
        self.assertEqual(d.choose('short',5,pred,np.ones(4,bool)),2)

    def test_identical_first_four(self):
        for t in range(4):
            pred = np.random.default_rng(t).normal(size=(4,3))
            self.assertEqual(d.choose('full',t,pred,np.ones(4,bool)),
                             d.choose('short',t,pred,np.ones(4,bool)))

    def test_invalid_is_never_used(self):
        pred = np.eye(4,3)
        pred[0] = 0.
        pred[2:] += 10.
        self.assertEqual(d.choose('full',2,pred,np.arange(4)<2),1)

    def test_keep_wins_on_tie(self):
        pred = np.zeros((4,3))
        pred[:,0] = FEE
        self.assertEqual(d.choose('full',2,pred,np.ones(4,bool)),0)

    def test_forced_growth_only_at_third_choice(self):
        pred = np.zeros((4,3))
        for mode in ('challenge','blocked'):
            eq([d.choose(mode,t,pred,np.ones(4,bool)) for t in range(6)],[1,1,2,0,0,0])

    def test_blocked(self):
        pred = np.zeros((4,3))
        pred[3] = 1.
        for mode in ('blocked','norollback'):
            self.assertEqual(d.choose(mode,4,pred,np.ones(4,bool)),0)

    def test_insufficient_damage(self):
        sample = {name:np.zeros(128) for name in d.MODES}
        sample['damage'] = sample.pop('full')
        sample['damage'][:105] = np.nan
        self.assertFalse(d.family(sample)['damage']['eligible'])

    def test_missing_series(self):
        sample = {name:np.zeros(128) for name in d.MODES}
        sample['damage'] = sample.pop('full')
        sample['damage'][:32] = np.nan
        self.assertEqual(d.family(sample)['damage']['p'],1.)

    def test_replay_rejects_dtype_change(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            for path,kind in [(a,int),(b,float)]:
                np.savez(Path(path)/'trial.npz',x=np.zeros(4,kind))
            with self.assertRaises(AssertionError):
                compare(Path(a),Path(b))


class Archived(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = audit.panel(HERE,243101)
        cls.params = audit.read(HERE/'models.npz')

    def test_protected_initial_network(self):
        s = self.raw
        until = s['valid'][...,0,3] & (s['previous'][...,0]==-1)
        self.assertTrue(until.any())
        eq(s['weights'][...,3,:][until],np.broadcast_to(s['start'][:,None,None,:],
                                                       (*until.shape,146))[until])

    def test_history_tamper(self):
        changed = self.raw['history'].copy()
        changed[0,0,0,0,0,0] += .1
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,history=changed))

    def test_hidden_switch_cannot_be_read_directly(self):
        s = self.raw
        eq(s['source'][:,:,0,0],0)
        eq(s['history'][:,:,0],0)
        eq(s['gate'][:,:,0,:,:,],np.broadcast_to(s['gate'][0,0,0,0,0],s['gate'][:,:,0].shape))

    def test_corrupted_tail_hash(self):
        changed = self.raw['tail_hash'].copy()
        changed[0,0,1,0,0] ^= 1
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,tail_hash=changed))

    def test_actual_tail_matches_counterfactual(self):
        s = self.raw
        for b in range(3):
            idx = np.arange(128)
            eq(s['test_loss'][:,b,-3:,0],s['truth'][idx,b,5,s['action'][:,b,5,0]])

    def test_source_potential_outcomes(self):
        c = counterfactual(self.raw,self.params)
        for k in ('full','clean','corrupt','F','K'):
            self.assertEqual(sum(c[k]['actions']),2304)

    def test_invalid_budget(self):
        altered = self.raw['mac'].copy()
        altered[0,0,0,0,0] += 1
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,mac=altered))


if __name__=='__main__':
    unittest.main()
