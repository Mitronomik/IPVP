"""B-depth-26 invariants and corruption tests. No D0 execution required."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import audit26 as audit
from compare26 import compare
import depth26 as d

HERE = Path(__file__).parent/'results'
eq = np.testing.assert_array_equal


class Logic(unittest.TestCase):
    def test_no_advantage_no_request(self):
        self.assertFalse(d.query('full',3,0.,.5,0.))

    def test_positive_forecast(self):
        self.assertTrue(d.query('full',0,.001,0.,1.))

    def test_alternation(self):
        eq([d.query('alternate',t,None,None,None) for t in range(6)],[1,0,1,0,1,0])

    def test_threshold_strict(self):
        self.assertFalse(d.query('threshold',1,None,.1,.1))
        self.assertTrue(d.query('threshold',1,None,.11,.1))

    def test_constant_routes(self):
        eq([d.query(k,0,None,None,None) for k in ('F','old','always')],[0,0,1])

    def test_tie_favors_F(self):
        for flip in (0,1):
            self.assertEqual(d.pair_choice(np.zeros((2,2)),flip),1)

    def test_transfer_independent_of_order(self):
        v = np.array([[.2,.1],[.1,.1]])
        self.assertEqual(d.pair_choice(v,0),2)
        self.assertEqual(d.pair_choice(v[::-1],1),2)

    def test_protect_earlier_skill(self):
        v = np.array([[.2,.1],[.1,.103]])
        self.assertEqual(d.pair_choice(v,0),1)
        self.assertEqual(d.pair_choice(v[::-1],1),1)

    def test_panel_selection_underpowered(self):
        sample = dict.fromkeys(range(9),np.ones(128))
        sample['selectivity'] = np.r_[np.ones(23),np.full(105,np.nan)]
        self.assertFalse(d.family(sample)['selectivity']['passed'])

    def test_symmetric_advice(self):
        x = np.arange(36).reshape(2,18)
        eq(d.symmetric(x),d.symmetric(x[::-1]))

    def test_identical_groups_do_not_pass(self):
        family = d.family({i:np.zeros(128) for i in range(10)})
        self.assertFalse(any(row['passed'] for row in family.values()))

    def test_compare_dtypes(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            for path,kind in [(a,int),(b,float)]:
                np.savez(Path(path)/'trial.npz',x=np.zeros(4,kind))
            with self.assertRaises(AssertionError):
                compare(Path(a),Path(b))


class Archived(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = audit.panel(HERE,263101)
        cls.params = audit.read(HERE/'models.npz')

    def test_locked_h21(self):
        s = self.raw
        prior = s['context'][...,:4]
        eq(prior,np.broadcast_to(self.params['base_1_0_center'][8:12],prior.shape))

    def test_extra_reading_tamper(self):
        field = self.raw['repeat'].copy()
        field[0,0,0,3] = .26
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,repeat=field))

    def test_unpaid_check(self):
        field = self.raw['check'].copy()
        field[0,0,0,2] = .26
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,check=field))

    def test_probe_counts(self):
        field = self.raw['probes'].copy()
        field[0,0,0,0] -= 40
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,probes=field))

    def test_history_tamper(self):
        changed = self.raw['history'].copy()
        changed[0,0,0,0,0,0] += .1
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,history=changed))

    def test_altered_graph_prior(self):
        field = self.raw['context'].copy()
        field[0,0,0,0,0] += .01
        with self.assertRaises(AssertionError):
            audit.options(dict(self.raw,context=field),self.params)

    def test_no_duel_if_unpaid(self):
        field = self.raw['duel'].copy()
        field[0,0,0,1] = 0.
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,duel=field))

    def test_full_checked_matches_shadow(self):
        s = self.raw
        mask = s['plan'][...,0]==4
        eq(s['duel'][...,0,:,:][mask],s['cf_duel'][mask])
        eq(s['direct'][mask],s['action'][...,0][mask])

    def test_both_slot_orders(self):
        s = self.raw
        both = dict(s,flips=1-s['flips'],votes=s['votes'][...,::-1],
                    cf_duel=s['cf_duel'][...,::-1,:],duel=s['duel'][...,::-1,:])
        eq(audit.paired(s),audit.paired(both))
        eq(audit.request_features(s,self.params),audit.request_features(both,self.params))
        audit.options(both,self.params)

    def test_corrupted_tail_hash(self):
        field = self.raw['tail_hash'].copy()
        field[0,0,1,0,0] ^= 1
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,tail_hash=field))

    def test_observed_tail_matches_counterfactual(self):
        s = self.raw
        for b in range(4):
            idx = np.arange(128)
            eq(s['test_loss'][:,b,-3:,0],s['truth'][idx,b,5,s['action'][:,b,5,0]])

    def test_shadow_targets_are_separate(self):
        s = self.raw
        changed = dict(s,truth=np.zeros_like(s['truth']),cf_check=np.zeros_like(s['cf_check']),
                       cf_repeat=np.zeros_like(s['cf_repeat']),bad=1-s['bad'])
        eq(audit.before_check(s),audit.before_check(changed))
        audit.replay_actions(changed,self.params)

    def test_no_access_to_final_loss(self):
        s = self.raw
        audit.replay_actions(dict(s,test_loss=np.zeros_like(s['test_loss'])),self.params)

    def test_width_budget(self):
        altered = self.raw['mac'].copy()
        altered[0,0,0,0,0] += 1
        with self.assertRaises(AssertionError):
            audit.common(dict(self.raw,mac=altered))


if __name__=='__main__':
    unittest.main()
