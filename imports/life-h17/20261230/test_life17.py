"""Boundaries and counterexamples for the H17 learner and fixed-width runtime."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import life17 as h
import runtime as rt


def model():
    return dict(w=np.zeros((48,3)),h=np.zeros((15,32)),g=np.zeros((22,32)),v=np.zeros((55,2)))


class Learning(TestCase):
    def setUp(self):
        self.x = np.zeros(15)
        self.r = np.random.default_rng(42)

    def test_collection_does_not_consult_exam_or_panel(self):
        with patch.object(h.World,'exam',side_effect=AssertionError),patch.object(h,'first_panel',side_effect=AssertionError):
            a = h.simulate(((300000,2),None))
        self.assertNotIn('log',a)
        self.assertEqual(a['events'].shape,(5,14))
        self.assertEqual(a['events'][0,2],2)
        self.assertEqual(a['events'][4,4],0)

    def test_must_test_only_on_first_and_can_decline_later(self):
        c = h.Controller('full',model())
        self.assertEqual(c.choose(self.x,3,0,self.r)[0],2)
        self.assertEqual(c.choose(self.x,3,1,self.r)[0],0)

    def test_cap_dominates_probe(self):
        c = h.Controller('allT',model())
        self.assertEqual(c.choose(self.x,12,2,self.r)[0],0)

    def test_online_changes_only_executed_head(self):
        c = h.Controller('full',model())
        c.feedback(0,self.x,1,1,np.zeros(5),.1,self.r)
        np.testing.assert_allclose(c.choose(self.x,3,1,self.r)[2],[0,.035,0])
        np.testing.assert_array_equal(c.models['w'],0)

    def test_frozen_ignores_outcome_for_update(self):
        c = h.Controller('frozen',model())
        c.feedback(0,self.x,1,1,np.zeros(5),.1,self.r)
        np.testing.assert_array_equal(c.delta,0)

    def test_lag_never_sees_next_reward(self):
        c = h.Controller('lag',model())
        used = [c.feedback(t,self.x,0,0,np.zeros(5),.1*(t+1),self.r)[1] for t in (0,1,2)]
        self.assertEqual(used,[0.,.1,.2])

    def test_only_old_slots_are_read(self):
        m = model()
        m['v'][0,1] = 1
        c = h.Controller('shuffle',m)
        k = np.zeros(5)
        self.assertEqual(c.address(k,0)[:2],(-1,-1))
        c.feedback(0,self.x,0,0,np.zeros(5),.1,self.r)
        self.assertEqual(c.address(k,1)[:2],(0,0))
        c.feedback(1,self.x+1,0,0,np.zeros(5),.2,self.r)
        self.assertEqual(c.address(k,2)[:2],(0,1))
        self.assertEqual(c.feedback(4,self.x,1,1,np.zeros(5),.1,self.r)[0],0)

    def test_no_new_line_carryover(self):
        m = model()
        c = h.Controller('full',m)
        c.feedback(0,self.x,0,0,np.zeros(5),.3,self.r)
        np.testing.assert_array_equal(h.Controller('full',m).delta,0)

    def test_all_comparisons_required_in_both_groups(self):
        one = dict(eligible=dict(carry=True,memory=True,online=True),practical=True)
        other = deepcopy(one)
        other['eligible']['online'] = False
        self.assertFalse(h.eligibility(one,other)['autonomous'])
        self.assertTrue(h.eligibility(one,one)['autonomous'])

    def test_zero_effect_not_accepted(self):
        self.assertFalse(h.family(dict(tie=np.zeros(128)))['tie']['passed'])


class Runtime(TestCase):
    def setUp(self):
        self.w = h.World(400000,1)
        self.parent = self.w.start
        self.batch = self.w.sample(0,10,40)

    def order(self):
        return rt.PaidTrial(self.parent,self.w.sample(0,50,16),self.w.sample(0,51,24),
                            self.w.sample(0,52,16,True),self.w.rng(0,30))

    def test_no_automatic_growth(self):
        with patch.object(rt.d0.RNN,'grow',side_effect=AssertionError):
            new,mac,n = rt.advance(self.parent,self.batch)
        self.assertEqual(new.n,6)
        self.assertEqual(mac,120000+n*1200*72)

    def test_accept_requires_paid_trial(self):
        with self.assertRaises(ValueError):
            rt.advance(self.parent,self.batch,accept_growth=True)

    def test_transfer_matches_replay_and_original_intact(self):
        initial = h.pack(self.parent)
        paid = self.order()
        net,mac,n = rt.advance(self.parent,self.batch,trial=paid,accept_growth=True)
        expected = self.w.trial(self.parent,0)[0][1]
        for _ in range(n):
            expected.train(self.batch,.06)
        np.testing.assert_array_equal(h.pack(net),h.pack(expected))
        np.testing.assert_array_equal(initial,h.pack(self.parent))
        self.assertEqual(mac,120000+12000+h.fee(6)+n*1200*135)

    def test_explicit_rejection_pays_and_keeps_parent(self):
        paid = self.order()
        net,mac,n = rt.advance(self.parent,self.batch,trial=paid)
        expected = deepcopy(self.parent)
        for _ in range(n):
            expected.train(self.batch,.06)
        np.testing.assert_array_equal(h.pack(net),h.pack(expected))
        self.assertEqual(mac,120000+12000+paid.report.charged+n*1200*72)

    def test_reuse_forbidden(self):
        paid = self.order()
        rt.advance(self.parent,self.batch,trial=paid)
        with self.assertRaises(ValueError):
            rt.advance(self.parent,self.batch,trial=paid,accept_growth=True)

    def test_stale_parent_forbidden(self):
        trial = self.order()
        self.parent.train(self.batch,.06)
        with self.assertRaises(ValueError):
            rt.advance(self.parent,self.batch,trial=trial,accept_growth=True)

    def test_bad_batch_is_not_charged(self):
        trial = self.order()
        with self.assertRaises(ValueError):
            rt.advance(self.parent,self.w.sample(0,10,39),trial=trial,accept_growth=True)
        rt.advance(self.parent,self.batch,trial=trial,accept_growth=True)

    def test_width_limit(self):
        self.parent = h.d0.RNN.new(12,np.random.default_rng(4))
        with self.assertRaises(ValueError):
            self.order()
        self.assertEqual(rt.advance(self.parent,self.batch)[0].n,12)

    def test_nonfinite_input(self):
        self.batch[0][0,0,0] = np.nan
        with self.assertRaises(ValueError):
            rt.advance(self.parent,self.batch)
