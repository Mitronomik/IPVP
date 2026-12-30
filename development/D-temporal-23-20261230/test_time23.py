"""Synthetic checks of the temporal criteria, no exam data."""
import unittest
import numpy as np
from scipy import stats
import time23 as calc


def fixture(n=128):
    shape = n,10,48
    policies = shape+(12,)
    q = np.zeros(policies,int)
    loss = np.ones(shape+(9,))
    loss[:,9,21:,0] = .8
    cause = np.zeros(shape,int)
    cause[:,:,12:30] = 1
    cue = np.zeros(shape,int)
    cue[:,:,0] = -1
    cue[:,0,12:30] = 1
    cue[:,7,12:] = 1
    p = np.full(shape+(5,),-1)
    j = loss[...,:1]+np.zeros(policies)
    return dict(cue=cue,loss=loss,cause=cause,proposal=p,route=q,J=j,action=np.zeros_like(q),
        target=np.zeros(shape,int),loc=np.zeros(shape,int),diag=np.zeros(shape+(3,),int),
        bounds=np.tile([11,29],(n,1)),switch=np.full(n,21),width=np.full(n,3),
        seeds=np.array([(231101+i//32,i%32) for i in range(n)]),
        sigma=np.zeros(shape+(3,)),alarm=np.zeros(shape+(2,)),
        worlds=np.array(calc.WORLDS),modes=np.array(calc.MODES))


class Timing(unittest.TestCase):
    def setUp(self):
        self.d = fixture(1)
        self.q = self.d['route']

    def test_alignment(self):
        self.q[:,[0,7],12,0] = 2
        self.q[:,6,14,0] = 2
        self.q[:,7,31,0] = 4
        z = calc.paired_times(self.d)
        np.testing.assert_array_equal(z['anchor'],[[12,30]])
        np.testing.assert_array_equal(z['response'][0,:,0],[2,5])

    def test_ignores_pre_anchor_purchases(self):
        self.q[:,[0,6,7],11,0] = 2
        z = calc.paired_times(self.d)
        self.assertEqual(z['delay'][0,0,0,0],6)
        self.assertEqual(z['from_boundary'][0,0,0,0],0)

    def test_no_anchor_neutral(self):
        self.d['cue'][0,6] = self.d['cue'][0,0]
        self.q[:,[0,6,7],13,0] = 2
        z = calc.paired_times(self.d)
        self.assertEqual(z['anchor'][0,0],-1)
        self.assertEqual(z['response'][0,0,0],0)
        self.assertEqual(z['delay'][0,0,0,0],6)

    def test_after_paid_disagreement(self):
        self.q[:,[0,7],12,0] = 2
        self.q[:,[0,7],14,0] = 3
        z = calc.paired_times(self.d)
        self.assertEqual(z['conflict_ready'][0,0,0,0],13)
        self.assertEqual(z['after_conflict'][0,0,0,0],1)

    def test_missing_diagnosis_is_not_conflict(self):
        self.q[:,[0,7],12,0] = 2
        self.d['diag'][:] = -1
        self.assertEqual(calc.paired_times(self.d)['conflict_ready'][0,0,0,0],-1)

    def test_four_quiet_ticks(self):
        self.q[:,:,[6],0] = 2
        self.q[:,:,[7],1] = 2
        z = calc.paired_times(self.d)
        np.testing.assert_array_equal(z['paused'][0,0,0,:2],[True,False])

    def test_switch_feedback(self):
        self.q[:,9,22,0] = 3
        z = calc.hidden_feedback(self.d)
        self.assertEqual(z['feedback'][0,0],21)
        self.assertEqual(z['hidden_delay'][0,0],0)
        self.assertEqual(z['quiet_delay'][0,0],6)

    def test_insufficient_end(self):
        self.d['loss'][0,9,21:46] = 1
        z = calc.hidden_feedback(self.d)
        self.assertEqual(z['available'][0,0],1)

    def test_end_without_opportunity(self):
        self.d['loss'][0,9,21:47] = 1
        z = calc.hidden_feedback(self.d)
        self.assertEqual(z['available'][0,0],0)

    def test_hidden_feedback_not_available_early(self):
        self.q[:,9,21,0] = 2
        with self.assertRaises(AssertionError):
            calc.hidden_feedback(self.d)

    def test_open_end(self):
        paid = np.zeros((1,48,3),bool)
        paid[0,[13,18,19],[0,1,2]] = True
        np.testing.assert_array_equal(calc.latency(paid,np.array([[13]])),[[0,5,6]])

    def test_first_witness_not_shift(self):
        self.assertFalse(calc.signal(self.d['cue'][:,0])[0,1])


class Physical(unittest.TestCase):
    def setUp(self):
        self.d = fixture(1)
        self.a = self.d['action'][0,0,:,0]
        self.d['J'][0,0,:,0] = .6

    def test_wrong_entry(self):
        self.a[12:30] = 7
        z = calc.physical(self.d)
        self.assertEqual(z['first_stable'][0,0],0)
        self.assertEqual(z['useful'][0,0],.5)

    def test_incomplete(self):
        self.a[28:30] = 7
        z = calc.physical(self.d)
        self.assertEqual(z['first_hit'][0,0],16)
        self.assertEqual(z['first_stable'][0,0],-1)
        self.assertEqual(z['useful'][0,0],0)

    def test_late_signal(self):
        self.d['cue'][0,0,12:28] = 0
        self.a[28:30] = 7
        z = calc.physical(self.d)
        self.assertEqual(z['ticks'][0],20)
        self.assertEqual(z['useful'][0,0],0)

    def test_no_signal(self):
        self.d['cue'][0,0,12:30] = 0
        self.a[12:30] = 7
        z = calc.physical(self.d)
        self.assertEqual(z['counts'][0],2)
        self.assertEqual(z['ticks'][0],0)
        self.assertEqual(z['J'][0,0],0)

    def test_already_correct_before_signal(self):
        self.a[12:30] = 7
        self.d['cue'][0,0,12] = 0
        self.assertEqual(calc.physical(self.d)['useful'][0,0],0)

    def test_correct_after_relapse(self):
        self.a[12:30] = 7
        self.a[15] = 8
        z = calc.physical(self.d)
        self.assertTrue(z['flags'][0,0,2])
        self.assertEqual(z['first_stable'][0,0],4)

    def test_wrong_address(self):
        self.a[30:] = 2
        z = calc.physical(self.d)
        self.assertTrue(z['flags'][1,0,6])
        self.assertFalse(z['flags'][1,0,7])

    def test_no_saving(self):
        self.a[12:30] = 7
        self.d['J'][0,0,:,0] = 1.
        self.assertEqual(calc.physical(self.d)['useful'][0,0],0)


class Ledger(unittest.TestCase):
    def test_end_to_end(self):
        d = fixture()
        calc.validate(d,'test')
        r,z = calc.analyze(d)
        self.assertEqual(z['contrast'].shape,(128,9))
        self.assertFalse(r['primary'] or r['practical'])
        self.assertEqual(r['segments'],256)

    def test_unmatched_physics(self):
        d = fixture()
        d['sigma'][0,6,22,2] += .1
        with self.assertRaises(AssertionError):
            calc.validate(d,'test')

    def test_illegal_route(self):
        d = fixture()
        d['route'][0,6,0,0] = 1
        with self.assertRaises(AssertionError):
            calc.validate(d,'test')

    def test_leakage(self):
        d = fixture()
        d['route'][0,6,11,0] = 2
        d['J'][0,6,11,0] += .0006
        with self.assertRaises(AssertionError):
            calc.validate(d,'test')

    def test_series_requirement(self):
        g = np.repeat([1,2,3,4],32)
        row = calc.paired(np.repeat([100,100,-1,-1],32),g)
        self.assertGreater(row['low'],0.)
        self.assertFalse(calc.holm(dict(x=row)))

    def test_statistics(self):
        x = np.cos(np.arange(128)/5)+.01
        row = calc.paired(x,np.repeat([1,2,3,4],32))
        test = stats.ttest_1samp(x,0.)
        np.testing.assert_allclose([row['p'],row['low'],row['high']],
                                   [test.pvalue,*test.confidence_interval()])

    def test_holm(self):
        rows = {k:dict(p=p,low=.1,series=[1]*4) for k,p in enumerate([.003,.014,.013,.012])}
        self.assertTrue(calc.holm(rows))
        np.testing.assert_allclose([r['holm'] for r in rows.values()],[.012,.036,.036,.036])


if __name__=='__main__':
    unittest.main()
