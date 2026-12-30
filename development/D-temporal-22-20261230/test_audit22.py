"""Independent checkers on manufactured cases with known answers."""
from contextlib import redirect_stdout
from io import StringIO
import unittest
import numpy as np

import audit22 as audit
import replay_shadow22 as replay
from test_time22 import fixture, calc


def fake_worlds():
    data = fixture()
    report, work = calc.analyze(data)
    shadow = {k: data[k] for k in ('pred','truth','individual','legacy','valid')}
    raw = {k: data[k][:,None] for k in ('route','loss','cause','target','action','J','proposal')}
    raw.update(modes=np.array(calc.MODES),seeds=data['seeds'],bounds=data['bounds'])
    return raw,shadow,work,report


class Ledger(unittest.TestCase):
    def test_synthetic_audit(self):
        with redirect_stdout(StringIO()):
            audit.evaluate(*fake_worlds())

    def test_changed_run(self):
        raw,shadow,work,report = fake_worlds()
        work['flags'][0,1,1] ^= True
        with self.assertRaises(AssertionError):
            audit.evaluate(raw,shadow,work,report)

    def test_changed_forecast(self):
        raw,shadow,work,report = fake_worlds()
        shadow['truth'][0,4,2,1] += .2
        with self.assertRaises(AssertionError):
            audit.evaluate(raw,shadow,work,report)

    def test_changed_stat(self):
        raw,shadow,work,report = fake_worlds()
        report['models']['seed2']['controls']['useful_threshold']['holm'] = .024
        with self.assertRaises(AssertionError):
            audit.evaluate(raw,shadow,work,report)


class Counters(unittest.TestCase):
    def setUp(self):
        steps = 48
        shape = (1,steps)
        route = np.zeros(shape+(1,),int)
        proposal = np.full(shape+(5,),-1)
        proposal[:,1:,1] = 8
        loss = np.ones(shape+(9,))
        loss[:,:,8] = .25
        self.d = dict(cue=np.zeros(shape,int),diag=np.zeros(shape+(3,),int),
                      route=route,action=route.copy(),J=np.ones_like(route,float),
                      width=np.array([3]),loc=np.zeros(shape,int),alarm=np.zeros(shape+(2,)),
                      sigma=np.zeros(shape+(3,)),proposal=proposal,loss=loss)
        self.d['cue'][0,0] = -1
        self.w = dict(final_a=np.zeros((21,24)),final_b=np.zeros(24),
                      final_c=np.zeros((24,4)),final_e=np.zeros(4))

    def test_persistent_saving(self):
        legal,target,scores = replay.counters(self.w,self.d)
        self.assertFalse(legal[0,0,1])
        self.assertTrue((scores==0).all())
        np.testing.assert_allclose(target[0,2,:,1],np.array([1,4,12])*(-.75)+.00025)

    def test_short_tail(self):
        _,target,_ = replay.counters(self.w,self.d)
        np.testing.assert_allclose(target[0,-2,:,1],[-.74975,-1.49975,-1.49975])

    def test_absolute_clock(self):
        # H21 prefers a paid probe even when it leaves the action unchanged.
        # At t=1 it will buy by t=2 in both paths if still free. At t=2 it
        # can next buy at t=3 regardless of the initial decision, then catch up.
        self.w['final_e'][1] = -2
        _,target,_ = replay.counters(self.w,self.d)
        np.testing.assert_allclose(target[0,1,:,2],[.0006,0,0],atol=1e-14)
        # t=46 and t=47 have enough historical credit for back-to-back purchases.
        np.testing.assert_allclose(target[0,46,:,2],[.0006,.0006,.0006],atol=1e-14)

    def test_cap(self):
        self.d['route'][0,:16,0] = 2
        self.d['J'][0,:16,0] += .0006
        valid,_,_ = replay.counters(self.w,self.d)
        self.assertTrue(valid[0,15].all())
        self.assertFalse(valid[0,16:,2:].any())
        self.assertTrue(valid[0,16:,:2].all())

    def test_own_observation(self):
        # Purchase with a confirming diagnosis feeds the next decision.
        self.w['final_a'][15,0] = 1.
        self.w['final_c'][0,0] = -1.
        _,target,_ = replay.counters(self.w,self.d)
        np.testing.assert_allclose(target[0,4,:,2],np.array([0,3,11])*(-.75)
                                   + [.0006,.00085,.00085],atol=1e-14)


if __name__=='__main__':
    unittest.main()
