"""Small synthetic tests of the independent Open-M-P18 audit."""
from base64 import b64encode
from copy import deepcopy
import struct
import unittest
from audit_pilot import plan_check, verify_life


class PilotTests(unittest.TestCase):
    def setUp(self):
        blob = b64encode(struct.pack('<4f', 0.,1.,0.,1.)).decode('ascii')
        self.p = dict(t=6, eligible=True, extra=0, left=119,
                      plan=dict(action=1, prior=None, next=0, revised=False,
                                scores=[0.,1.,1.]+[0.]*9, weights_f32le=blob))

    def test_choice_and_expiry(self):
        self.assertEqual(plan_check('full', self.p, 0, 0, None), (6, 0))
        self.p['t'] = 55
        self.assertEqual(plan_check('full',self.p,0,0,(6,0)),(55,0))
        self.p['t'] = 54
        with self.assertRaises(ValueError):
            plan_check('full',self.p,0,0,(6,0))

    def test_revision(self):
        self.p['plan'].update(prior=0, revised=True, next=None)
        self.assertIsNone(plan_check('full',self.p,0,0,(1,0)))
        self.assertRaises(ValueError,plan_check,'commit',self.p,0,0,(1,0))
        self.p['plan']['scores'][:3]=[0.,0.001,0.]
        self.assertRaises(ValueError,plan_check,'full',self.p,0,0,(1,0))
        self.assertIsNone(plan_check('current',self.p,0,0,(1,0)))

    def test_null_slot(self):
        self.p['plan']['weights_f32le'] = b64encode(struct.pack('<4f',1.,0.,1.,0.)).decode()
        self.assertRaises(ValueError,plan_check,'blank',self.p,0,10,None)

    def test_reject_tampering(self):
        life = [dict(t=t,channel=-1,extra=-1,eligible=True,answer=0,spent=0,audit=-1,
                     left=120,plan={},role=-1,error=.125) for t in range(320)]
        source = [dict(majority=0,tie=0,replies=[1,0],clean=[.125,.75]) for _ in life]
        tape = dict(cuts=[80,162,220],seed=0,path='S',external=source,traces={'search':life})
        row = dict(error=.125, J=.125, spent=0, extra=0, revisions=0, focused=False,
                   cycle=False, return_e=False, double_cycle=False, extra96=0., extra64=0.,
                   tail_n=0, tail_correct=0, paid_fork=None, revision_fork=None)
        self.assertEqual(verify_life(tape,'search',row)['J'],.125)
        for key in ('spent','answer','left','error'):
            edited = deepcopy(tape)
            edited['traces']['search'][100][key] = 1
            self.assertRaises(ValueError, verify_life, edited, 'search', row)
        for key in ('J','extra','spent'):
            self.assertRaises(ValueError, verify_life, tape, 'search', {**row,key:1})


if __name__ == '__main__':
    unittest.main()
