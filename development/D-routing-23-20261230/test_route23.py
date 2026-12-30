"""Synthetic tests only. No Life data required."""
import json
import unittest
import numpy as np
from route23 import WORLDS, MODES, PANELS, analyze, validate, paired, adjust


def dummy(panel='test'):
    base,lo,hi = PANELS[panel]
    switch = lo+np.arange(128)%(hi+1-lo)
    e = 128,10,48
    i = np.arange(128)
    cause = np.full(e,-1,int)
    cause[:,[0,6,7]] = 2
    cause[:,2,-1] = 2
    for w in (4,9):
        cause[:,w] = np.where(np.arange(48)>=switch[:,None],2,-1)
    loss = np.zeros(e+(9,))
    loss[...,:8] = .005*(cause[...,None]==2)
    loss[100:,2,-1] = 0.
    p = np.full(e+(5,),-1,int)
    p[...,2] = np.where(cause==2,8,-1)
    q = np.zeros(e+(12,),int)
    q[:,:,::8,4] = 2
    q[:,:,::3,5] = 3
    q[:,2:4,-1,0] = 2
    # In W4 and W5 request a probe immediately. In W9 ask after one paid-free outcome.
    q[i,4,switch,0] = q[i,5,switch,0] = 2
    q[i,9,switch+1,0] = 2
    q[i,5,switch+2,0] = 2
    q[:,0,0,0] = 2
    action = np.zeros_like(q)
    J = np.empty_like(q,dtype=float)
    a = np.zeros_like(q[:,:,0])
    for t in range(48):
        z = np.take_along_axis(p[:,:,t],q[:,:,t],-1)
        y = np.where(z==-1,a,z)
        action[:,:,t] = y
        J[:,:,t] = np.take_along_axis(loss[:,:,t],y,-1)+.0006*(q[:,:,t]>=2)+.00025*(a!=y)
        a = y
    return dict(switch=switch,seeds=np.array([(s,j) for s in range(base,base+4) for j in range(32)]),
                modes=np.array(MODES),worlds=np.array(WORLDS),width=np.full(128,3),
                alarm=np.zeros(e+(2,)),sigma=np.zeros(e+(3,)),cue=np.zeros(e,int),loc=np.zeros(e,int),
                diag=np.full(e+(3,),-1,int),cause=cause,route=q,J=J,action=action,loss=loss,proposal=p)


class RoutingTest(unittest.TestCase):
    def test_synthetic(self):
        for panel in PANELS:
            d = dummy(panel)
            s,v = analyze(d,panel)
            json.dumps(s,allow_nan=False)
            self.assertTrue(s['primary'])
            self.assertTrue(s['practical'])
            self.assertEqual(s['main']['joint_threshold']['positive'],100)
            self.assertEqual(s['main']['keep_h22']['mean']-s['difference_h22']['mean']>0,True)
            f = s['policy']['full']
            self.assertEqual(f['terminal']['joint'],100)
            self.assertEqual(f['terminal']['attempt'],128)
            self.assertEqual(f['terminal']['no_waste'],128)
            self.assertEqual(f['events']['decoy']['repeats'],128)
            self.assertEqual(f['events']['hidden']['mean_delay'],1)
            self.assertEqual(f['events']['hidden']['resume_useful'],128)
            np.testing.assert_array_equal(v['delay'][:,0,0],0)
            np.testing.assert_array_equal(v['delay'][:,1,0],6)
            np.testing.assert_array_equal(v['first'][:,2,0],6)
            np.testing.assert_array_equal(v['stock'][:,:,0],16)
            np.testing.assert_allclose(v['waiting_cost'][:,3,0],.005)
            np.testing.assert_allclose(v['free_gain'][:100,0],.00415)
            np.testing.assert_allclose(v['free_gain'][100:,0],-.00085)

    def test_invalid_inputs(self):
        for key,index,value in [
            ('route',(0,0,0,0),1),('route',(0,0,slice(1,18),0),3),
            ('route',(0,3,-1,0),4),('route',(0,0,1,5),3),('route',(0,0,8,4),0),
            ('route',(0,9,18,0),2),('route',(0,4,18,0),3),('J',(0,0,0,0),.005),
            ('action',(0,0,1,0),0),('alarm',(0,2,-1,1),.1),('loss',(0,8,-1,0),.1),
            ('proposal',(0,0,8,1),6),('switch',0,17),('seeds',(0,0),0)]:
            with self.subTest(key=key,index=index):
                d = dummy()
                d[key][index] = value
                with self.assertRaises(AssertionError):
                    validate(d,'test')

    def test_empty_paired_effect_and_holm(self):
        series = np.repeat(np.arange(4),32)
        rows = {str(i):paired(x,series) for i,x in enumerate(
            [np.zeros(128),np.ones(128),np.where(series<2,10.,-1.),-np.ones(128)])}
        self.assertFalse(adjust(rows))
        self.assertEqual([x['passed'] for x in rows.values()],[False,True,False,False])
        self.assertEqual(rows['0']['holm'],1.)
        self.assertEqual(rows['1']['holm'],0.)
        self.assertLess(rows['2']['holm'],.05)


if __name__=='__main__':
    unittest.main()
