import unittest
from pathlib import Path
import numpy as np
import life22 as a
import audit22 as audit
from replay22 import replay

ROOT = Path(__file__).parent/'results'


class Life(unittest.TestCase):
    def test_budget_and_first_read(self):
        cost = np.array([[0.,-4,-3,-5,-2]]*3)
        spent = np.array([0,2,16])
        np.testing.assert_array_equal(a.select('legacy',cost,0,spent,0.),[3,3,0])
        np.testing.assert_array_equal(a.select('paced',cost,3,spent,0.),[3,1,1])
        np.testing.assert_array_equal(a.select('threshold',cost,3,spent,1.5),[1,1,1])

    def test_no_unpaid_feedback(self):
        q = np.array([0,1,2])
        z = np.zeros((3,6))
        def trial(diag):
            return a.observe(z,q,np.full(3,diag),np.zeros(3),np.ones(3),np.ones(3))
        np.testing.assert_array_equal(trial(0)[:2],trial(1)[:2])
        self.assertNotEqual(trial(0)[-1,0],trial(1)[-1,0])

    def test_truncation(self):
        d = a.read(ROOT/'test-shadow.npz')
        for h in (1,2):
            np.testing.assert_array_equal(d['truth'][:,-1,h],d['truth'][:,-1,0])
        np.testing.assert_array_equal(d['truth'][:,-4:,2],d['truth'][:,-4:,1])

    def test_inaccessible_deltas_ignored(self):
        d = a.read(ROOT/'test-shadow.npz')
        base = audit.loss12(d)
        mask = np.broadcast_to(d['valid'][:,:,None,:],d['truth'].shape)
        d['truth'][~mask] = 100000.
        for h,v in audit.loss12(d).items():
            np.testing.assert_array_equal(v,base[h])

    def test_alternative_costs(self):
        d = a.read(ROOT/'confirm.npz')
        s = a.read(ROOT/'confirm-shadow.npz')
        before = np.zeros((128,48),int)
        before[:,1:] = d['action'][:,0,:-1,0]
        action = np.where(d['proposal'][:,0]<0,before[...,None],d['proposal'][:,0])
        j = np.take_along_axis(d['loss'][:,0],action,axis=-1)
        j += .00025*(action!=before[...,None])+.0006*(np.arange(5)>=2)
        np.testing.assert_allclose(s['truth'][:,:,0],j-j[...,:1],rtol=0,atol=2.e-15)

    def test_no_future_access(self):
        d = a.read(ROOT/'test.npz')
        x = a.one_world(d,0)
        m = a.read(ROOT/'models.npz')
        nets = [{k[3:]:v for k,v in m.items() if k.startswith(f'm{i}_')} for i in range(3)]
        old = dict(a=np.zeros((21,4)),b=np.zeros(4),c=np.eye(4),e=np.ones(4))
        r = a.path(x,old,'full',nets)
        x['cause'][:] = 0
        x['target'][:] = 0
        for key in ('alarm','sigma','loc','cue'):
            x[key][:,14:] = 0
        for key in ('proposal','diag','loss'):
            x[key][:,13:] = 0
        new = a.path(x,old,'full',nets)
        for k in ('x','individual','route'):
            np.testing.assert_array_equal(r[k][:,:14],new[k][:,:14])

    def test_reject_modified_action(self):
        d = a.read(ROOT/'test.npz')
        d['action'][0,1,0,8] = 8
        m = a.read(ROOT/'models.npz')
        old = dict(final_a=np.zeros((21,4)),final_b=np.zeros(4),final_c=np.eye(4),final_e=np.ones(4))
        # Isolate the hold policy, whose choices are independent of any previous weights.
        d['modes'] = ['hold']
        for k in ('action','route','J'):
            d[k] = d[k][...,8:9]
        with self.assertRaises(AssertionError):
            replay(d,old,m)

    def test_controls(self):
        d = a.read(ROOT/'test.npz')
        np.testing.assert_array_equal(d['route'][:,2],d['route'][:,3])
        self.assertTrue((np.ptp(d['loss'][:,1],axis=-1)==0).all())
        self.assertGreater(np.ptp(d['loss'][:,2,-1],axis=-1).max(),0.)


if __name__=='__main__':
    unittest.main()
