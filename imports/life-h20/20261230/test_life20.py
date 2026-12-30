from pathlib import Path
import hashlib
import unittest
import json
import numpy as np
import audit20 as audit
from export import rows
import life20 as m

ROOT = Path(__file__).resolve().parent/'results'
eq = np.testing.assert_array_equal


class Life(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/'test.npz') as data:
            cls.d = dict(data)
        with np.load(ROOT/'models.npz') as data:
            cls.w = {}
            for key in data.files:
                name,part = key.rsplit('_',1)
                cls.w.setdefault(name,{})[part] = data[key]

    def test_archive(self):
        for part,(name,digest) in m.ARCHIVE.items():
            f = m.OLD/'results'/(name+'-weights.npz')
            self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(),digest)
            with np.load(f) as original,np.load(ROOT/(part+'-raw.npz')) as x:
                eq(x['start'],original['start'])

    def test_alarm_and_ablation(self):
        for n in (3,6):
            r = np.random.default_rng(42)
            net = m.h.d0.RNN.new(n,r)
            before = m.h.pack(net).copy()
            d = m.case(net,r)
            np.testing.assert_allclose(d['observed_alarm'],np.tile(d['alarm'],(3,1)),atol=2e-15,rtol=0)
            eq(d['effect'][1],d['noise'])
            eq(d['effect'][2],d['noise'])
            change = np.linalg.norm(d['effect'][0]-d['noise'],axis=-1)
            self.assertEqual(change.argmax(),d['target'])
            self.assertGreater(change.max(),0)
            eq(m.h.pack(net),before)
            for origin in (0,1,2):
                allowed = {0:d['target']+1,1:7,2:0}
                for a in range(1,8):
                    if a!=allowed[origin]:
                        self.assertEqual(d['loss'][origin][a],d['loss'][origin][0])

    def test_neutral_command(self):
        z = np.array([.2,.3,.1,-.2,0.,0.])
        args = z,np.array([.1,.2]),np.array([1.,0.])
        eq(m.channel(*args,0),m.channel(*args,1))
        self.assertFalse(np.array_equal(m.channel(*args,0),m.channel(*args,2)))

    def test_boundary_and_address(self):
        p = np.array([[.5999,.3,.1001],[.6,.2,.2],[0,.8,.2],[0,0,1]])
        eq(m.repair(p,np.full(4,2)),[0,3,7,8])

    def test_recover_decisions(self):
        for k,v in m.deploy(self.d,self.w).items():
            eq(v,self.d[k])

    def test_observation_timing(self):
        d = self.d
        alt = d['delayed'].copy()
        alt[:,:,2:] *= -1
        x,y = m.pack_context(d),m.pack_context(dict(d,delayed=alt))
        eq(x[:,:,:3],y[:,:,:3])
        self.assertFalse(np.array_equal(x[:,:,3],y[:,:,3]))
        eq(m.measurements(d,2,True),m.measurements(dict(d,delayed=alt),2,True))

    def test_no_outcome_leak(self):
        d = dict(self.d)
        for k in ('loss','target','cause','qprob','qnode','route','action','prob','scores'):
            d.pop(k)
        eq(m.deploy(d,self.w)['action'],self.d['action'])
        for k in ('reading','effect'):
            d[k] = np.full_like(d[k],0.)
        new = m.deploy(d,self.w)
        eq(new['scores'],self.d['scores'])
        eq(new['route'],self.d['route'])
        eq(new['qprob'][...,0,:],self.d['qprob'][...,0,:])
        eq(new['qnode'][...,0],self.d['qnode'][...,0])

    def test_map_control(self):
        d = self.d
        alt = dict(d,effect=d['effect']*0)
        eq(m.measurements(d,1,nomap=True),m.measurements(alt,1,nomap=True))
        eq(m.node_input(d,'nomap')[0],m.node_input(alt,'nomap')[0])
        x,valid = m.node_input(d,'full')
        z,_ = m.node_input(d,'shuffle')
        for i,n in enumerate(d['width']):
            eq(z[i,:,:,:n,3:],np.roll(x[i,:,:,:n,3:],1,axis=2))
            self.assertEqual(valid[i].sum(),n)
            self.assertTrue((d['node'][i]<n).all())

    def test_corruption(self):
        s = json.loads((ROOT/'summary.json').read_text())['test']
        a = self.d['action'].copy()
        a[0,0,0,0] = 8-a[0,0,0,0]
        with self.assertRaises(AssertionError):
            audit.cohort(dict(self.d,action=a),s)

    def test_rows(self):
        self.assertEqual(len(list(rows(ROOT))),3072)


if __name__=='__main__':
    unittest.main()
