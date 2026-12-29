"""Small tests run entirely outside the evaluation seeds."""
import unittest
import json
import numpy as np
import torch
import time10 as m


class MemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with np.load(m.old.PREV/'results'/'weights_840301.npz',allow_pickle=False) as z:
            gate = m.prior.restore(z,'agent')
        with np.load(m.nine.EIGHT/'results'/'weights_880801.npz',allow_pickle=False) as z:
            cls.full = m.nine.restore(z,'full')
        cls.net,cls.trace,_,_ = m.train(909918,gate,True)
        cls.d = m.nine.worlds(909918,gate)
        m.evaluate(cls.d,cls.net,cls.full)

    def test_equal_12(self):
        old = m.nine.roll(self.d,'balanced')
        np.testing.assert_array_equal(old,self.d['action'][:,:,2])

    def test_equal_full(self):
        old = m.nine.roll(self.d,'full',self.full)
        np.testing.assert_array_equal(old,self.d['action'][:,:,5])

    def test_exchange_addresses(self):
        buf = np.random.default_rng(42).integers(-3,4,(50,32),dtype=np.int8)
        tie = np.arange(50)%2
        x,a = m.inputs(buf,tie)
        y,b = m.inputs(-buf,1-tie)
        np.testing.assert_array_equal(x,-y)
        np.testing.assert_array_equal(a,1-b)
        torch.testing.assert_close(m.symmetric(self.net,torch.Tensor(x)),
                                   m.symmetric(self.net,torch.Tensor(y)),rtol=0,atol=0)

    def test_lengths_and_padding(self):
        buf = np.zeros((2,32),np.int8)
        buf[0,-4:] = 1
        buf[0,-12:-4] = -1
        buf[0,:20] = 1
        x,rec = m.inputs(buf,np.array([0,1]))
        np.testing.assert_array_equal(rec,[[0,1,0],[1,1,1]])
        np.testing.assert_allclose(x[0,8:11],[4/np.sqrt(12),-4/6,16/np.sqrt(96)])
        buf[0,:20] = -1
        np.testing.assert_array_equal(m.inputs(buf,np.array([0,1]))[1][0],[0,1,1])

    def test_shift_control(self):
        rng = np.random.default_rng(51)
        buf = rng.choice([-3,-1,1,3],size=(5,576,32)).astype('int8')
        index = np.arange(288)
        ties = rng.integers(2,size=32)
        a,w,_ = m.step(self.net,buf,index,ties)
        donor = np.take(w.reshape(9,4,8),[3,0,1,2],axis=1).ravel()
        np.testing.assert_array_equal(np.sort(w.reshape(-1,32)),np.sort(donor.reshape(-1,32)))
        for k,length in enumerate(donor):
            s = buf[4,k,-length:].sum()
            self.assertEqual(a[4,k],ties[k%32] if s==0 else int(s<0))

    def test_no_current_data(self):
        t = 88
        d = self.d
        z = {k:v.copy() for k,v in d.items()}
        for k in ('A','B','L','phase'):
            z[k][...,t:] = (z[k][...,t:]+1+(k in ('A','B')))%4
        z['confidence'][:,t:] = 1-d['confidence'][:,t:]
        m.evaluate(z,self.net,self.full)
        for k in ('action','width','disagree'):
            np.testing.assert_array_equal(d[k][...,:t+1],z[k][...,:t+1])
        self.assertTrue(np.any(z['action'][...,t+1:]!=d['action'][...,t+1:]))

    def test_unselected_values(self):
        d = self.d
        z = {k:v.copy() for k,v in d.items()}
        # Change only hidden readings under net in stable.
        chose_A = d['action'][:,0,0]==d['start'][:,None]
        for name,mask in [('A',~chose_A),('B',chose_A)]:
            z[name][mask] = (d[name][mask]+1)%4
        m.evaluate(z,self.net,self.full)
        for k in ('width','disagree'):
            np.testing.assert_array_equal(d[k][:,0],z[k][:,0])
        np.testing.assert_array_equal(d['action'][:,0,0],z['action'][:,0,0])

    def test_training_labels_strict_past(self):
        t = 50
        x,y = m.samples(self.trace)
        changed = dict(self.trace,z=self.trace['z'].copy())
        changed['z'][...,t:] *= -1
        after,labels = m.samples(changed)
        stop = (t+1)*6*16
        np.testing.assert_array_equal(x[:stop],after[:stop])
        np.testing.assert_array_equal(y[:stop-96],labels[:stop-96])
        np.testing.assert_array_equal(-y[stop-96:stop],labels[stop-96:stop])

    def test_masks(self):
        d = self.d
        aligned = m.windows(d,0)['aligned']
        for k in range(3):
            masks = m.windows(d,k)
            np.testing.assert_array_equal(aligned,masks['aligned'])
            for j in ([],[2],[1,2,3])[k]:
                t = d['times'][0,j-1]
                for name,offset in [('before',-12),('early',0),('late',16)]:
                    a = masks[name+str(j)]
                    np.testing.assert_array_equal(np.flatnonzero(a[0]),np.arange(12)+t+offset)
                    self.assertEqual((a&d['buy']).sum(),384)

    def test_clean_json_roundtrip(self):
        # Regression for a NumPy scalar produced by the interval endpoints.
        _,sample = m.summarize(909918,self.d)
        rows = [dict(row,seed=seed) for seed in m.SEEDS for row in sample]
        report = m.combine(rows)
        self.assertEqual(report,json.loads(json.dumps(report,allow_nan=False)))

    def test_decision_gates(self):
        rows = [dict(world=w,mode=k,seed=s,passed=True,gain=.01 if w!='null' else .001,
                     rate_A=.5,width_aligned=10 if k=='triple' else 12,vs_w4=.01,
                     vs_w12=.01,vs_w32=.01,vs_shift=.01)
                for w in m.WORLDS for k in m.MODES for s in m.SEEDS]
        self.assertTrue(m.combine(rows)['primary'])
        for r in rows:
            if r['world']=='strong' and r['mode']=='triple':
                r['vs_shift'] = 0.
        self.assertFalse(m.combine(rows)['primary'])
        self.assertTrue(m.combine(rows)['transfer'])
        for r in rows:
            if r['world']=='null':
                r['gain'] = .004
        self.assertFalse(m.combine(rows)['transfer'])


if __name__=='__main__':
    unittest.main()
