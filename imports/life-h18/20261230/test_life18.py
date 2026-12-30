from pathlib import Path
import tempfile
import unittest
import numpy as np
import life18 as l
import audit18 as audit


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.env = l.Env((900900,0),True)

    def test_isolated_partitions(self):
        ids = sum([l.sample_ids(k) for k in l.PARTS],[])
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(len(ids),1280)

    def test_growth_preserves_predictions(self):
        m = self.env.start
        g = self.env.branch(m,0,1)
        batch = self.env.sample(0,773,40)
        np.testing.assert_allclose(m.forward(batch[0])[0],g.forward(batch[0])[0],atol=1e-14)
        self.assertGreater(g.params,m.params)

    def test_optional_first_probe(self):
        w = audit.load(l.HERE/'results','models')
        a,b = ({k[len(p):]:v for k,v in w.items() if k.startswith(p)} for p in ('terminal_','prior_'))
        b['d'][:] = [100,-100,-100]
        path,_ = l.path(self.env,'full',(a,b))
        np.testing.assert_array_equal(path['log'][:,:2],0)
        self.assertEqual(len(self.env.trials),0)

    def test_no_future_observation(self):
        e = l.Env((900900,0),False)
        sample = e.sample
        def forbid(t,key,*args):
            if key>=400:
                raise RuntimeError('exam')
            return sample(t,key,*args)
        e.sample = forbid
        self.assertNotIn('ledger',l.path(e,'collect',(None,None))[0])

    def test_prices_and_probe_isolation(self):
        e = self.env
        for n,bill in ((3,180000),(6,367920)):
            m = l.h.d0.RNN.new(n,e.rng(0,7))
            old = l.h.pack(m)
            pair,_ = e.probe(m,1)
            g = l.h.pack(pair[1])
            e.deploy(m,1,1,1,12000)
            self.assertEqual(l.fee(n),bill)
            np.testing.assert_array_equal(g,l.h.pack(pair[1]))
            np.testing.assert_array_equal(old,l.h.pack(m))

    def test_last_paid_only(self):
        e = np.zeros((3,16))
        e[:,11:] = np.arange(1,4)[:,None]
        e[:2,9] = 1
        masked = l.address(list(e),'full',True)
        np.testing.assert_array_equal(masked[[0,2],:-1],e[[0,2]])
        np.testing.assert_array_equal(masked[1,11:-1],0)
        np.testing.assert_array_equal(masked[:,-1],1)

    def test_shuffle_effects(self):
        e = np.arange(48).reshape(3,16)
        m = l.address(list(e),'shuffle')
        np.testing.assert_array_equal(m[:,:11],e[:,:11])
        np.testing.assert_array_equal(m[:,11:-1],e[[2,0,1],11:])

    def test_null_slot(self):
        w = audit.load(l.HERE/'results','models')
        m = {k[6:]:v for k,v in w.items() if k.startswith('prior_')}
        p,a = l.predict(m,np.zeros(7),l.address([],'full'))
        np.testing.assert_array_equal(a[:,-1],1)
        self.assertTrue(np.isfinite(p).all())

    def test_cap(self):
        m = l.h.d0.RNN.new(9,self.env.rng(2,7))
        with self.assertRaises(AssertionError):
            self.env.deploy(m,1,0,1,0)

    def test_detect_tampering(self):
        d = audit.load(l.HERE/'results','test')
        d['ledger'][0,0,0,1,2] += 1
        with self.assertRaises(AssertionError):
            audit.check_bill(d['log'],d['ledger'])


if __name__=='__main__':
    unittest.main()
