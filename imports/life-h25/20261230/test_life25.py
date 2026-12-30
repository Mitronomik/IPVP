import tempfile
from pathlib import Path
import unittest
import numpy as np
from life25 import flat,play,mapping,candidate
from tables25 import write

ROOT = Path(__file__).resolve().parent
eq = np.testing.assert_array_equal


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/'results/test.npz',allow_pickle=False) as f:
            cls.d = flat({k:f[k][:4] for k in f})
        with np.load(ROOT/'results/models.npz',allow_pickle=False) as w:
            cls.nets = [{k[3:]:w[k] for k in w if k.startswith(f'm{i}_')} for i in range(3)]

    def test_orders(self):
        m,s = np.indices((3,3))
        v = mapping(m,s)
        eq(np.sort(v,axis=-1),np.broadcast_to([0,1,2],(3,3,3)))
        eq(v[:,:,0],m)
        eq(v[:,:,1][s!=m],s[s!=m])
        eq(candidate(np.array([2,4,0]),np.arange(3)),[3,7,8])

    def test_unbought(self):
        d = self.d.copy()
        v = play(d,'full',self.nets)
        other = v['check'][...,None]!=np.arange(3)
        d['answer'] = (d['answer']+other)%3
        w = play(d,'full',self.nets)
        for k in v:
            eq(w[k],v[k])

    def test_order_of_evidence(self):
        v = play(self.d,'full',self.nets)
        for t in range(8):
            d = {k:a.copy() for k,a in self.d.items()}
            d['answer'][:,t:] = (d['answer'][:,t:]+1)%3
            d['loss'][:,t:] += .3
            r = play(d,'full',self.nets)
            for k in ('pre','scores','check'):
                eq(v[k][:,:t+1],r[k][:,:t+1])

    def test_loss_after_decision(self):
        v = play(self.d,'full',self.nets)
        for t in range(8):
            d = self.d.copy()
            d['loss'] = self.d['loss'].copy()
            d['loss'][:,t:] += 1
            r = play(d,'full',self.nets)
            for k in ('action','route','verdict','state'):
                eq(v[k][:,:t+1],r[k][:,:t+1])

    def test_counterfactual(self):
        v = play(self.d,'full',self.nets)
        d = self.d.copy()
        d['loss'] = self.d['loss']+.2*(v['action'][...,None]!=np.arange(9))
        r = play(d,'full',self.nets)
        for k in v:
            eq(v[k],r[k])

    def test_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(ROOT/'results',Path(tmp))
            for k in ('deferral.csv','modes.csv'):
                self.assertEqual((Path(tmp)/k).read_bytes(),(ROOT/k).read_bytes())
