import tempfile
from pathlib import Path
import unittest
import numpy as np
from life24 import flat,play,winner
from tables24 import write

ROOT = Path(__file__).resolve().parent


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/'results/test.npz',allow_pickle=False) as f:
            cls.d = flat({k:f[k][:3] for k in f})
        with np.load(ROOT/'results/models.npz',allow_pickle=False) as w:
            cls.models = [{k[3:]:w[k] for k in w if k.startswith(f'm{i}_')} for i in range(3)]

    def test_ties(self):
        for t in range(0,48,3):
            np.testing.assert_array_equal(winner(np.ones((4,2)),t),2+(t//3)%2)

    def test_unchosen_and_labels(self):
        v = play(self.d,'full',self.models)
        q = v['route']
        d = {k:a.copy() for k,a in self.d.items()}
        d.pop('cause')
        for k in (0,1):
            exclude = q!=k+2
            d['diag'][...,k][exclude] = (d['diag'][...,k][exclude]+1)%3
            d['proposal'][...,k+2][exclude] = 8
        w = play(d,'full',self.models)
        for k in v:
            np.testing.assert_array_equal(w[k],v[k])

    def test_answer_arrives_after_purchase(self):
        v = play(self.d,'full',self.models)
        for t in (0,12,30,45):
            d = {k:a.copy() for k,a in self.d.items()}
            d['diag'][:,t:] = (d['diag'][:,t:]+1)%3
            d['proposal'][:,t:,2:] = 7
            d['loss'][:,t:] = .99
            w = play(d,'full',self.models)
            for k in ('route','pred','pred_change'):
                np.testing.assert_array_equal(v[k][:,:t+1],w[k][:,:t+1])

    def test_exhausted(self):
        v = play(self.d,'free',self.models,cut=-1.e6)
        np.testing.assert_array_equal(v['route']>=2,np.broadcast_to(np.arange(48)<16,v['route'].shape))

    def test_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            write(ROOT/'results',Path(tmp))
            for k in ('calibration.csv','outcomes.csv'):
                self.assertEqual((Path(tmp)/k).read_bytes(),(ROOT/k).read_bytes())
