"""Descriptive decomposition after primary scoring. No model fits, thresholds or tests."""
import json
from pathlib import Path
import sys
import numpy as np


def describe(root):
    root = Path(root)
    with np.load(root/'frozen.npz',allow_pickle=False) as f:
        d = f['decisions']
        assert np.all(f['fixed']==3) and np.all(f['extra']==3)
    with np.load(root/'outcomes.npz',allow_pickle=False) as f:
        y,c,o,m = (f[key] for key in ('loss','current','old','mac'))
    gain = d[0]
    def pick(metric,k):
        return metric[np.arange(48)[:,None],np.arange(5),d[k]]
    def delta(k,metric):
        return float((pick(metric,k)-pick(metric,0)).mean())
    parts = {}
    for k,key in [(1,'freq'),(2,'narrow'),(3,'fixed_width'),(5,'fixed')]:
        diff = pick(y,k)-pick(y,0)
        terms = [.8*delta(k,c),.2*delta(k,o),5.e-10*delta(k,m)]
        assert abs(diff.mean()-sum(terms))<1.e-14
        parts[key] = dict(current=terms[0],old=terms[1],fee=terms[2],net=diff.mean(),
                          different=int((gain!=d[k]).sum()),improved=int((diff>1.e-10).sum()),
                          worsened=int((diff< -1.e-10).sum()))
    oracle = y.argmin(-1)
    confusion = np.bincount((oracle*4+gain).ravel(),minlength=16).reshape(4,4)
    bad = oracle==0
    assert (y[bad,1:]-y[bad,:1]>1.e-10).all()
    return dict(note='Descriptive only. Rows are oracle actions, columns are gain decisions.',
                controls=parts,table=confusion.tolist(),fraction_saved_vs_constant_growth=delta(5,m)/pick(m,5).mean(),
                bad_contexts=bad.sum(axis=0).tolist(),best_contexts=np.stack([
                    np.bincount(a,minlength=4) for a in oracle.T]).tolist())


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B decompose15.py RESULTS')
    print(json.dumps(describe(sys.argv[1]),indent=2,allow_nan=False))
