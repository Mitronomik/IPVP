"""Independently recover the exchange and all H25-S scores. Use the Life audit for decisions."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parent
eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=2.e-12)


def check(life):
    sys.path.insert(0,str(life))
    from audit25 import models,audit_mode,load,torch
    report = json.loads((ROOT/'results/summary.json').read_text())
    nets = models(load(life/'results/models.npz'))
    for part,seed,gap in [('test',251301,4),('confirm',251401,3)]:
        d = load(ROOT/'results'/(part+'.npz'))
        r = report[part]
        eq(d['seeds'],[(i,j) for i in range(seed,seed+4) for j in range(64)])
        eq(d['gap'],gap)
        idx = d['donor']
        eq(idx[idx],np.arange(len(idx)))
        pairs = np.array([[64*s+i,64*s+i+32] for s in range(4) for i in range(32)])
        eq(d['pairs'],pairs)
        rng = np.random.default_rng(seed+10197)
        for i,j in pairs:
            eq(idx[12*i:12*i+12],12*j+rng.permutation(12))
        for t in range(8):
            faults = [0]*6 if t in (0,gap) else [0,1,2,3,1,2] if t<gap else [0,1,2,3,2,1]
            eq(d['fault'][:,:,t],np.tile(np.repeat(faults,2),(256,1)))
        with torch.no_grad():
            for mode in d['modes']:
                audit_mode(d,mode,nets,supplement=True)
        for k in ('cue','sensor','answer','cause','fault'):
            eq(d[k][:,2:6,gap+1],d[k][:,[10,11,8,9],gap+1])
        eq(d['substitution'],d['verdict'][:,[0,1,10,11,8,9,6,7,4,5,2,3],gap+1,2])
        y = d['verdict']==d['fault'][...,None]
        for kind,g in [('sustain',slice(2,6)),('reverse',slice(8,12))]:
            close(r['history'][kind]['original'],y[:,g,gap+1,2].mean())
            close(r['history'][kind]['substituted'],(d['substitution'][:,g]==d['fault'][:,g,gap+1]).mean())
        active = d['fault'][:,2:8]>0
        correct = y[:,2:8][active].reshape(256,36,6).mean(1)
        chain = np.stack([y[:,i,gap-1:gap+3].all(1)&y[:,i+6,gap-1:gap+3].all(1)
                          for i in range(2,6)],axis=1).mean(1)
        cost = d['J'].mean((1,2))
        diffs = {}
        for label,name,data in [('acc','accuracy',correct),('cost','J',cost),('joint','joint',chain)]:
            for j,k in enumerate(d['modes']):
                close(data[:,j].mean(),r[name][k])
                if j in (1,2) or (label=='cost' and j==3):
                    contrast = (data[:,0]-data[:,j])*(-1 if label=='cost' else 1)
                    diffs[label+'_'+k] = contrast[pairs].mean(1)
        assert set(diffs)==set(r['tests'])
        test = {k:ttest_1samp(v,0.) for k,v in diffs.items()}
        holm = 0.
        for j,k in enumerate(sorted(test,key=lambda k:test[k].pvalue)):
            a = r['tests'][k]
            lo,hi = test[k].confidence_interval()
            holm = min(1.,max(holm,(7-j)*test[k].pvalue))
            close([diffs[k].mean(),lo,hi,holm],[a['mean'],a['low'],a['high'],a['holm']])
            assert a['passed']==(lo>0 and holm<=.05 and (diffs[k].reshape(4,-1).mean(1)>0).sum()>=3)
        assert r['passed']==all(a['passed'] for a in r['tests'].values())
        print(part,'128 pairs, all 147456 decisions, history substitution and 7 contrasts verified')
    assert report['passed']==all(report[k]['passed'] for k in ('test','confirm'))


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('check.py LIFE25_DIR')
    check(Path(sys.argv[1]).resolve())
