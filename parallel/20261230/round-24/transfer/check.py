"""Audit H24-S paired signals, the switching control, costs and decision criteria."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parent
eq = np.testing.assert_array_equal


def audit():
    report = json.loads((ROOT/'results/summary.json').read_text())
    for name in ('test','confirm'):
        r = report[name]
        with np.load(ROOT/'results'/(name+'.npz'),allow_pickle=False) as data:
            d = dict(data)
        q = d['route']
        assert q.shape==(128,8,48,4)
        eq(q[...,0:3]>=2,np.broadcast_to((np.arange(48)%3==0)[:,None],q.shape[:-1]+(3,)))
        assert np.all((q[...,3]>=2).sum(2)<=16)
        for t in range(48):
            if t<12:
                target = [0,1]*4
            elif 24<=t<36:
                target = [1,0,-1,-1,0,1,0,1]
            else:
                target = [1,0]*3+[0,1]
            eq(d['best'][:,t],target)
        for k in ('loss','diag','cue','alarm','pred','route','J','action'):
            for z in (2,4):
                eq(d[k][:,:2,:24],d[k][:,z:z+2,:24])
                if k in ('loss','diag','cue','alarm'):
                    eq(d[k][:,:2,36:],d[k][:,z:z+2,36:])
        eq(d['diag'][:,2:4,24:36,0],d['diag'][:,2:4,24:36,1])
        wanted = np.zeros((128,8),int)
        score = np.zeros((128,8,2))
        for t in range(0,48,3):
            eq(q[:,:,t,1],2+wanted)
            ema = np.where(score[...,0]==score[...,1],(t//3)%2,score.argmax(-1))
            eq(q[:,:,t,2],2+ema)
            v = d['pred'][:,:,t,1:]
            eq(q[:,:,t,0],2+np.where(v[...,0]==v[...,1],(t//3)%2,v.argmax(-1)))
            match = d['cue'][:,:,t+1,None]==d['diag'][:,:,t]
            score = np.where(ema[...,None]==[0,1],.5*score+match-.5,score)
            wanted ^= ~np.take_along_axis(match,wanted[...,None],axis=-1)[...,0]
        act = d['action']
        prev = np.zeros_like(act)
        prev[:,:,1:] = act[:,:,:-1]
        proposed = np.take_along_axis(d['proposal'],q,axis=3)
        eq(act,np.where(q==0,prev,proposed))
        J = np.take_along_axis(d['loss'],act,axis=3)+.0006*(q>=2)+.00025*(prev!=act)
        np.testing.assert_allclose(d['J'],J,rtol=0,atol=1.e-15)
        changed = q[:,:2,24,:3]==np.array([3,2])[:,None]
        neutral = q[:,2:4,36,:3]==np.array([3,2])[:,None]
        reverse = q[:,4:6,36,:3]==np.array([2,3])[:,None]
        joint = (changed&neutral&reverse).mean(1)
        for i,k in enumerate(d['modes']):
            assert abs(J[...,i].mean()-r['stats'][k]['J'])<1.e-13
            if i<3:
                assert r['stats'][k]['joint']==int(joint[:,i].sum()*2)
        c,n,v = [x[...,0].mean(1) for x in (changed,neutral,reverse)]
        diffs = dict(change=c-.5,retain=n-.5,reverse=v-.5,contrast=n-(1-v),
                     joint=joint[:,0]-joint[:,1],cost=(J[...,1]-J[...,0]).mean((1,2)))
        tests = {k:ttest_1samp(x,0) for k,x in diffs.items()}
        holm = 0.
        for j,k in enumerate(sorted(tests,key=lambda x:tests[x].pvalue)):
            a = r['tests'][k]
            test = tests[k]
            lo,hi = test.confidence_interval()
            holm = min(1.,max(holm,(6-j)*test.pvalue))
            np.testing.assert_allclose([diffs[k].mean(),lo,hi,holm],
                                       [a['mean'],a['low'],a['high'],a['holm']],rtol=0,atol=1e-12)
            assert a['passed']==(lo>0 and holm<=.05 and (diffs[k].reshape(4,-1).mean(1)>0).sum()>=3)
        assert r['passed']==all(a['passed'] for a in r['tests'].values())
        print(name,'paired evidence, 393216 decisions and six tests verified')
    assert report['passed']==all(report[k]['passed'] for k in ('test','confirm'))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use Python with assertions')
    audit()
